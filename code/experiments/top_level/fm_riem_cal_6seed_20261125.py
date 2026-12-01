"""Frozen dev T/V execution for the 20261125 ECGFounder batch."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, roc_auc_score,
)
import torch
from torch import nn
from torch.nn import functional as F

from net1d import Net1D
import multitask_confounder_highpass_stage1_6seed_20261124 as mt4
import phcm_and_dipole_crosscov_6seed_20261124 as phcm
import riem_component_shrinkage_6seed_20261123 as shrink
import riem_morph_rhythm_coupled_6seed_20261123 as coupled
from dual_stream_beat_riemann_dl_20261123 import vectorized_ap_bootstrap
from multi_family_baselines_6seed_20261124 import atomic_savez, set_full_deterministic

ROOT = Path(".")
OUT = ROOT / ".scratch/20261125-fm-riem-cal-6seed"
CHECKPOINT = ROOT / ".scratch/pretrained_fm/ecgfounder/12_lead_ECGFounder.pth"
CHECKPOINT_SHA = "ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997"
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
HELD = mt4.HELD_SOURCES
COHORTS = mt4.COHORTS
SEEDS = range(101, 107)
STAGE1 = ("fm_linear_mt4", "fm_ft_mt4")
GEOS = ("euc40_s20", "riem40_s20", "euc40_low", "corr40_lsm", "euc60", "riem60")
BASE = "fm_s1_base"
SHAM = "fm_s2_global_only"
ENSEMBLE = "fm_riem40_bigru_riem40"
ARMS = (*STAGE1, BASE, SHAM, *(f"fm_concat_{g}" for g in GEOS), ENSEMBLE)
AUDIT_ARMS = (BASE, "fm_concat_riem40_s20", "fm_concat_corr40_lsm")
TASKS = ("PVC", "PAC", "AF", "RBBB")
BOOT_DRAWS = 10_000
BATCH_SIZE = 48


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_data():
    data = mt4.load_tv_data_with_4tasks(Path("."))
    assert len(data["rows"]) == 7112 and np.sum(data["role"] == "V") == 1764
    assert set(data["source"]) == set(HELD) and set(data["role"]) == {"T", "V"}
    assert data["y4"].shape == data["m4"].shape == (7112, 4)
    assert np.isin(data["m4"], [0, 1]).all()
    assert np.isin(data["y4"][data["m4"] == 1], [0, 1]).all()
    mask = data["valid_mask"].astype(bool)
    lengths = mask.sum(axis=1)
    assert lengths.min() > 12 and np.array_equal(mask, np.arange(1000) < lengths[:, None])
    data["lengths"] = lengths
    return data


def lead_audit(data):
    root = ROOT / mt4.frozen.DATA_ROOT_REL
    provenance = json.loads((root / "provenance.json").read_text())
    stored = tuple(str(lead).upper() for lead in provenance["processed_lead_order"])
    if len(stored) != 12 or set(stored) != set(LEADS):
        raise ValueError(f"Invalid processed lead order: {stored}")
    selected = set(data["rows"].tolist())
    orders = Counter()
    with (root / "records.csv").open() as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if index not in selected:
                continue
            order = tuple(str(lead).strip().upper() for lead in json.loads(row["raw_lead_order_json"]))
            if len(order) != 12 or set(order) != set(LEADS):
                raise ValueError(f"Invalid raw lead order: {order}")
            orders[(row["source"], order)] += 1
    assert sum(orders.values()) == len(selected)
    perm = [stored.index(lead) for lead in LEADS]
    report = {
        "processed_order": stored, "ecgfounder_order": LEADS, "fm_channel_indices": perm,
        "raw_order_counts": [
            {"source": source, "order": order, "n": n} for (source, order), n in sorted(orders.items())
        ],
        "valid_lengths_100hz": [int(data["lengths"].min()), int(data["lengths"].max())],
        "normalization": "one mean/standard deviation per record over all valid resampled channels and samples, before zero padding",
        "note": "Signals use processed order. The raw order is provenance only.",
    }
    write_json(OUT / "lead_audit.json", report)
    print(f"LEADS_OK processed={stored} to_founder={perm} n={len(selected)}", flush=True)
    return perm


def fold(data, held):
    source, role = data["source"], data["role"]
    fit = np.flatnonzero((source != held) & (role == "T"))
    val = np.flatnonzero((source != held) & (role == "V"))
    target = np.flatnonzero((source == held) & (role == "V"))
    assert len(fit) and len(val) and len(target)
    return fit, val, target


def fm_wave(wave, length, perm):
    hp = mt4.highpass(wave, int(length))[:, :length]
    x = resample_poly(hp[perm], up=5, down=1, axis=-1)
    x = (x - np.mean(x)) / (np.std(x) + 1e-8)
    result = np.zeros((12, 5000), dtype=np.float32)
    result[:, :x.shape[1]] = x
    if not np.isfinite(result).all():
        raise ValueError("Non-finite FM input")
    return result


def perturb_wave(wave, length, row, condition):
    token = 1 if condition == "gain" else 2
    rng = np.random.default_rng(np.random.SeedSequence([20261125, int(row), token]))
    out = np.zeros_like(wave)
    if condition == "gain":
        out[:, :length] = np.exp(rng.uniform(-1.1, 1.1, (12, 1))) * wave[:, :length]
    elif condition == "mixing":
        u, _, vh = np.linalg.svd(np.eye(12) + 0.15 * rng.standard_normal((12, 12)))
        singular = np.geomspace(1.0, rng.uniform(1.0, 3.0), 12)
        mixing = (u * singular) @ vh
        assert np.linalg.cond(mixing) <= 3.0 + 1e-12
        out[:, :length] = mixing @ wave[:, :length]
    else:
        raise ValueError(condition)
    return out


def checkpoint_state():
    # The official archive includes a float64 NumPy metric alongside the tensors.
    # Restrict the exemption to this scalar and its dtype, keeping weights-only loading.
    scalar = np.core.multiarray.scalar
    with torch.serialization.safe_globals([scalar, np.dtype, type(np.dtype("float64"))]):
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
    return state


def make_backbone(device, state=None):
    model = Net1D(
        in_channels=12, base_filters=64, ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16, stride=2, groups_width=16, n_classes=150,
        use_bn=False, use_do=False,
    )
    if state is None:
        state = checkpoint_state()
    model.load_state_dict(state, strict=True)
    model.dense = nn.Identity()
    model.requires_grad_(False)
    return model.to(device).eval()


def make_head(device):
    return nn.Sequential(nn.LayerNorm(1024), nn.Dropout(0.35), nn.Linear(1024, 4)).to(device)


def chunked(indices, size=BATCH_SIZE):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def configure(seed):
    set_full_deterministic(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def augment(x, lengths, gen):
    # Batch-2 policy, with ±250 ms shifts represented as ±125 samples at 500 Hz.
    b, leads, n = x.shape
    device = x.device
    def uniform(shape):
        return torch.rand(shape, generator=gen, device=device)

    shape = (b, 1, 1)
    x = torch.where(uniform(shape) < .8, x * (.8 + .45 * uniform((b, leads, 1))), x)
    shift = torch.randint(-125, 126, (b, 1, 1), generator=gen, device=device)
    shift = torch.where(uniform(shape) < .8, shift, 0)
    time = torch.arange(n, device=device)[None, None]
    source = time - shift
    shifted = torch.gather(x, 2, source.clamp(0, n - 1).expand(-1, leads, -1))
    x = shifted * ((source >= 0) & (source < lengths[:, None, None]))
    x = x + (uniform(shape) < .5) * .03 * torch.randn(x.shape, generator=gen, device=device)
    drift = .08 * uniform((b, leads, 1)) * torch.sin(
        2 * math.pi * (.1 + .3 * uniform(shape)) * time / 500 + 2 * math.pi * uniform(shape)
    )
    x = x + (uniform(shape) < .3) * drift
    drop = torch.randint(leads, shape, generator=gen, device=device)
    drop = (torch.arange(leads, device=device)[None, :, None] == drop) & (uniform(shape) < .15)
    return x.masked_fill(drop, 0) * (time < lengths[:, None, None])


def masked_loss(z, y, mask):
    per_task = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * mask).sum(0)
    per_task = per_task / mask.sum(0).clamp_min(1)
    return per_task[0] + .35 * per_task[1:].sum()


def cpu_state(model):
    return {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}


def save_state(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def smoke(data, device):
    digest = mt4.sha256_file(CHECKPOINT)
    assert digest == CHECKPOINT_SHA, digest
    perm = lead_audit(data)
    fit, _, _ = fold(data, HELD[0])
    indices = np.r_[fit[data["y"][fit] == 1][:1], fit[data["y"][fit] == 0][:1]]
    xs = np.stack([fm_wave(data["wave"][i], data["lengths"][i], perm) for i in indices])
    x = torch.as_tensor(xs, device=device)
    lengths = torch.as_tensor(data["lengths"][indices] * 5, device=device)
    y = torch.as_tensor(np.where(data["m4"][indices], data["y4"][indices], 0), device=device)
    mask = torch.as_tensor(data["m4"][indices], device=device)
    runs = []
    for _ in range(2):
        configure(101)
        model, head = make_backbone(device), make_head(device)
        top = model.stage_list[-1].requires_grad_(True)
        opt = torch.optim.AdamW([
            {"params": top.parameters(), "lr": 3e-5},
            {"params": head.parameters(), "lr": 3e-4},
        ], fused=False)
        gen = torch.Generator(device=device).manual_seed(101)
        with torch.no_grad():
            before = model(x)
        z = head(model(augment(x, lengths, gen)))
        masked_loss(z, y, mask).backward()
        opt.step()
        head.eval()
        with torch.no_grad():
            after = model(x)
            logits = head(after)
            adapter = shrink.SingleConcatHead(1064).to(device).eval()
            adjusted = adapter(logits[:, 0], torch.cat((after, after[:, :40]), dim=1))
            assert torch.equal(adjusted, logits[:, 0])
        runs.append([p.detach().cpu().numpy() for p in (before, z, after, logits)])
    assert runs[0][0].shape == (2, 1024) and runs[0][-1].shape == (2, 4)
    assert not np.array_equal(runs[0][0], runs[0][2])
    assert all(np.isfinite(a).all() for run in runs for a in run)
    diff = max(float(np.max(np.abs(a - b))) for a, b in zip(*runs))
    assert diff == 0.0, diff
    write_json(OUT / f"smoke_{device.type}.json", {
        "device": str(device), "torch": str(torch.__version__), "checkpoint_sha256": digest,
        "max_diff": diff, "feature_shape": [2, 1024], "logit_shape": [2, 4],
    })
    print(f"SMOKE_OK device={device} max_diff={diff:.3e} checkpoint_sha256={digest}", flush=True)


def prepare_inputs(data, indices, perm, dest, condition=None):
    temp = dest.with_suffix(".tmp")
    waves = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32,
                                    shape=(len(indices), 12, 5000))
    perturbed = []
    for j, i in enumerate(indices):
        wave, length, row = data["wave"][i], data["lengths"][i], data["rows"][i]
        if condition is not None:
            wave = perturb_wave(wave, length, row, condition)
            perturbed.append(wave)
        waves[j] = fm_wave(wave, length, perm)
    waves.flush()
    del waves
    temp.replace(dest)
    return np.asarray(perturbed, dtype=np.float32) if condition else None


def read_tensor(array, indices, device):
    return torch.as_tensor(np.asarray(array[indices]), device=device)


@torch.inference_mode()
def forward_arrays(model, head, inputs, indices, device):
    h, z = [], []
    for batch in chunked(indices):
        x = read_tensor(inputs, batch, device)
        features = model(x) if model is not None else x
        h.append(features.cpu().numpy())
        if head is not None:
            z.append(head(features).cpu().numpy())
    return np.concatenate(h), np.concatenate(z) if z else None


def geometry(wave, valid_mask, with_coupled):
    out, _, _ = shrink.extract_shrinkage_cache(wave, valid_mask)
    features = {"euc40_s20": out["euc_full40_s20"], "riem40_s20": out["riem_full40_s20"]}
    low = []
    for i, (row, length) in enumerate(zip(wave, valid_mask.sum(1))):
        length = int(length)
        hp = phcm.prior.highpass(row, length)[phcm.prior.SELECT]
        peaks = phcm.prior.detect_r(hp, length)
        q, s, _, _ = phcm.prepare_windows(hp.astype(np.float64), peaks, length, phcm.prior.MAX_BEATS)
        arr = np.zeros((2, 40), dtype=np.float32)
        if len(q) >= 3:
            qc, sc = [phcm.shrink_correlations(phcm.corr_mats(w)) for w in (q, s)]
            scale = np.sqrt(np.mean(q ** 2, axis=(0, 2), keepdims=True))
            energy = phcm.energy(q / scale)
            for j, name in enumerate(("corr40_euc_low", "corr40_lsm")):
                stat, error = phcm.corr_summary(qc, sc, name)
                if error > 1e-7:
                    raise ValueError(f"LSM did not converge for dev position {i}: {error}")
                arr[j] = np.r_[stat, energy]
        low.append(arr)
    euclidean, lsm = np.stack(low, axis=1)
    features.update(euc40_low=euclidean, corr40_lsm=lsm)
    if with_coupled:
        c, _, _ = coupled.extract_morph_rhythm_cache(wave, valid_mask)
        features.update(euc60=c["euc_full60_coupled"], riem60=c["riem_full60_coupled"])
    assert all(np.isfinite(x).all() for x in features.values())
    return features


def load_npz(path, rows):
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["rows"], rows):
            raise ValueError(f"Row mismatch: {path}")
        return {k: z[k] for k in z.files if k != "rows"}


def extract(data, device):
    configure(101)
    perm = lead_audit(data)
    model = make_backbone(device)
    full = np.arange(len(data["rows"]))
    audit = np.flatnonzero((data["role"] == "V") & (data["site"] != "cpsc_supplemental"))
    for condition, ix in (("clean", full), ("gain", audit), ("mixing", audit)):
        path = OUT / f"input_{condition}.npy"
        waves = prepare_inputs(data, ix, perm, path, None if condition == "clean" else condition)
        h, _ = forward_arrays(model, None, np.load(path, mmap_mode="r"), np.arange(len(ix)), device)
        assert h.shape == (len(ix), 1024) and np.isfinite(h).all()
        atomic_savez(OUT / f"embed_{condition}.npz", rows=data["rows"][ix], h_fm_raw=h)
        print(f"EMBED_DONE condition={condition} n={len(ix)}", flush=True)
        geo = geometry(data["wave"] if waves is None else waves, data["valid_mask"][ix], condition == "clean")
        atomic_savez(OUT / f"geometry_{condition}.npz", rows=data["rows"][ix], **geo)
        print(f"GEOMETRY_DONE condition={condition} n={len(ix)}", flush=True)


def stage1_path(arm, seed, held, suffix):
    return OUT / "stage1" / f"seed{seed}" / f"{held}__{arm}.{suffix}"


def fit_stage1(data, arm, seed, held, inputs, initial_state, device):
    fit, val, _ = fold(data, held)
    configure(seed)
    model = None
    head = make_head(device)
    groups = [{"params": head.parameters(), "lr": 3e-4}]
    if arm == "fm_ft_mt4":
        model = make_backbone(device, initial_state)
        top = model.stage_list[-1].requires_grad_(True)
        groups.append({"params": top.parameters(), "lr": 3e-5})
    opt = torch.optim.AdamW(groups, weight_decay=.02, fused=False)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 7777)
    y = torch.as_tensor(np.where(data["m4"], data["y4"], 0), device=device)
    mask = torch.as_tensor(data["m4"], device=device)
    lengths = torch.as_tensor(data["lengths"] * 5, device=device)
    val_src, val_y = data["source"][val], data["y"][val]
    val_sources = np.unique(val_src)
    val_y = val_y.astype(int)
    best_ap = -np.inf
    batch_size, max_epochs, patience = (32, 24, 5) if model is not None else (128, 100, 10)
    for epoch in range(1, max_epochs + 1):
        head.train()
        for ix in chunked(rng.permutation(fit), batch_size):
            xb = read_tensor(inputs, ix, device)
            if model is not None:
                xb = model(augment(xb, lengths[ix], gen))
            opt.zero_grad(set_to_none=True)
            masked_loss(head(xb), y[ix], mask[ix]).backward()
            opt.step()
        head.eval()
        _, v = forward_arrays(model, head, inputs, val, device)
        score = mt4.macro_val_ap(val_y, val_src, val_sources, v[:, 0])
        if score > best_ap:
            best_ap, best_ep = score, epoch
            best_head = cpu_state(head)
            best_top = cpu_state(top) if model is not None else None
        print(f"STAGE1_EPOCH arm={arm} seed={seed} held={held} epoch={epoch} val_ap={score:.6f}", flush=True)
        if epoch - best_ep >= patience:
            break

    head.load_state_dict(best_head)
    if model is not None:
        top.load_state_dict(best_top)
    h, z = forward_arrays(model, head, inputs, np.arange(len(inputs)), device)
    assert h.shape == (len(data["rows"]), 1024) and z.shape == (len(h), 4)
    assert np.isfinite(h).all() and np.isfinite(z).all()
    state_path = stage1_path(arm, seed, held, "pt")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    save_state(state_path, {"head": best_head, "top": best_top})
    atomic_savez(stage1_path(arm, seed, held, "npz"), rows=data["rows"], h_all=h,
                 z_all=z, macro_val_ap=best_ap, best_epoch=best_ep)
    print(f"STAGE1_DONE arm={arm} seed={seed} held={held} best_epoch={best_ep} val_ap={best_ap:.6f}", flush=True)


def train_stage1(data, device):
    embeddings = load_npz(OUT / "embed_clean.npz", data["rows"])["h_fm_raw"]
    clean = np.load(OUT / "input_clean.npy", mmap_mode="r")
    state = checkpoint_state()
    for arm, inputs in zip(STAGE1, (embeddings, clean)):
        for seed in SEEDS:
            for held in HELD:
                fit_stage1(data, arm, seed, held, inputs, state, device)


def calibrated(logits, data, val):
    probabilities = np.empty_like(logits, dtype=np.float64)
    temps = []
    for j in range(4):
        ix = val[data["m4"][val, j] != 0]
        if len(np.unique(data["y4"][ix, j])) == 2:
            temp = float(mt4.fit_temperature(logits[ix, j].astype(np.float64), data["y4"][ix, j]))
        else:
            temp = 1.0
        probabilities[:, j] = expit(logits[:, j].astype(np.float64) / temp)
        temps.append(temp)
    return probabilities, temps


def fit_adapter(h, z, geo, data, fit, val, seed, device, *, max_epochs=60):
    configure(seed + 40000)
    if geo is None:
        mu, sigma = np.empty(0, np.float32), np.empty(0, np.float32)
        features = h
    else:
        mu, sigma = geo[fit].mean(0), np.maximum(geo[fit].std(0), 1e-6)
        features = np.column_stack((h, (geo - mu) / sigma))
    x_in = torch.as_tensor(features, device=device)
    z_base = torch.as_tensor(z, device=device)
    y = torch.as_tensor(data["y"].astype(np.float32), device=device)
    src, validation_y = data["source"][val], data["y"][val]
    val_sources = np.unique(src)
    head = shrink.SingleConcatHead(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2, fused=False)
    rng = np.random.default_rng(seed + 700)
    best = mt4.macro_val_ap(validation_y, src, val_sources, z[val])
    best_ep, state = 0, cpu_state(head)
    for ep in range(1, max_epochs + 1):
        head.train()
        for ix in chunked(rng.permutation(fit), 64):
            optimizer.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(head(z_base[ix], x_in[ix]), y[ix]).backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            val_z = head(z_base[val], x_in[val]).cpu().numpy()
        score = mt4.macro_val_ap(validation_y, src, val_sources, val_z)
        if score > best:
            best, best_ep, state = score, ep, cpu_state(head)
        if ep - best_ep >= 10:
            break
    head.load_state_dict(state)
    with torch.inference_mode():
        adjusted = head(z_base, x_in).cpu().numpy()
    return adjusted, {"head": state, "mu": torch.from_numpy(mu), "sigma": torch.from_numpy(sigma)}, best_ep


def prediction_path(seed, held, arm):
    return OUT / "predictions" / f"seed{seed}" / f"{held}__{arm}.npz"


def train_stage2(data, device):
    geo_map = load_npz(OUT / "geometry_clean.npz", data["rows"])
    choices = {}
    for seed in SEEDS:
        for held in HELD:
            fit, val, target = fold(data, held)
            frozen = {arm: load_npz(stage1_path(arm, seed, held, "npz"), data["rows"]) for arm in STAGE1}
            # Ties go to the frozen linear probe. The only selection statistic is non-target V PVC AP.
            winner = max(STAGE1, key=lambda arm: float(frozen[arm]["macro_val_ap"]))
            choices[f"{seed}/{held}"] = {
                "selected": winner,
                "macro_val_ap": {arm: float(frozen[arm]["macro_val_ap"]) for arm in STAGE1},
                "epoch": {arm: int(frozen[arm]["best_epoch"]) for arm in STAGE1},
            }

            def save_preds(arm, prob, temps, epoch):
                atomic_savez(prediction_path(seed, held, arm),
                             val_rows=data["rows"][val], target_rows=data["rows"][target],
                             val_prob=prob[val], target_prob=prob[target],
                             temperature=np.asarray(temps), best_epoch=epoch)

            for arm in STAGE1:
                p, t = calibrated(frozen[arm]["z_all"], data, val)
                save_preds(arm, p, t, int(frozen[arm]["best_epoch"]))

            z, h = frozen[winner]["z_all"], frozen[winner]["h_all"]
            p0, t0 = calibrated(z, data, val)
            save_preds(BASE, p0, t0, 0)
            for arm, geo in [(SHAM, None), *((f"fm_concat_{g}", geo_map[g]) for g in GEOS)]:
                logits, state, ep = fit_adapter(h, z[:, 0].copy(), geo, data, fit, val, seed, device)
                final = z.copy()
                final[:, 0] = logits
                probs, temps = calibrated(final, data, val)
                save_preds(arm, probs, temps, ep)
                if arm in AUDIT_ARMS:
                    state["temperature"] = temps[0]
                    save_state(prediction_path(seed, held, arm).with_suffix(".pt"), state)
                if arm == "fm_concat_riem40_s20":
                    prior_path = ROOT / (
                        f".scratch/20261124-mt4-stage2-riemann-concat-and-mlp-6seed/"
                        f"bigru/seed{seed}/{held}__mt4_concat_riem40_s20.npz"
                    )
                    with np.load(prior_path, allow_pickle=False) as prior:
                        assert np.array_equal(prior["val_idx"], val)
                        assert np.array_equal(prior["tgt_idx"], target)
                        blended = probs.copy()
                        blended[val, 0] = .5 * (probs[val, 0] + prior["val_probs_cal"])
                        blended[target, 0] = .5 * (probs[target, 0] + prior["tgt_probs_cal"])
                    save_preds(ENSEMBLE, blended, [], 0)
            print(f"STAGE2_DONE seed={seed} held={held} winner={winner}", flush=True)
    write_json(OUT / "selection.json", choices)


def perturbation_audit(data, device):
    choices = json.loads((OUT / "selection.json").read_text())
    all_ix = np.flatnonzero((data["role"] == "V") & (data["site"] != "cpsc_supplemental"))
    state = checkpoint_state()
    for condition in ("gain", "mixing"):
        inputs = np.load(OUT / f"input_{condition}.npy", mmap_mode="r")
        geo = load_npz(OUT / f"geometry_{condition}.npz", data["rows"][all_ix])
        fm_raw = load_npz(OUT / f"embed_{condition}.npz", data["rows"][all_ix])["h_fm_raw"]
        for seed in SEEDS:
            for held in HELD:
                positions = np.flatnonzero(data["source"][all_ix] == held)
                winner = choices[f"{seed}/{held}"]["selected"]
                s1 = torch.load(stage1_path(winner, seed, held, "pt"), weights_only=True, map_location="cpu")
                head = make_head(device).eval()
                head.load_state_dict(s1["head"])
                model, source = None, fm_raw
                if s1["top"] is not None:
                    model = make_backbone(device, state)
                    model.stage_list[-1].load_state_dict(s1["top"])
                    source = inputs
                h, z = forward_arrays(model, head, source, positions, device)
                base = z[:, 0].copy()
                with np.load(prediction_path(seed, held, BASE), allow_pickle=False) as clean:
                    preds = {BASE: expit(base.astype(np.float64) / float(clean["temperature"][0]))}
                for arm in AUDIT_ARMS[1:]:
                    adapter = torch.load(prediction_path(seed, held, arm).with_suffix(".pt"),
                                         weights_only=True, map_location="cpu")
                    g = geo[arm.removeprefix("fm_concat_")][positions]
                    inp = np.column_stack((h, (g - adapter["mu"].numpy()) / adapter["sigma"].numpy()))
                    net = shrink.SingleConcatHead(inp.shape[1]).to(device).eval()
                    net.load_state_dict(adapter["head"])
                    with torch.inference_mode():
                        z_pert = net(torch.as_tensor(base, device=device),
                                     torch.as_tensor(inp, device=device)).cpu().numpy()
                    preds[arm] = expit(z_pert.astype(np.float64) / adapter["temperature"])
                assert all(np.isfinite(p).all() for p in preds.values())
                atomic_savez(OUT / "perturbed" / f"seed{seed}" / f"{held}__{condition}.npz",
                             rows=data["rows"][all_ix[positions]], **preds)
        print(f"PERTURBATION_DONE condition={condition}", flush=True)


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator != 0)
    # Tied validation F1 uses the higher threshold.
    index = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[index])


def specificity_threshold(y, p):
    negative = np.sort(p[y == 0])
    # Place equality on the negative side of the validation order statistic.
    index = len(negative) - math.floor(.05 * len(negative)) - 1
    return float(np.nextafter(negative[index], np.inf))


def workpoint(y, alert):
    tp = int(y[alert].sum())
    fp = int(alert.sum()) - tp
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return {
        "F1": 2 * tp / max(1, 2 * tp + fp + fn), "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn), "specificity": tn / max(1, tn + fp),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def grouped_draws(groups, seed):
    _, inv = np.unique(groups, return_inverse=True)
    n = int(inv.max()) + 1
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=BOOT_DRAWS)
    return inv, weights


def ci(draws):
    good = draws[np.isfinite(draws)]
    return [float(x) for x in np.quantile(good, [.025, .975])] if len(good) else None


def two_sided(draws):
    x = draws[np.isfinite(draws)]
    if not len(x):
        return None
    return float(min(1, 2 * (1 + min((x <= 0).sum(), (x >= 0).sum())) / (len(x) + 1)))


def load_predictions(data):
    results, thresholds = {}, {}
    for held in HELD:
        _, val, target = fold(data, held)
        results[held], thresholds[held] = {}, {}
        for arm in ARMS:
            v, p = [], []
            for seed in SEEDS:
                path = prediction_path(seed, held, arm)
                with np.load(path, allow_pickle=False) as z:
                    assert np.array_equal(z["val_rows"], data["rows"][val])
                    assert np.array_equal(z["target_rows"], data["rows"][target])
                    v.append(z["val_prob"])
                    p.append(z["target_prob"])
            final_val = np.mean(v, axis=0)[:, 0]
            y = data["y"][val]
            results[held][arm] = np.stack(p)
            thresholds[held][arm] = {
                "F1_tau_V": best_f1_threshold(y, final_val), "Sp95_tau_V": specificity_threshold(y, final_val),
            }
    return results, thresholds


def eval_cohort(data, cohorts, predictions, thresholds):
    indices, alerts, scores = [], {arm: [[], []] for arm in ARMS}, {arm: [] for arm in ARMS}
    alarm_budget = 0
    for _, held, site in cohorts:
        _, _, target = fold(data, held)
        sub = data["site"][target] == site
        indices.extend(target[sub])
        for arm in ARMS:
            p = predictions[held][arm][:, sub]
            ens = p.mean(0)
            scores[arm].append(p)
            thr = thresholds[held][arm]
            alerts[arm][0].extend(ens[:, 0] >= thr["F1_tau_V"])
            alarm = ens[:, 0] >= thr["Sp95_tau_V"]
            alerts[arm][1].extend(alarm)
            if arm == BASE:
                alarm_budget += int(alarm.sum())
    ix = np.asarray(indices, dtype=int)
    y = data["y"][ix]
    groups = np.char.add(np.char.add(data["source"][ix], "::"), data["groups"][ix])
    inv, weights = grouped_draws(groups, 20261125)
    outputs, draws = {}, {}
    for arm in ARMS:
        p = np.concatenate(scores[arm], axis=1)
        mean_p = p.mean(0)
        score = mean_p[:, 0]
        draws[arm] = vectorized_ap_bootstrap(y, score, inv, weights)
        per_disease = {}
        for j, task in enumerate(TASKS):
            mask = data["m4"][ix, j] == 1
            labels = data["y4"][ix[mask], j]
            per_disease[task] = float(average_precision_score(labels, mean_p[mask, j])) if len(np.unique(labels)) == 2 else None
        valid_tasks = [ap for ap in per_disease.values() if ap is not None]
        outputs[arm] = {
            "AP": float(average_precision_score(y, score)),
            "AP_ci95_patient_bootstrap": ci(draws[arm]),
            "AP_by_seed": [float(average_precision_score(y, row[:, 0])) for row in p],
            "AUROC": float(roc_auc_score(y, score)),
            "Brier": float(np.mean((score - y) ** 2)),
            "at_0.5": workpoint(y, score >= .5),
            "at_F1_tau_V": workpoint(y, np.asarray(alerts[arm][0])),
            "at_Sp95_tau_V": workpoint(y, np.asarray(alerts[arm][1])),
            "EqTP": int(y[np.lexsort((data["rows"][ix], -score))[:alarm_budget]].sum()),
            "AP_by_disease": per_disease,
            "macro_AP_four_diseases": float(np.mean(valid_tasks)) if len(valid_tasks) == 4 else None,
        }
    pairs = [(arm, BASE) for arm in ARMS if arm != BASE]
    for geom, euclidean in (("riem40_s20", "euc40_s20"), ("corr40_lsm", "euc40_low"), ("riem60", "euc60")):
        pairs.extend(((f"fm_concat_{geom}", SHAM), (f"fm_concat_{geom}", f"fm_concat_{euclidean}")))
    contrasts = {}
    for arm, reference in pairs:
        a, b = outputs[arm], outputs[reference]
        resamples = draws[arm] - draws[reference]
        seed_diff = np.subtract(a["AP_by_seed"], b["AP_by_seed"])
        contrasts[f"{arm}_minus_{reference}"] = {
            "delta_AP": a["AP"] - b["AP"], "delta_AP_ci95": ci(resamples),
            "p_AP_two_sided": two_sided(resamples), "positive_seeds": int((seed_diff > 0).sum()),
            "delta_AP_by_seed": seed_diff.tolist(), "delta_Brier": a["Brier"] - b["Brier"],
            "delta_F1_at_tau_V": a["at_F1_tau_V"]["F1"] - b["at_F1_tau_V"]["F1"],
        }
    return {"n": len(ix), "positive": int(y.sum()), "n_groups": len(np.unique(groups)),
            "EqTP_budget": alarm_budget, "arms": outputs, "contrasts": contrasts}


def summarize_perturbations(data, predictions):
    ix = np.flatnonzero((data["role"] == "V") & (data["site"] != "cpsc_supplemental"))
    y = data["y"][ix]
    groups = np.char.add(np.char.add(data["source"][ix], "::"), data["groups"][ix])
    inv, weights = grouped_draws(groups, 20261125)
    clean = {arm: np.empty(len(ix)) for arm in AUDIT_ARMS}
    for held in HELD:
        _, _, target = fold(data, held)
        sub = data["site"][target] != "cpsc_supplemental"
        pos = data["source"][ix] == held
        assert np.array_equal(ix[pos], target[sub])
        for arm in AUDIT_ARMS:
            clean[arm][pos] = predictions[held][arm][:, sub, 0].mean(0)
    clean_draw = {arm: vectorized_ap_bootstrap(y, p, inv, weights) for arm, p in clean.items()}
    report = {}
    for condition in ("gain", "mixing"):
        scores = {arm: np.empty(len(ix)) for arm in AUDIT_ARMS}
        for held in HELD:
            pos = data["source"][ix] == held
            draws = [load_npz(OUT / "perturbed" / f"seed{s}" / f"{held}__{condition}.npz",
                              data["rows"][ix[pos]]) for s in SEEDS]
            for arm in AUDIT_ARMS:
                scores[arm][pos] = np.mean([draw[arm] for draw in draws], axis=0)
        output, degradation = {}, {}
        for arm in AUDIT_ARMS:
            degradation[arm] = clean_draw[arm] - vectorized_ap_bootstrap(y, scores[arm], inv, weights)
            clean_ap = float(average_precision_score(y, clean[arm]))
            perturbed_ap = float(average_precision_score(y, scores[arm]))
            output[arm] = {"clean_AP": clean_ap, "perturbed_AP": perturbed_ap,
                           "AP_drop": clean_ap - perturbed_ap, "AP_drop_ci95": ci(degradation[arm])}
        for arm in AUDIT_ARMS[1:]:
            protection = degradation[BASE] - degradation[arm]
            output[arm]["drop_reduction_vs_fm_only"] = output[BASE]["AP_drop"] - output[arm]["AP_drop"]
            output[arm]["drop_reduction_ci95"] = ci(protection)
            output[arm]["drop_reduction_p_two_sided"] = two_sided(protection)
        report[condition] = output
    return report


def summarize(data):
    predictions, thresholds = load_predictions(data)
    cohorts = {cohort[0]: eval_cohort(data, [cohort], predictions, thresholds) for cohort in COHORTS}
    cohorts["pooled_3main"] = eval_cohort(data, COHORTS[:3], predictions, thresholds)
    write_json(OUT / "summary.json", {
        "checkpoint_sha256": CHECKPOINT_SHA, "seed_list": list(SEEDS), "patient_bootstrap_draws": BOOT_DRAWS,
        "selection": json.loads((OUT / "selection.json").read_text()),
        "lead_audit": json.loads((OUT / "lead_audit.json").read_text()),
        "thresholds_by_held_source": thresholds, "cohorts": cohorts,
        "perturbations_pooled_3main": summarize_perturbations(data, predictions),
        "notes": {
            "pooling": "Mean six seed probabilities within the LOSO fold then concatenate reporting cohorts.",
            "non_PVC": "Stage 2 and the ensemble modify PVC only. PAC/AF/RBBB inherit the chosen ECGFounder Stage 1 predictions.",
            "EqTP": "Count true positives at a common target alarm budget set by FM-only with the non-target-V Sp95 threshold.",
            "contrast": "Two-sided paired patient bootstrap tail probability, unadjusted.",
            "grouping": "PTB-XL uses patient IDs. Chapman-Ningbo uses the frozen record proxy, and CPSC uses restored-file identity. Patient-level independence is unverified for the two proxy sources.",
        },
    })
    print("SUMMARY_DONE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = {"smoke": smoke, "extract": extract, "train_stage1": train_stage1,
             "train_stage2": train_stage2, "perturbation_audit": perturbation_audit, "summarize": summarize}
    parser.add_argument("--mode", required=True, choices=modes)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("Run CUDA stages with exactly one claimed GPU visible")
    print(f"START mode={args.mode} device={args.device}", flush=True)
    data = load_data()
    if args.mode == "summarize":
        summarize(data)
    else:
        modes[args.mode](data, torch.device(args.device))


if __name__ == "__main__":
    main()
