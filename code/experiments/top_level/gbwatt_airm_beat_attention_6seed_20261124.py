"""GBWAtt-AIRM experiment on a separately materialized, development-only bundle."""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.preprocessing import RobustScaler
from torch import nn
from torch.nn import functional as F

from airm_record_targeted_cov_6seed_20261124 import (
    build_record_targeted_covs, compute_corr40_perturbed, sample_perturbations, sym,
)
from beat_riemann_gated_dl_20261123 import (
    SELECT,
    frozen,
    load_tv_data,
    make_deranged_beats,
    set_deterministic,
    threshold_at_sp95,
)
from dual_stream_beat_riemann_dl_20261123 import vectorized_ap_bootstrap
from features import detect_r, highpass
from riem_component_shrinkage_6seed_20261123 import SingleConcatHead
from two_stage_beat_riemann_dl_20261123 import Stage1Inception, fit_temperature, sigmoid_np

MAX_BEATS = 24
ARMS = (
    "stage1_base", "stage2_global_only", "stage2_corr40_rec",
    "gbwatt_wave_only", "gbwatt_euc_corr", "gbwatt_airm_corr_shuffle",
    "gbwatt_airm_corr", "gbwatt_airm_cov", "gbwatt_airm_corr_plus_corr40",
)
SOURCES = ("PTB-XL", "Chapman-Ningbo", "CPSC")
SEEDS = tuple(range(101, 107))
COHORTS = ("ptb_xl", "chapman_ningbo", "cpsc_public", "cpsc_supplemental")
CONDITIONS = ("clean", "gain", "affine")
EYE = np.eye(8)


def spectral(matrices, fn, positive=True):
    eigenvalues, vectors = np.linalg.eigh(sym(matrices))
    if positive and not np.all(eigenvalues > 0):
        raise ValueError("Non-positive SPD eigenvalue")
    return sym((vectors * fn(eigenvalues)[..., None, :]) @ vectors.swapaxes(-1, -2))


def inverse_sqrt(matrices):
    return spectral(matrices, lambda values: values ** -0.5)


def karcher(matrices, weights, steps):
    mean = sym(np.einsum("ij,jkl->ikl", weights, matrices))
    for _ in range(steps):
        root = spectral(mean, np.sqrt)
        inverse = inverse_sqrt(mean)
        whitened = sym(inverse[:, None] @ matrices[None] @ inverse[:, None])
        tangent = sym(np.einsum("ij,ijkl->ikl", weights, spectral(whitened, np.log)))
        mean = sym(root @ spectral(tangent, np.exp, positive=False) @ root)
    return mean


def airm_from_identity(matrices):
    eigenvalues = np.linalg.eigvalsh(sym(matrices))
    if not np.all(eigenvalues > 0):
        raise ValueError("Non-positive SPD eigenvalue in distance")
    return np.linalg.norm(np.log(eigenvalues), axis=-1)


def geometry(matrices, euclidean=False):
    n = len(matrices)
    if euclidean:
        distance = np.linalg.norm(matrices[:, None] - matrices[None], axis=(-2, -1))
    else:
        inverse = inverse_sqrt(matrices)
        distance = airm_from_identity(inverse[:, None] @ matrices[None] @ inverse[:, None])
        distance = (distance + distance.T) * 0.5
    np.fill_diagonal(distance, 0.0)
    off = ~np.eye(n, dtype=bool)
    squared = distance**2
    tau = max(float(np.median(squared[off])), 1e-4) if n > 1 else 1.0
    log_weights = -squared / tau
    log_weights -= np.logaddexp.reduce(log_weights, axis=1)[:, None]
    weights = np.exp(log_weights)
    if euclidean:
        means = np.einsum("ij,jkl->ikl", weights, matrices)
        d_p = np.linalg.norm(matrices - EYE, axis=(-2, -1))
        d_b = np.linalg.norm(means - EYE, axis=(-2, -1))
        d_bp = np.linalg.norm(means - matrices, axis=(-2, -1))
    else:
        means = karcher(matrices, weights, steps=5)
        d_p = airm_from_identity(matrices)
        d_b = airm_from_identity(means)
        d_bp = airm_from_identity(inverse @ means @ inverse)
    if n > 1:
        entropy = -(weights * log_weights).sum(axis=1) / np.log(n)
        max_neighbor = weights[off].reshape(n, n - 1).max(axis=1)
        neighbors = distance[off].reshape(n, n - 1)
        mean_neighbor, std_neighbor = neighbors.mean(axis=1), neighbors.std(axis=1)
    else:
        entropy = max_neighbor = mean_neighbor = std_neighbor = np.zeros(n)
    features = np.column_stack((d_p, d_b, d_bp, entropy, weights.diagonal(),
                                max_neighbor, mean_neighbor, std_neighbor))
    return squared, tau, features, weights, means


def whiten(matrices):
    center = karcher(matrices, np.full((1, len(matrices)), 1 / len(matrices)), steps=6)[0]
    inverse = inverse_sqrt(center)
    return sym(inverse @ matrices @ inverse)


def extract_geometry(windows):
    centered = windows - windows.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    normalized = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
    correlation = 0.90 * (normalized @ normalized.swapaxes(-1, -2)) + 0.10 * EYE
    covariance, degenerate, _, _ = build_record_targeted_covs(centered, 0.05)
    p_corr, p_cov = whiten(correlation), whiten(covariance)
    minimum = min(float(np.linalg.eigvalsh(m).min()) for m in (correlation, covariance, p_corr, p_cov))
    return {
        "corr": geometry(p_corr), "cov": geometry(p_cov), "euc": geometry(p_corr, euclidean=True),
    }, bool(degenerate), minimum


def detected_windows(wave, valid):
    """Extract 100 Hz QRS beat windows [-10, +15) matching frozen Stage1Inception.extract_frozen."""
    n_valid = max(min(int(valid.sum()), 1000), 0)
    if n_valid < 30:
        return np.empty(0, dtype=np.int64), np.empty((0, 8, 25), dtype=np.float64)
    xf = np.asarray(highpass(wave, n_valid)[SELECT], dtype=np.float64)
    if not np.isfinite(xf).all():
        raise ValueError("Non-finite filtered 100 Hz development waveform")
    peaks = detect_r(xf, n_valid)
    peaks = peaks[(peaks >= 10) & (peaks <= n_valid - 15)]
    if len(peaks) == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 8, 25), dtype=np.float64)
    windows = xf[:, peaks[:, None] + np.arange(-10, 15)].transpose(1, 0, 2)
    centered = windows - windows.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    good = (norms > 0).all(axis=(1, 2)) & np.isfinite(norms).all(axis=(1, 2))
    peaks = peaks[good]
    windows = windows[good]
    if len(peaks) > MAX_BEATS:
        take = np.linspace(0, len(peaks) - 1, MAX_BEATS).round().astype(int)
        peaks = peaks[take]
        windows = windows[take]
    return peaks, windows


class BeatResidual(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.wave_only = arm == "gbwatt_wave_only"
        self.beat_proj = nn.Linear(256, 64)
        self.val_proj = nn.Linear(256, 64)
        self.geo_enc = nn.Linear(8, 32)
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.pool_content = nn.Linear(224, 64)
        self.pool_gate = nn.Linear(224, 64)
        self.pool_score = nn.Linear(64, 1)
        self.head = SingleConcatHead(320 + (40 if arm.endswith("plus_corr40") else 0))

    @staticmethod
    def masked_softmax(logits, mask):
        probs = torch.softmax(logits.masked_fill(~mask, torch.finfo(logits.dtype).min), dim=-1)
        return probs.masked_fill(~mask, 0)

    def forward(self, base, global_features, hb, mask, distance, geo, record_features):
        values = self.val_proj(hb)
        beat = self.beat_proj(hb)
        # Reuse the beat projection as the query/key map so arm parameter counts match.
        logits = beat @ beat.transpose(1, 2) / 8 if self.wave_only else -distance
        attention = self.masked_softmax(logits / self.log_scale.exp(), mask[:, None, :])
        aggregate = attention @ values
        beat_input = torch.cat((beat, aggregate, beat - aggregate, self.geo_enc(geo)), dim=-1)
        gated = torch.tanh(self.pool_content(beat_input)) * torch.sigmoid(self.pool_gate(beat_input))
        pooling = self.masked_softmax(self.pool_score(gated).squeeze(-1), mask)
        pooled = (pooling.unsqueeze(-1) * gated).sum(dim=1)
        inputs = torch.cat((global_features, pooled, record_features), dim=1)
        return self.head(base, inputs)


def load_dev(root):
    data = load_tv_data(root)
    if (
        len(data["rows"]) != 7112
        or set(data["source"]) != set(SOURCES)
        or set(data["site"]) != set(COHORTS)
        or set(data["role"]) != {"T", "V"}
        or data["wave"].shape != (7112, 12, 1000)
        or data["valid_mask"].shape != (7112, 1000)
    ):
        raise ValueError("Unexpected frozen four-cohort development T/V bundle")
    return data


def audit_drift(clean, new):
    return {
        "D_sq": float(np.max(np.abs(clean[0] - new[0]))),
        "geo_beat": float(np.max(np.abs(clean[2] - new[2]))),
        "attention": float(np.max(np.abs(clean[3] - new[3]))),
        "frechet_spectrum": float(np.max(np.abs(
            np.linalg.eigvalsh(clean[4]) - np.linalg.eigvalsh(new[4])))),
    }


def precompute_record(item):
    index, wave, valid, transforms = item
    peaks, windows = detected_windows(wave, valid)
    results = {}
    corr40 = {}
    if len(peaks):
        results["clean"] = extract_geometry(windows)
    for condition, transform in transforms.items():
        if len(peaks):
            results[condition] = extract_geometry(transform @ windows)
        corr40[condition] = compute_corr40_perturbed(
            wave[None], valid[None], [transform],
        )[0]
    return index, peaks, results, corr40


def write_json(path, value):
    with path.with_suffix(".tmp").open("w") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")
    path.with_suffix(".tmp").replace(path)


def precompute(data, corr40, out, workers):
    n = len(data["rows"])
    holdout = np.flatnonzero(data["role"] == "V")
    transforms = {
        cond: dict(zip(holdout, sample_perturbations(len(holdout), cond, 20261124 + offset)))
        for offset, cond in enumerate(CONDITIONS[1:])
    }
    cache = {"rows": data["rows"], "beat_pos": np.zeros((n, MAX_BEATS), dtype=np.int64),
             "beat_mask": np.zeros((n, MAX_BEATS), dtype=bool), "clean_corr40": corr40}
    drift = {cond: {branch: [] for branch in ("corr", "cov", "euc")} for cond in CONDITIONS[1:]}
    degenerate = dict.fromkeys(CONDITIONS, 0)
    min_eigenvalue = None
    val_offset = dict(zip(holdout, range(len(holdout))))
    for cond in CONDITIONS:
        size = n if cond == "clean" else len(holdout)
        if cond != "clean":
            cache[f"{cond}_corr40"] = np.zeros((size, 40), dtype=np.float32)
        for branch in ("corr", "cov", "euc"):
            cache[f"{cond}_{branch}_D_sq"] = np.zeros((size, MAX_BEATS, MAX_BEATS), dtype=np.float64)
            cache[f"{cond}_{branch}_tau"] = np.ones(size, dtype=np.float64)
            cache[f"{cond}_{branch}_geo"] = np.zeros((size, MAX_BEATS, 8), dtype=np.float64)
    items = (
        (i, data["wave"][i], data["valid_mask"][i],
         {cond: mapping[i] for cond, mapping in transforms.items() if i in mapping})
        for i in range(n)
    )
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, peaks, geom, rec in executor.map(precompute_record, items, chunksize=8):
            m = len(peaks)
            cache["beat_pos"][i, :m] = peaks
            cache["beat_mask"][i, :m] = True
            for cond, features in rec.items():
                cache[f"{cond}_corr40"][val_offset[i]] = features
            for cond, (branches, deg, minimum) in geom.items():
                if minimum <= 0:
                    raise ValueError(f"Non-positive eigenvalue at development row offset {i}")
                min_eigenvalue = minimum if min_eigenvalue is None else min(min_eigenvalue, minimum)
                degenerate[cond] += int(deg)
                dest = i if cond == "clean" else val_offset[i]
                for name, result in branches.items():
                    squared, tau, features, attention, means = result
                    if not all(np.isfinite(a).all() for a in result):
                        raise ValueError(f"Non-finite geometry at development row offset {i}")
                    cache[f"{cond}_{name}_D_sq"][dest, :m, :m] = squared
                    cache[f"{cond}_{name}_tau"][dest] = tau
                    cache[f"{cond}_{name}_geo"][dest, :m] = features
                    if cond != "clean" and (name != "cov" or not (deg or geom["clean"][1])):
                        drift[cond][name].append(audit_drift(geom["clean"][0][name], result))
            if (i + 1) % 250 == 0:
                print(f"precompute {i + 1}/{n}", flush=True)
    mask = cache["beat_mask"]
    if not np.all(data["valid_mask"][np.arange(n)[:, None], cache["beat_pos"]][mask] > 0.5):
        raise ValueError("R peak references padding")
    audits = {
        cond: {branch: {
            "n": len(rows),
            "max": {metric: max(row[metric] for row in rows) for metric in rows[0]} if rows else {},
            "median": {metric: float(np.median([row[metric] for row in rows]))
                       for metric in rows[0]} if rows else {},
        } for branch, rows in branches.items()} for cond, branches in drift.items()
    }
    write_json(out / "audit.json", {
        "development_records": n, "validation_records": len(holdout),
        "records_without_beats": int((mask.sum(axis=1) == 0).sum()),
        "validation_without_beats": int((mask[holdout].sum(axis=1) == 0).sum()),
        "degenerate_covariance_records": degenerate, "min_spd_eigenvalue": min_eigenvalue,
        "derangement_eligible_fraction": float((mask.sum(axis=1) >= 2).mean()),
        "validation_derangement_eligible_fraction": float((mask[holdout].sum(axis=1) >= 2).mean()),
        "drift": audits,
    })
    save_npz(out / "beat_gbwatt_cache.npz", cache)


def save_npz(path, values):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def mean_source_ap(data, idx, scores):
    return float(np.mean([
        average_precision_score(data["y"][idx][data["source"][idx] == source],
                                scores[data["source"][idx] == source])
        for source in np.unique(data["source"][idx])
    ]))


def batches(indices, batch_size):
    return np.array_split(indices, max(1, math.ceil(len(indices) / batch_size)))


def state_copy(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def freeze_stage1(data, positions, fit, val, target, seed, device, smoke=False):
    waves = data["wave"][fit]
    weights = data["valid_mask"][fit, None, :]
    denom = float(weights.sum())
    mean = (waves * weights).sum(axis=(0, 2)) / denom
    std = np.sqrt(((waves - mean[None, :, None]) ** 2 * weights).sum(axis=(0, 2)) / denom)
    x = ((data["wave"] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    x = torch.as_tensor(x, device=device)
    y = torch.as_tensor(data["y"], dtype=torch.float32, device=device)
    positions = torch.as_tensor(positions, device=device)
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite standardized waveforms")
    set_deterministic(seed)
    model = Stage1Inception().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    best_ap, best_epoch, best_state = -np.inf, 0, None
    for epoch in range(1, (2 if smoke else 100) + 1):
        model.train()
        for batch in batches(rng.permutation(fit), 64):
            optimizer.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(x[batch]), y[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            scores = np.concatenate([model(x[chunk]).cpu().numpy() for chunk in batches(val, 128)])
        ap = mean_source_ap(data, val, scores)
        if ap > best_ap:
            best_ap, best_epoch, best_state = ap, epoch, state_copy(model)
        if not smoke and epoch >= 7 and epoch - best_epoch >= 10:
            break
    model.load_state_dict(best_state)
    needed = np.unique(np.concatenate((fit, val, target)))
    z = torch.zeros(len(x), device=device)
    hg = torch.zeros((len(x), 256), device=device)
    hb = torch.zeros((len(x), MAX_BEATS, 256), device=device)
    with torch.inference_mode():
        for batch in batches(needed, 128):
            z[batch], hg[batch], hb[batch] = model.extract_frozen(x[batch], positions[batch])
    return z, hg, hb, best_epoch


def arm_features(arm, cache, fit, seed, device):
    branch = "euc" if arm == "gbwatt_euc_corr" else ("cov" if arm == "gbwatt_airm_cov" else "corr")
    use_beats = arm.startswith("gbwatt_")
    use_geo = use_beats and arm != "gbwatt_wave_only"
    use_record = arm == "stage2_corr40_rec" or arm.endswith("plus_corr40")
    mask = cache["beat_mask"]
    fit_mask = mask[fit]
    corr40 = cache["clean_corr40"]
    rec_mean, rec_std = corr40[fit].mean(axis=0), np.maximum(corr40[fit].std(axis=0), 1e-6)
    scaler = RobustScaler().fit(cache[f"clean_{branch}_geo"][fit][fit_mask]) if use_geo else None
    perm = make_deranged_beats(np.tile(np.arange(MAX_BEATS), (len(mask), 1)), mask, seed)
    val_idx = cache["validation_idx"]
    output = {}
    for cond in CONDITIONS:
        idx = np.arange(len(mask)) if cond == "clean" else val_idx
        visible = mask[idx]
        rec = (cache[f"{cond}_corr40"] - rec_mean) / rec_std if use_record else np.empty((len(idx), 0))
        distance = np.zeros((len(idx), MAX_BEATS, MAX_BEATS), dtype=np.float32)
        geo = np.zeros((*visible.shape, 8), dtype=np.float32)
        if use_geo:
            distance = cache[f"{cond}_{branch}_D_sq"] / cache[f"{cond}_{branch}_tau"][:, None, None]
            geo[visible] = scaler.transform(cache[f"{cond}_{branch}_geo"][visible])
            if arm.endswith("shuffle"):
                sel = perm[idx]
                row = np.arange(len(idx))[:, None]
                geo = geo[row, sel]
                distance = distance[row[:, :, None], sel[:, :, None], sel[:, None, :]]
        output[cond] = (
            torch.as_tensor(visible, device=device),
            torch.as_tensor(distance, dtype=torch.float32, device=device),
            torch.as_tensor(geo, device=device),
            torch.as_tensor(rec, dtype=torch.float32, device=device),
        )
    return output


def train_fold(data, cache, held, seed, device, out, smoke=False):
    other, valid = data["source"] != held, data["role"] == "V"
    fit, val, target = np.flatnonzero(other & ~valid), np.flatnonzero(other & valid), np.flatnonzero(~other & valid)
    if smoke:
        fit = np.sort(np.concatenate([fit[data["y"][fit] == label][:24] for label in (0, 1)]))
        val = val[:256]
        target = target[:128]
    z, hg, hb, stage1_epoch = freeze_stage1(data, cache["beat_pos"], fit, val, target, seed, device, smoke)
    val_pos = np.searchsorted(cache["validation_idx"], target)
    y = torch.as_tensor(data["y"], dtype=torch.float32, device=device)
    diagnostics = {}
    for arm in ARMS:
        epoch_best = 0
        if arm == "stage1_base":
            val_logits = z[val].cpu().numpy()
            logits = {cond: z[target].cpu().numpy() for cond in CONDITIONS}
            initialization_error = 0.0
        else:
            set_deterministic(seed + 40000)
            is_beat = arm.startswith("gbwatt_")
            head = (BeatResidual(arm) if is_beat else SingleConcatHead(296 if arm.endswith("corr40_rec") else 256)).to(device)
            features = arm_features(arm, cache, fit, seed, device)
            optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
            rng = np.random.default_rng(seed + 700)

            def forward(indices, condition="clean", offsets=None):
                offset = indices if offsets is None else offsets
                mask, distance, geo, rec = features[condition]
                if is_beat:
                    return head(z[indices], hg[indices], hb[indices], mask[offset],
                                distance[offset], geo[offset], rec[offset])
                return head(z[indices], torch.cat((hg[indices], rec[offset]), dim=1))

            head.eval()
            with torch.inference_mode():
                initial = forward(val)
                initialization_error = float((initial - z[val]).abs().max().item())
                best_ap = mean_source_ap(data, val, initial.cpu().numpy())
            if initialization_error >= 1e-6:
                raise ValueError(f"Stage 2 initialization drift in {arm}")
            best = state_copy(head)
            for epoch in range(1, (2 if smoke else 80) + 1):
                head.train()
                for batch in batches(rng.permutation(fit), 256):
                    optimizer.zero_grad(set_to_none=True)
                    F.binary_cross_entropy_with_logits(forward(batch), y[batch]).backward()
                    optimizer.step()
                head.eval()
                with torch.inference_mode():
                    ap = mean_source_ap(data, val, forward(val).cpu().numpy())
                if ap > best_ap:
                    best_ap, epoch_best, best = ap, epoch, state_copy(head)
                if epoch - epoch_best >= 12:
                    break
            head.load_state_dict(best)
            head.eval()
            with torch.inference_mode():
                val_logits = forward(val).cpu().numpy()
                logits = {
                    cond: forward(target, cond, None if cond == "clean" else val_pos).cpu().numpy()
                    for cond in CONDITIONS
                }
        temperature = fit_temperature(val_logits, data["y"][val])
        result = dict(val_idx=val, tgt_idx=target, val_probs_cal=sigmoid_np(val_logits / temperature),
                      stage1_epoch=stage1_epoch, stage2_epoch=epoch_best, temperature=temperature,
                      initialization_error=initialization_error)
        if arm == "stage1_base":
            result.update(val_logits_raw=val_logits, tgt_logits_raw=logits["clean"])
        result.update({cond: sigmoid_np(array / temperature) for cond, array in logits.items()})
        if not all(np.isfinite(result[key]).all() for key in (*CONDITIONS, "val_probs_cal")):
            raise ValueError(f"Non-finite predictions for {arm}")
        if out is not None:
            save_npz(out / f"{held}__{arm}.npz", result)
        diagnostics[arm] = result
        print(f"seed={seed} held={held} arm={arm} epochs={stage1_epoch}/{epoch_best}", flush=True)
    return diagnostics


def evaluate(y, rows, groups, by_arm, budget, clean=None):
    pairs = [
        (arm, reference)
        for arm in ("gbwatt_airm_corr", "gbwatt_airm_cov")
        for reference in ("gbwatt_euc_corr", "gbwatt_wave_only", "gbwatt_airm_corr_shuffle", "stage2_corr40_rec")
    ] + [("gbwatt_airm_corr_plus_corr40", "stage2_corr40_rec"),
         ("stage2_corr40_rec", "stage1_base"), ("stage2_global_only", "stage1_base")]
    _, inverse = np.unique(groups, return_inverse=True)
    group_count = int(inverse.max()) + 1
    rng = np.random.default_rng(20261124)
    # Keep the patient-level draws paired across every arm and perturbation.
    draws = [rng.multinomial(group_count, np.full(group_count, 1 / group_count), size=250)
             for _ in range(40)]
    metrics, bootstrap = {}, {}
    for arm, per_seed in by_arm.items():
        ensemble = per_seed.mean(axis=0)
        seed_aps = np.array([average_precision_score(y, score) for score in per_seed])
        rank = np.lexsort((rows, -ensemble))
        metrics[arm] = {
            "ens_ap": float(average_precision_score(y, ensemble)), "mean_ap": float(seed_aps.mean()),
            "std_ap": float(seed_aps.std(ddof=1)), "seed_aps": seed_aps.tolist(),
            "ens_auroc": float(roc_auc_score(y, ensemble)), "ens_brier": float(brier_score_loss(y, ensemble)),
            "ens_f1_05": float(f1_score(y, ensemble >= 0.5, zero_division=0)),
            "ens_eq_tp": int(y[rank[:budget]].sum()),
        }
        bootstrap[arm] = np.concatenate([vectorized_ap_bootstrap(y, ensemble, inverse, w) for w in draws])
        observed = vectorized_ap_bootstrap(y, ensemble, inverse, np.ones((1, group_count)))[0]
        if not np.isclose(observed, metrics[arm]["ens_ap"], atol=1e-12, rtol=0):
            raise ValueError("Grouped bootstrap point estimate differs from exact AP")
    contrasts = {}
    for arm, reference in pairs:
        delta = bootstrap[arm] - bootstrap[reference]
        delta = delta[np.isfinite(delta)]
        if len(delta) == 0:
            raise ValueError("No finite grouped bootstrap contrasts")
        a, b = metrics[arm], metrics[reference]
        contrasts[f"{arm}_minus_{reference}"] = {
            f"delta_{metric}": a[f"ens_{metric}"] - b[f"ens_{metric}"]
            for metric in ("ap", "auroc", "brier", "f1_05", "eq_tp")
        }
        contrasts[f"{arm}_minus_{reference}"].update({
            "mean_seed_delta_ap": a["mean_ap"] - b["mean_ap"],
            "positive_seeds": int((np.array(a["seed_aps"]) > b["seed_aps"]).sum()),
            "ci95": np.percentile(delta, [2.5, 97.5]).tolist(),
            "bootstrap_valid": len(delta),
            "p_ap_two_sided": min(1.0, 2 * min((delta <= 0).sum() + 1, (delta >= 0).sum() + 1) / (len(delta) + 1)),
        })
    result = {"n_records": len(y), "n_positive": int(y.sum()), "n_groups": group_count,
              "alarm_budget_K_ens": budget, "arms": metrics, "contrasts": contrasts}
    if clean is not None:
        result["drift_vs_clean"] = {
            arm: {f"delta_{metric}": obs[f"ens_{metric}"] - clean["arms"][arm][f"ens_{metric}"]
                  for metric in ("ap", "auroc", "brier", "f1_05", "eq_tp")}
            for arm, obs in metrics.items()
        }
    return result


def summarize(data, out):
    blocks = {cond: {} for cond in CONDITIONS}
    budget_by_cohort = {}
    reference = {}
    for held in SOURCES:
        target = np.flatnonzero((data["role"] == "V") & (data["source"] == held))
        val = np.flatnonzero((data["role"] == "V") & (data["source"] != held))
        by_arm = {cond: {arm: [] for arm in ARMS} for cond in CONDITIONS}
        base_val = []
        for seed in SEEDS:
            for arm in ARMS:
                with np.load(out / f"seed{seed}" / f"{held}__{arm}.npz", allow_pickle=False) as results:
                    if not np.array_equal(target, results["tgt_idx"]) or not np.array_equal(val, results["val_idx"]):
                        raise ValueError("Prediction indices do not match frozen development folds")
                    for cond in CONDITIONS:
                        by_arm[cond][arm].append(results[cond])
                    if arm == "stage1_base":
                        base_val.append(results["val_probs_cal"])
        threshold = threshold_at_sp95(data["y"][val], np.mean(base_val, axis=0))
        for cohort in np.unique(data["site"][target]):
            choose = data["site"][target] == cohort
            reference[cohort] = target[choose]
            budget_by_cohort[cohort] = int((np.mean(by_arm["clean"]["stage1_base"], axis=0)[choose] >= threshold).sum())
            for cond in CONDITIONS:
                blocks[cond][cohort] = {arm: np.array(values)[:, choose] for arm, values in by_arm[cond].items()}
    pooled = "pooled_3main"
    reference[pooled] = np.concatenate([reference[c] for c in COHORTS[:3]])
    budget_by_cohort[pooled] = sum(budget_by_cohort[c] for c in COHORTS[:3])
    results = {}
    for cond in CONDITIONS:
        blocks[cond][pooled] = {arm: np.concatenate([blocks[cond][c][arm] for c in COHORTS[:3]], axis=1)
                                 for arm in ARMS}
        results[cond] = {}
        for cohort, idx in reference.items():
            groups = np.char.add(np.char.add(data["site"][idx].astype(str), "::"), data["groups"][idx].astype(str))
            clean = results["clean"][cohort] if cond != "clean" else None
            results[cond][cohort] = evaluate(data["y"][idx], data["rows"][idx], groups,
                                            blocks[cond][cohort], budget_by_cohort[cohort], clean)
    summary = {
        "arms": ARMS, "seeds": SEEDS, "bootstrap_draws": 10000,
        "perturbation_scope": "Fixed frozen waveform embeddings and beats; only geometry is perturbed.",
        "conditions": results, "audit": json.loads((out / "audit.json").read_text()),
    }
    write_json(out / "summary.json", summary)


def mathematical_smoke():
    rng = np.random.default_rng(20261124)
    windows = rng.normal(size=(12, 8, 51)) * rng.uniform(0.3, 2.0, size=(12, 8, 1))
    gain = sample_perturbations(1, "gain", 7)[0]
    affine = sample_perturbations(1, "affine", 9)[0]
    clean, d0, e0 = extract_geometry(windows)
    gained, d1, e1 = extract_geometry(gain @ windows)
    mixed, d2, e2 = extract_geometry(affine @ windows)
    checks = {
        "corr_gain": audit_drift(clean["corr"], gained["corr"]),
        "cov_affine": audit_drift(clean["cov"], mixed["cov"]),
        "euc_corr_affine": audit_drift(clean["euc"], mixed["euc"]),
        "min_spd_eigenvalue": min(e0, e1, e2),
        "nonfinite_count": int(sum((~np.isfinite(v)).sum()
                                   for group in (clean, gained, mixed)
                                   for branch in group.values() for v in branch)),
    }
    assert not (d0 or d1 or d2) and checks["min_spd_eigenvalue"] > 0 and checks["nonfinite_count"] == 0
    assert max(checks["corr_gain"].values()) < 1e-4
    assert max(checks["cov_affine"].values()) < 1e-4
    assert checks["euc_corr_affine"]["geo_beat"] > 1e-4
    shifts = make_deranged_beats(np.arange(12)[None], np.ones((1, 12), dtype=bool), 101)[0]
    assert np.all(shifts != np.arange(12)) and np.array_equal(np.sort(shifts), np.arange(12))
    return checks


def run_formal_smoke(data, corr40, out, device):
    # Each held-source fold uses actual positive and negative development records.
    selected = []
    for source in SOURCES:
        for role in ("T", "V"):
            for label in (0, 1):
                mask = (data["source"] == source) & (data["role"] == role) & (data["y"] == label)
                selected.extend(np.flatnonzero(mask)[:12])
    idx = np.sort(np.array(selected))
    sample = {key: array[idx] for key, array in data.items()}
    smoke_out = out / "smoke_inputs"
    smoke_out.mkdir(parents=True, exist_ok=True)
    precompute(sample, corr40[idx], smoke_out, 1)
    audit = json.loads((smoke_out / "audit.json").read_text())
    assert audit["min_spd_eigenvalue"] > 0
    assert audit["drift"]["gain"]["corr"]["n"] > 0 and audit["drift"]["affine"]["cov"]["n"] > 0
    assert max(audit["drift"]["gain"]["corr"]["max"].values()) < 1e-4
    assert max(audit["drift"]["affine"]["cov"]["max"].values()) < 1e-4
    assert audit["drift"]["affine"]["euc"]["max"]["geo_beat"] > 1e-4
    with np.load(smoke_out / "beat_gbwatt_cache.npz", allow_pickle=False) as contents:
        cache = {key: contents[key] for key in contents.files}
    cache["validation_idx"] = np.flatnonzero(sample["role"] == "V")
    a = train_fold(sample, cache, SOURCES[0], SEEDS[0], device, None, smoke=True)
    b = train_fold(sample, cache, SOURCES[0], SEEDS[0], device, None, smoke=True)
    checks = {"synthetic_geometry": mathematical_smoke(), "development_geometry": audit}
    checks["determinism_max_diff"] = max(
        float(np.max(np.abs(a[arm][key] - b[arm][key]))) for arm in ARMS
        for key in (*CONDITIONS, "val_probs_cal")
    )
    checks["initialization_max_diff"] = max(a[arm]["initialization_error"] for arm in ARMS)
    assert checks["determinism_max_diff"] == 0.0
    assert checks["initialization_max_diff"] < 1e-6
    write_json(out / "smoke.json", checks)
    print(json.dumps(checks), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("math_smoke", "smoke", "precompute", "train_gpu", "summarize"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feat-cache", type=Path)
    parser.add_argument("--reference-frozen", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "math_smoke":
        checks = mathematical_smoke()
        write_json(out / "math_smoke.json", checks)
        print(json.dumps(checks), flush=True)
        return
    data = load_dev(args.project_root)
    if args.mode == "summarize":
        summarize(data, out)
        return
    if args.mode in ("smoke", "precompute"):
        if args.feat_cache is None:
            parser.error("--feat-cache is required for smoke and precompute")
        with np.load(args.feat_cache, allow_pickle=False) as previous:
            corr40 = previous["riem_full40_s20"]
        if corr40.shape != (7112, 40) or not np.isfinite(corr40).all():
            raise ValueError("Invalid frozen corr40_le cache")
        if args.mode == "precompute":
            precompute(data, corr40, out, args.workers)
            return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Expose exactly one of the assigned GPUs before running CUDA smoke or training")
    device = torch.device("cuda")
    if args.mode == "smoke":
        run_formal_smoke(data, corr40, out, device)
        return
    with np.load(out / "beat_gbwatt_cache.npz", allow_pickle=False) as contents:
        cache = {key: contents[key] for key in contents.files}
    if not np.array_equal(cache["rows"], data["rows"]):
        raise ValueError("Beat cache and development row order differ")
    cache["validation_idx"] = np.flatnonzero(data["role"] == "V")
    if not (out / "smoke.json").is_file():
        parser.error("Successful CUDA smoke is required before formal training")
    for seed in args.seeds:
        output = out / f"seed{seed}"
        output.mkdir(exist_ok=True)
        for held in SOURCES:
            if args.resume and all((output / f"{held}__{arm}.npz").is_file() for arm in ARMS):
                print(f"SKIP_DONE seed={seed} held={held}", flush=True)
                continue
            train_fold(data, cache, held, seed, device, output)
            if args.reference_frozen is not None:
                with (np.load(output / f"{held}__stage1_base.npz", allow_pickle=False) as base,
                      np.load(args.reference_frozen / f"s1_seed{seed}_{held}.npz", allow_pickle=False) as ref):
                    val = base["val_idx"]
                    old_logits = ref["z_base_all"]
                    d_tgt = float(np.max(np.abs(base["tgt_logits_raw"] - old_logits[base["tgt_idx"]])))
                    d_val = float(np.max(np.abs(base["val_logits_raw"] - old_logits[val])))
                    print(f"STAGE1_REF_DIFF seed={seed} held={held} tgt={d_tgt:.3e} val={d_val:.3e}", flush=True)
                    if max(d_tgt, d_val) > 1e-4:
                        raise ValueError(f"Stage 1 reference differs for seed={seed}, held={held}: {d_tgt:.3e}/{d_val:.3e}")


if __name__ == "__main__":
    main()
