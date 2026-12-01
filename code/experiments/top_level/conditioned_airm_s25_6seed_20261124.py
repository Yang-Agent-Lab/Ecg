"""Track 2: Conditioned strong record-targeted shrinkage (alpha=0.25/0.35) + eigenvalue soft compression AIRM (6-seed Inception1D & 1D-ResNet)."""

import argparse
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

from beat_riemann_gated_dl_20261123 import MAX_BEATS, SELECT, load_tv_data
from features import detect_r, highpass
import airm_record_targeted_cov_6seed_20261124 as base_airm


QRS_ALPHA_S25 = 0.25
STT_ALPHA_S35 = 0.35
TAU_COMPRESS = 2.0

ARMS_S25 = (
    "stage1_base",
    "stage2_global_only",
    "corr40_le",
    "cov_euc_s25_trnorm",
    "cov_le_s25",
    "cov_airm_s25_raw",
    "cov_airm_s25_huber",
    "corr40_plus_airm_s25_huber",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def spectral_compressed_from_sym(S: np.ndarray, tau: float):
    """Apply smooth symmetric eigenvalue compression phi(l) = tau * tanh(l / tau). Strictly O(8)-invariant -> GL(8)-invariant on whitened S."""
    ev = np.linalg.eigvalsh(base_airm.sym(S))
    ev_c = tau * np.tanh(ev / tau)
    norm_f = np.sqrt(np.sum(ev_c ** 2, axis=1))
    vol = np.sum(ev_c, axis=1)
    ev_dev = ev_c - (vol[:, None] / 8.0)
    dev_f = np.sqrt(np.sum(ev_dev ** 2, axis=1))
    return norm_f, vol, dev_f, ev_c[:, -1], -ev_c[:, 0], ev_c[:, -1] - ev_c[:, 0]


def pairwise_airm_compressed_dist(C_hat: np.ndarray, tau: float) -> np.ndarray:
    m = len(C_hat)
    inv_s = base_airm.eigh_fn(C_hat, lambda w: 1.0 / np.sqrt(w))
    pdist = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        if i + 1 >= m:
            break
        W = base_airm.sym(inv_s[i] @ C_hat[i + 1:] @ inv_s[i])
        ev = np.maximum(np.linalg.eigvalsh(W), 1e-15)
        log_ev = tau * np.tanh(np.log(ev) / tau)
        d = np.sqrt(np.sum(log_ev ** 2, axis=-1))
        pdist[i, i + 1:] = d
        pdist[i + 1:, i] = d
    return pdist


def compress_sym_matrix(U: np.ndarray, tau: float) -> np.ndarray:
    """Apply phi(l) = tau * tanh(l / tau) to eigenvalues of symmetric matrices U while keeping eigenvectors (O(8)-equivariant)."""
    return base_airm.eigh_fn(U, lambda w: w) if False else _sym_fn(U, lambda l: tau * np.tanh(l / tau))


def _sym_fn(S: np.ndarray, fn) -> np.ndarray:
    w, V = np.linalg.eigh(base_airm.sym(S))
    return base_airm.sym((V * fn(w)[..., None, :]) @ np.swapaxes(V, -1, -2))


def compute_s25_blocks(C_hat: np.ndarray, is_stt: bool = False):
    m = len(C_hat)
    # 1. AIRM raw & compressed
    pdist_a = base_airm.pairwise_airm_dist(C_hat)
    pdist_ah = pairwise_airm_compressed_dist(C_hat, TAU_COMPRESS)
    M_rec = base_airm.karcher_mean_equiv(C_hat, maxiter=12, tol=1e-7)
    Mi_rec = base_airm.eigh_fn(M_rec, lambda w: 1.0 / np.sqrt(w))
    U_a = base_airm.eigh_fn(base_airm.sym(Mi_rec @ C_hat @ Mi_rec), np.log)
    U_ah = _sym_fn(U_a, lambda l: TAU_COMPRESS * np.tanh(l / TAU_COMPRESS))

    S_a = np.empty_like(C_hat)
    for k in range(m):
        Mk = base_airm.karcher_mean_equiv(np.delete(C_hat, k, axis=0), maxiter=12, tol=1e-7)
        Mik = base_airm.eigh_fn(Mk, lambda w: 1.0 / np.sqrt(w))
        S_a[k] = base_airm.eigh_fn(base_airm.sym(Mik @ C_hat[k] @ Mik), np.log)
    nf_a, vol_a, dev_a, lmax_a, lmin_a, lspan_a = base_airm.spectral_from_sym_mats(S_a)
    nf_ah, vol_ah, dev_ah, lmax_ah, lmin_ah, lspan_ah = spectral_compressed_from_sym(S_a, TAU_COMPRESS)

    # 2. Log-Euclidean on same C_hat
    L = base_airm.eigh_fn(C_hat, np.log)
    pdist_le = base_airm.pairwise_frob_dist(L)
    S_le = L - (L.sum(axis=0, keepdims=True) - L) / float(m - 1)
    U_le = L - L.mean(axis=0, keepdims=True)
    nf_le, vol_le, dev_le, lmax_le, lmin_le, lspan_le = base_airm.spectral_from_sym_mats(S_le)

    # 3. Euclidean-TrNorm on same C_hat
    scale = max(float(np.median(np.trace(C_hat, axis1=1, axis2=2))), 1e-12)
    C_tn = C_hat / scale
    pdist_et = base_airm.pairwise_frob_dist(C_tn)
    S_et = C_tn - (C_tn.sum(axis=0, keepdims=True) - C_tn) / float(m - 1)
    U_et = C_tn - C_tn.mean(axis=0, keepdims=True)
    nf_et, vol_et, dev_et, lmax_et, lmin_et, lspan_et = base_airm.spectral_from_sym_mats(S_et)

    out = {}
    for key, pdist, nf, vol, dev, lmax, lmin, lspan, U in (
        ("cov_airm_s25_raw", pdist_a, nf_a, vol_a, dev_a, lmax_a, lmin_a, lspan_a, U_a),
        ("cov_airm_s25_huber", pdist_ah, nf_ah, vol_ah, dev_ah, lmax_ah, lmin_ah, lspan_ah, U_ah),
        ("cov_le_s25", pdist_le, nf_le, vol_le, dev_le, lmax_le, lmin_le, lspan_le, U_le),
        ("cov_euc_s25_trnorm", pdist_et, nf_et, vol_et, dev_et, lmax_et, lmin_et, lspan_et, U_et),
    ):
        if not is_stt:
            d16, med_d = base_airm.summarize_dist_block(pdist, nf)
            dir4 = base_airm.dir_consistency_4d(U, med_d)
            s19 = base_airm.summarize_spec_block(vol, dev, lmax, lmin, lspan, dir4)
            out[key] = (d16, s19)
        else:
            mask = ~np.eye(m, dtype=bool)
            med_d = np.median(pdist[mask].reshape(m, m - 1), axis=1)
            f0 = np.log1p(np.maximum(med_d, 0.0))
            f2 = f0 - np.median(f0)
            q25, q90 = np.percentile(pdist[mask], [25, 90])
            d4 = np.asarray([float(f0.mean()), float(f0.max()), float(f2.max()), math.log1p(q90) - math.log1p(q25)], dtype=np.float64)
            dir4 = base_airm.dir_consistency_4d(U, med_d)
            s4 = np.asarray([float(np.max(np.abs(vol))), float(np.max(dev)), float(np.max(lspan)), float(dir4[0])], dtype=np.float64)
            out[key] = (d4, s4)
    return out


def _extract_one(args_tuple):
    i, wave, vlen, W = args_tuple
    vl = max(min(int(vlen), 1000), 30)
    xf = highpass(wave, vl)[SELECT]
    peaks = detect_r(xf, vl)
    peaks = peaks[(peaks >= 10) & (peaks <= vl - 15)]
    if W is not None:
        xf = W @ xf
    keys = ("cov_airm_s25_raw", "cov_airm_s25_huber", "cov_le_s25", "cov_euc_s25_trnorm")
    f43 = {k: np.zeros(43, dtype=np.float32) for k in keys}
    deg_q = deg_s = 0
    vp = vq = None
    if len(peaks) >= 3:
        sn = xf[:, peaks[:, None] + np.arange(-10, 15)].transpose(1, 0, 2)
        cc = sn - sn.mean(axis=2, keepdims=True)
        nm = np.linalg.norm(cc, axis=2, keepdims=True)
        good = (nm > 0).all(axis=(1, 2)) & np.isfinite(nm).all(axis=(1, 2))
        if good.sum() >= 3:
            vp, vq = peaks[good], cc[good]
    if vp is not None and len(vp) >= 3:
        if len(vp) > MAX_BEATS:
            take = np.linspace(0, len(vp) - 1, MAX_BEATS).round().astype(int)
            vp, vq = vp[take], vq[take]
        C_qrs, dq, _, _ = base_airm.build_record_targeted_covs(vq, QRS_ALPHA_S25)
        deg_q = int(dq)
        qrs_blk = compute_s25_blocks(C_qrs, is_stt=False)
        stt_blk = None
        sp = vp[vp <= vl - 45]
        if len(sp) >= 3:
            ssn = xf[:, sp[:, None] + np.arange(15, 45)].transpose(1, 0, 2)
            scc = ssn - ssn.mean(axis=2, keepdims=True)
            snm = np.linalg.norm(scc, axis=2, keepdims=True)
            sg = (snm > 0).all(axis=(1, 2)) & np.isfinite(snm).all(axis=(1, 2))
            if sg.sum() >= 3:
                C_stt, ds, _, _ = base_airm.build_record_targeted_covs(scc[sg], STT_ALPHA_S35)
                deg_s = int(ds)
                stt_blk = compute_s25_blocks(C_stt, is_stt=True)
        for k in keys:
            d16, s19 = qrs_blk[k]
            d4, s4 = stt_blk[k] if stt_blk is not None else (np.zeros(4), np.zeros(4))
            f43[k] = np.concatenate([d16, d4, s19, s4]).astype(np.float32)
    return i, f43, deg_q, deg_s


def extract_all(waves, valid_masks, W_list=None, workers=16):
    n = len(waves)
    vlens = valid_masks.sum(axis=1).astype(np.int32)
    tasks = [(i, waves[i], int(vlens[i]), None if W_list is None else W_list[i]) for i in range(n)]
    keys = ("cov_airm_s25_raw", "cov_airm_s25_huber", "cov_le_s25", "cov_euc_s25_trnorm")
    out = {k: np.zeros((n, 43), dtype=np.float32) for k in keys}
    dq = np.zeros(n, dtype=np.int32)
    ds = np.zeros(n, dtype=np.int32)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, f43, dqi, dsi in ex.map(_extract_one, tasks, chunksize=max(1, n // (workers * 4))):
            for k in keys:
                out[k][i] = f43[k]
            dq[i], ds[i] = dqi, dsi
    for k, v in out.items():
        assert np.isfinite(v).all(), f"Non-finite in {k}"
    return out, dq, ds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "formal"), required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_tv_data(args.project_root)
    if args.mode == "smoke":
        sub = np.arange(16)
        fc, dq, ds = extract_all(data["wave"][sub], data["valid_mask"][sub], None, workers=4)
        Ws = base_airm.sample_perturbations(16, "affine", seed=12345)
        fa, _, _ = extract_all(data["wave"][sub], data["valid_mask"][sub], Ws, workers=4)
        ok = (dq == 0) & (ds == 0)
        e_raw = float(np.max(np.abs(fc["cov_airm_s25_raw"][ok] - fa["cov_airm_s25_raw"][ok])))
        e_hub = float(np.max(np.abs(fc["cov_airm_s25_huber"][ok] - fa["cov_airm_s25_huber"][ok])))
        e_le = float(np.max(np.abs(fc["cov_le_s25"][ok] - fa["cov_le_s25"][ok])))
        e_et = float(np.max(np.abs(fc["cov_euc_s25_trnorm"][ok] - fa["cov_euc_s25_trnorm"][ok])))
        print(f"SMOKE_S25_GL8_ERR (non_deg={int(ok.sum())}/16): airm_raw={e_raw:.3e}, airm_huber={e_hub:.3e}, le={e_le:.3e}, euc={e_et:.3e}", flush=True)
        assert e_raw < 1e-4 and e_hub < 1e-4

        frozen_dir = args.project_root / ".scratch" / "20261123-riem-component-shrinkage-6seed" / "formal" / "frozen_s1"
        z1 = np.load(frozen_dir / "s1_seed101_PTB-XL.npz")
        zb, hg = torch.as_tensor(z1["z_base_all"], device=device), torch.as_tensor(z1["h_glob_all"], device=device)
        fit_idx = np.flatnonzero((data["source"] != "PTB-XL") & (data["role"] == "T"))[:128]
        val_idx = np.flatnonzero((data["source"] != "PTB-XL") & (data["role"] == "V"))[:64]
        tgt_idx = np.flatnonzero((data["source"] == "PTB-XL") & (data["role"] == "V"))[:64]
        df = np.zeros((len(data["y"]), 43), dtype=np.float32)
        df[sub] = fc["cov_airm_s25_huber"]
        r0 = base_airm.train_stage2_on_frozen(zb, hg, float(z1["best_s1_ap"]), df, fit_idx, val_idx, tgt_idx, data["y"], data["source"], 101, device, smoke=True)
        r1 = base_airm.train_stage2_on_frozen(zb, hg, float(z1["best_s1_ap"]), df, fit_idx, val_idx, tgt_idx, data["y"], data["source"], 101, device, smoke=True)
        det = float(np.max(np.abs(r0["tgt_probs"] - r1["tgt_probs"])))
        print(f"SMOKE_S25_GPU_DET={det:.3e}", flush=True)
        assert det == 0.0
        print("SMOKE_ALL_PASS", flush=True)
        return

    t0 = time.time()
    fc, dq, ds = extract_all(data["wave"], data["valid_mask"], None, workers=args.workers)
    Ws_aff = base_airm.sample_perturbations(len(data["y"]), "affine", seed=20261125)
    fa, _, _ = extract_all(data["wave"], data["valid_mask"], Ws_aff, workers=args.workers)
    corr40 = np.load(args.project_root / ".scratch" / "20261123-riem-component-shrinkage-6seed" / "feat_cache_shrinkage.npz")["riem_full40_s20"].astype(np.float32)
    corr40_aff = base_airm.compute_corr40_perturbed(data["wave"], data["valid_mask"], Ws_aff)

    v_ok = (data["role"] == "V") & (dq == 0) & (ds == 0)
    drift = {}
    for k in ("cov_airm_s25_raw", "cov_airm_s25_huber", "cov_le_s25", "cov_euc_s25_trnorm"):
        bc = fc[k][v_ok].astype(np.float64)
        drift[k] = dict(
            n_eval_non_deg=int(v_ok.sum()),
            affine_rel_l2=float(np.linalg.norm(fa[k][v_ok] - bc) / max(float(np.linalg.norm(bc)), 1e-12)),
            affine_max_abs=float(np.max(np.abs(fa[k][v_ok] - bc))),
        )
    print(f"DEGENERATE_COUNTS: qrs={int(dq.sum())}, stt={int(ds.sum())}", flush=True)
    print(f"S25_AFFINE_DRIFT: {json.dumps(drift, indent=2)}", flush=True)

    feats_clean = dict(corr40_le=corr40, **fc, corr40_plus_airm_s25_huber=np.concatenate([corr40, fc["cov_airm_s25_huber"]], axis=1))
    feats_aff = dict(corr40_le=corr40_aff, **fa, corr40_plus_airm_s25_huber=np.concatenate([corr40_aff, fa["cov_airm_s25_huber"]], axis=1))
    # Pass same dict for gain placeholder (not needed here, we focus on clean + affine)
    extra_pairs = [
        ("cov_airm_s25_huber", "stage1_base"),
        ("cov_airm_s25_huber", "stage2_global_only"),
        ("cov_airm_s25_huber", "corr40_le"),
        ("cov_airm_s25_huber", "cov_euc_s25_trnorm"),
        ("cov_airm_s25_huber", "cov_le_s25"),
        ("cov_airm_s25_huber", "cov_airm_s25_raw"),
        ("cov_airm_s25_raw", "corr40_le"),
        ("cov_airm_s25_raw", "cov_euc_s25_trnorm"),
        ("corr40_plus_airm_s25_huber", "corr40_le"),
        ("corr40_plus_airm_s25_huber", "stage2_global_only"),
        ("corr40_plus_airm_s25_huber", "stage1_base"),
    ]
    inc_frozen = args.project_root / ".scratch" / "20261123-riem-component-shrinkage-6seed" / "formal" / "frozen_s1"
    res_frozen = args.project_root / ".scratch" / "20261123-resnet1d-cross-backbone-6seed" / "formal" / "frozen_s1_resnet"

    inc_res = base_airm.eval_backbone_suite("inception1d_s25", inc_frozen, "s1", data, feats_clean, feats_aff, feats_aff, ARMS_S25, extra_pairs, device)
    res_res = base_airm.eval_backbone_suite("resnet1d_s25", res_frozen, "s1_resnet", data, feats_clean, feats_aff, feats_aff, ARMS_S25, extra_pairs, device)

    out = dict(
        batch_id="20261124-conditioned-airm-s25-6seed",
        script_sha256=sha256_file(Path(__file__).resolve()),
        degenerate_counts=dict(qrs=int(dq.sum()), stt=int(ds.sum())),
        affine_feature_drift=drift,
        inception1d=inc_res,
        resnet1d=res_res,
        elapsed_sec=round(time.time() - t0, 2),
    )
    (args.output_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"S25_FORMAL_DONE elapsed={out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
