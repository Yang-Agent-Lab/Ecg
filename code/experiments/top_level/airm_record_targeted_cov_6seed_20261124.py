"""Record-targeted congruence-equivariant true-covariance AIRM whitened tangent space + 6-seed ablation, INCART 5-fold, affine perturbation, and zero-training error diagnosis."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import riemann
from features import detect_r, highpass
from beat_riemann_gated_dl_20261123 import (
    MAX_BEATS,
    SELECT,
    load_tv_data,
    set_deterministic,
    threshold_at_sp95,
)
from dual_stream_beat_riemann_dl_20261123 import vectorized_ap_bootstrap
from two_stage_beat_riemann_dl_20261123 import fit_temperature, sigmoid_np
from riem_v2_dualpath_upgrade_20261123 import (
    delong_pvalue,
    paired_brier_group_p,
    paired_f1_group_p,
)
from riem_component_shrinkage_6seed_20261123 import SingleConcatHead


HELD_SOURCES = ("PTB-XL", "Chapman-Ningbo", "CPSC")
SEEDS = (101, 102, 103, 104, 105, 106)
QRS_ALPHA = 0.05
STT_ALPHA = 0.10

ARMS_COMMON = (
    "stage1_base",
    "stage2_global_only",
    "corr40_le",
    "corr40_euc",
    "cov_euc_raw",
    "cov_euc_trnorm",
    "cov_le",
    "cov_airm_dist",
    "cov_airm_full",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def eigh_fn(C: np.ndarray, fn) -> np.ndarray:
    w, V = np.linalg.eigh(sym(C))
    w = np.maximum(w, 1e-15)
    return sym((V * fn(w)[..., None, :]) @ np.swapaxes(V, -1, -2))


def karcher_mean_equiv(Cs: np.ndarray, maxiter: int = 12, tol: float = 1e-7) -> np.ndarray:
    """Strictly GL(d) congruence-equivariant AIRM Karcher mean initialized at arithmetic mean."""
    M = sym(np.mean(Cs, axis=0))
    for _ in range(maxiter):
        w, V = np.linalg.eigh(M)
        w = np.maximum(w, 1e-15)
        Ms = (V * np.sqrt(w)[None, :]) @ V.T
        Mi = (V * (1.0 / np.sqrt(w))[None, :]) @ V.T
        W = sym(Mi @ Cs @ Mi)
        Tm = sym(eigh_fn(W, np.log).mean(axis=0))
        M = sym(Ms @ eigh_fn(Tm, np.exp) @ Ms)
        if np.linalg.norm(Tm, "fro") < tol:
            break
    return M


def build_record_targeted_covs(centered: np.ndarray, alpha: float):
    """Build strictly GL(8) congruence-equivariant record-targeted covariances C_hat_k = (1-a)C_k + a C_rec."""
    # centered: (M, 8, T)
    T = centered.shape[2]
    Cs = sym((centered @ np.swapaxes(centered, 1, 2)) / float(T)).astype(np.float64)
    C_rec = sym(Cs.mean(axis=0))
    evals_rec = np.linalg.eigvalsh(C_rec)
    tr_rec = float(np.trace(C_rec))
    cond_rec = float(evals_rec[-1] / max(evals_rec[0], 1e-30)) if evals_rec[0] > 0 else float("inf")
    degenerate = False
    if (not np.isfinite(tr_rec)) or tr_rec <= 0.0:
        C_rec = np.eye(8, dtype=np.float64)
        Cs = np.broadcast_to(C_rec, Cs.shape).copy()
        degenerate = True
    elif evals_rec[0] <= 1e-10 * (tr_rec / 8.0):
        C_rec = sym(C_rec + (1e-8 * (tr_rec / 8.0)) * np.eye(8, dtype=np.float64))
        degenerate = True
    C_hat = sym((1.0 - alpha) * Cs + alpha * C_rec[None, :, :])
    # Also compute median beat condition number of C_hat
    ev_beats = np.linalg.eigvalsh(C_hat)
    med_cond = float(np.median(ev_beats[:, -1] / np.maximum(ev_beats[:, 0], 1e-30)))
    return C_hat, degenerate, cond_rec, med_cond


def pairwise_airm_dist(C_hat: np.ndarray) -> np.ndarray:
    m = len(C_hat)
    inv_s = eigh_fn(C_hat, lambda w: 1.0 / np.sqrt(w))
    pdist = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        if i + 1 >= m:
            break
        W = sym(inv_s[i] @ C_hat[i + 1:] @ inv_s[i])
        ev = np.maximum(np.linalg.eigvalsh(W), 1e-15)
        d = np.sqrt(np.sum(np.log(ev) ** 2, axis=-1))
        pdist[i, i + 1:] = d
        pdist[i + 1:, i] = d
    return pdist


def pairwise_frob_dist(mats: np.ndarray) -> np.ndarray:
    m = len(mats)
    flat = mats.reshape(m, -1)
    diff = flat[:, None, :] - flat[None, :, :]
    return np.linalg.norm(diff, axis=2)


def spectral_from_sym_mats(S: np.ndarray):
    """Extract orthogonal-invariant spectral quantities from (M, 8, 8) symmetric matrices."""
    ev = np.linalg.eigvalsh(sym(S))  # ascending (M, 8)
    norm_f = np.sqrt(np.sum(ev ** 2, axis=1))
    vol = np.sum(ev, axis=1)  # trace
    ev_dev = ev - (vol[:, None] / 8.0)
    dev_f = np.sqrt(np.sum(ev_dev ** 2, axis=1))
    lmax = ev[:, -1]
    lmin_neg = -ev[:, 0]
    lspan = ev[:, -1] - ev[:, 0]
    return norm_f, vol, dev_f, lmax, lmin_neg, lspan


def dir_consistency_4d(U: np.ndarray, rank_score: np.ndarray) -> np.ndarray:
    """Strictly orthogonal-invariant multi-beat tangent cosine similarities in shared reference frame."""
    m = len(U)
    flat = U.reshape(m, -1)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    unit = flat / np.maximum(norms, 1e-12)
    order = np.argsort(-rank_score, kind="stable")
    o0, o1 = order[0], order[1]
    c01 = float(np.dot(unit[o0], unit[o1]))
    if m >= 3:
        o2 = order[2]
        c02 = float(np.dot(unit[o0], unit[o2]))
        c12 = float(np.dot(unit[o1], unit[o2]))
        c3_mean = (c01 + c02 + c12) / 3.0
        c3_abs = (abs(c01) + abs(c02) + abs(c12)) / 3.0
    else:
        c3_mean = c01
        c3_abs = abs(c01)
    rest_mask = np.ones(m, dtype=bool)
    rest_mask[o0] = False
    c_rest = float(np.mean(unit[rest_mask] @ unit[o0]))
    return np.asarray([c01, c3_mean, c3_abs, c_rest], dtype=np.float64)


def summarize_dist_block(pdist: np.ndarray, ref_dist: np.ndarray) -> np.ndarray:
    """16-dim distance + cluster SNR summary matching 40-dim template."""
    m = len(pdist)
    mask = ~np.eye(m, dtype=bool)
    off_mat = pdist[mask].reshape(m, m - 1)
    med_d = np.median(off_mat, axis=1)
    f0 = np.log1p(np.maximum(med_d, 0.0))
    f1 = np.log1p(np.maximum(ref_dist, 0.0))
    f2 = f0 - np.median(f0)

    off = pdist[mask]
    q25, q50, q75, q90 = np.percentile(off, [25, 50, 75, 90])
    mx = float(off.max())
    bimodal_gap = math.log1p(q90) - math.log1p(q25)
    bimodal_ratio = float(q90 / (q25 + 0.1))
    med_f0 = float(np.median(f0))
    peak_snr = float(f0.max() / (med_f0 + 0.1))
    frac_out = float(np.mean(f2 > 0.35))
    iqr_f0 = float(np.percentile(f0, 75) - np.percentile(f0, 25))
    return np.asarray([
        float(f0.mean()), float(f0.max()), float(f1.mean()), float(f1.max()), float(f2.max()), float(f0.std()),
        math.log1p(q25), math.log1p(q50), math.log1p(q75), math.log1p(q90), math.log1p(mx),
        bimodal_gap, math.log1p(bimodal_ratio), math.log1p(peak_snr), frac_out, iqr_f0,
    ], dtype=np.float64), med_d


def summarize_spec_block(vol, dev, lmax, lmin_neg, lspan, dir4) -> np.ndarray:
    """19-dim spectral + directional consistency block for QRS."""
    abs_v = np.abs(vol)
    med_av = float(np.median(abs_v))
    med_dev = float(np.median(dev))
    return np.asarray([
        float(np.max(vol)), float(np.min(vol)), float(np.max(abs_v)), float(np.std(vol)),
        math.log1p(float(np.max(abs_v) / (med_av + 0.1))),
        float(np.mean(dev)), float(np.max(dev)), float(np.max(dev - med_dev)),
        math.log1p(float(np.max(dev) / (med_dev + 0.1))),
        float(np.mean(lmax)), float(np.max(lmax)),
        float(np.mean(lmin_neg)), float(np.max(lmin_neg)),
        float(np.mean(lspan)), float(np.max(lspan)),
        float(dir4[0]), float(dir4[1]), float(dir4[2]), float(dir4[3]),
    ], dtype=np.float64)


def compute_geometry_blocks_for_beats(C_hat: np.ndarray, is_stt: bool = False):
    """Compute strictly isomorphic AIRM, Log-Euclidean, Euclidean-TrNorm, and Euclidean-Raw blocks from C_hat."""
    m = len(C_hat)
    # 1. AIRM
    pdist_airm = pairwise_airm_dist(C_hat)
    M_rec = karcher_mean_equiv(C_hat, maxiter=12, tol=1e-7)
    Mi_rec = eigh_fn(M_rec, lambda w: 1.0 / np.sqrt(w))
    U_airm = eigh_fn(sym(Mi_rec @ C_hat @ Mi_rec), np.log)

    S_airm = np.empty_like(C_hat)
    for k in range(m):
        others = np.delete(C_hat, k, axis=0)
        Mk = karcher_mean_equiv(others, maxiter=12, tol=1e-7)
        Mik = eigh_fn(Mk, lambda w: 1.0 / np.sqrt(w))
        S_airm[k] = eigh_fn(sym(Mik @ C_hat[k] @ Mik), np.log)
    nf_a, vol_a, dev_a, lmax_a, lmin_a, lspan_a = spectral_from_sym_mats(S_airm)

    # 2. Log-Euclidean on same C_hat
    L = eigh_fn(C_hat, np.log)
    pdist_le = pairwise_frob_dist(L)
    L_sum = L.sum(axis=0, keepdims=True)
    S_le = L - (L_sum - L) / float(m - 1)
    U_le = L - L.mean(axis=0, keepdims=True)
    nf_le, vol_le, dev_le, lmax_le, lmin_le, lspan_le = spectral_from_sym_mats(S_le)

    # 3. Euclidean-Raw on same C_hat
    pdist_er = pairwise_frob_dist(C_hat)
    C_sum = C_hat.sum(axis=0, keepdims=True)
    S_er = C_hat - (C_sum - C_hat) / float(m - 1)
    U_er = C_hat - C_hat.mean(axis=0, keepdims=True)
    nf_er, vol_er, dev_er, lmax_er, lmin_er, lspan_er = spectral_from_sym_mats(S_er)

    # 4. Euclidean-TrNorm (divide by median beat trace of this record)
    med_tr = float(np.median(np.trace(C_hat, axis1=1, axis2=2)))
    scale = max(med_tr, 1e-12)
    C_tn = C_hat / scale
    pdist_et = pdist_er / scale
    S_et = S_er / scale
    U_et = U_er / scale
    nf_et, vol_et, dev_et, lmax_et, lmin_et, lspan_et = (
        nf_er / scale, vol_er / scale, dev_er / scale, lmax_er / scale, lmin_er / scale, lspan_er / scale
    )

    out = {}
    for key, pdist, nf, vol, dev, lmax, lmin, lspan, U in (
        ("airm", pdist_airm, nf_a, vol_a, dev_a, lmax_a, lmin_a, lspan_a, U_airm),
        ("le", pdist_le, nf_le, vol_le, dev_le, lmax_le, lmin_le, lspan_le, U_le),
        ("euc_trnorm", pdist_et, nf_et, vol_et, dev_et, lmax_et, lmin_et, lspan_et, U_et),
        ("euc_raw", pdist_er, nf_er, vol_er, dev_er, lmax_er, lmin_er, lspan_er, U_er),
    ):
        if not is_stt:
            d16, med_d = summarize_dist_block(pdist, nf)
            dir4 = dir_consistency_4d(U, med_d)
            s19 = summarize_spec_block(vol, dev, lmax, lmin, lspan, dir4)
            out[key] = (d16, s19)
        else:
            mask = ~np.eye(m, dtype=bool)
            off_mat = pdist[mask].reshape(m, m - 1)
            med_d = np.median(off_mat, axis=1)
            f0 = np.log1p(np.maximum(med_d, 0.0))
            f2 = f0 - np.median(f0)
            q25, q90 = np.percentile(pdist[mask], [25, 90])
            d4 = np.asarray([float(f0.mean()), float(f0.max()), float(f2.max()), math.log1p(q90) - math.log1p(q25)], dtype=np.float64)
            dir4 = dir_consistency_4d(U, med_d)
            s4 = np.asarray([float(np.max(np.abs(vol))), float(np.max(dev)), float(np.max(lspan)), float(dir4[0])], dtype=np.float64)
            out[key] = (d4, s4)
    return out


def extract_single_short_record(args_tuple):
    i, wave, vlen, transform_W = args_tuple
    vl = max(min(int(vlen), 1000), 30)
    xf = highpass(wave, vl)[SELECT]
    peaks = detect_r(xf, vl)
    peaks = peaks[(peaks >= 10) & (peaks <= vl - 15)]
    if transform_W is not None:
        # Apply linear mixing / per-lead gain W on 8 independent leads AFTER peak detection for exact lead-space perturbation test
        xf = transform_W @ xf

    d20 = {k: np.zeros(20, dtype=np.float32) for k in ("airm", "le", "euc_trnorm", "euc_raw")}
    f43 = {k: np.zeros(43, dtype=np.float32) for k in ("airm", "le", "euc_trnorm", "euc_raw")}
    deg_qrs = deg_stt = False
    cond_rec_qrs = med_cond_qrs = np.nan
    fb_qrs = fb_stt = 0

    vp = vq = None
    if len(peaks) >= 3:
        sn = xf[:, peaks[:, None] + np.arange(-10, 15)].transpose(1, 0, 2)
        cc = sn - sn.mean(axis=2, keepdims=True)
        nm = np.linalg.norm(cc, axis=2, keepdims=True)
        good = (nm > 0).all(axis=(1, 2)) & np.isfinite(nm).all(axis=(1, 2))
        if good.sum() >= 3:
            vp = peaks[good]
            vq = cc[good]

    if vp is not None and len(vp) >= 3:
        if len(vp) > MAX_BEATS:
            take = np.linspace(0, len(vp) - 1, MAX_BEATS).round().astype(int)
            vp, vq = vp[take], vq[take]
        C_qrs, deg_qrs, cond_rec_qrs, med_cond_qrs = build_record_targeted_covs(vq, QRS_ALPHA)
        qrs_blk = compute_geometry_blocks_for_beats(C_qrs, is_stt=False)

        stt_blk = None
        sp = vp[vp <= vl - 45]
        if len(sp) >= 3:
            ssn = xf[:, sp[:, None] + np.arange(15, 45)].transpose(1, 0, 2)
            scc = ssn - ssn.mean(axis=2, keepdims=True)
            snm = np.linalg.norm(scc, axis=2, keepdims=True)
            sg = (snm > 0).all(axis=(1, 2)) & np.isfinite(snm).all(axis=(1, 2))
            if sg.sum() >= 3:
                C_stt, deg_stt, _, _ = build_record_targeted_covs(scc[sg], STT_ALPHA)
                stt_blk = compute_geometry_blocks_for_beats(C_stt, is_stt=True)
            else:
                fb_stt = 1
        else:
            fb_stt = 1

        for k in ("airm", "le", "euc_trnorm", "euc_raw"):
            d16, s19 = qrs_blk[k]
            if stt_blk is not None:
                d4, s4 = stt_blk[k]
            else:
                d4, s4 = np.zeros(4, dtype=np.float64), np.zeros(4, dtype=np.float64)
            d20[k] = np.concatenate([d16, d4]).astype(np.float32)
            f43[k] = np.concatenate([d16, d4, s19, s4]).astype(np.float32)
    else:
        fb_qrs = fb_stt = 1

    return i, d20, f43, int(deg_qrs), int(deg_stt), fb_qrs, fb_stt, cond_rec_qrs, med_cond_qrs


def extract_short_cov_features(waves, valid_masks, transform_list=None, n_workers=16):
    n = len(waves)
    vlens = valid_masks.sum(axis=1).astype(np.int32)
    tasks = [(i, waves[i], int(vlens[i]), None if transform_list is None else transform_list[i]) for i in range(n)]
    out = {
        "cov_airm_dist": np.zeros((n, 20), dtype=np.float32),
        "cov_airm_full": np.zeros((n, 43), dtype=np.float32),
        "cov_le": np.zeros((n, 43), dtype=np.float32),
        "cov_euc_trnorm": np.zeros((n, 43), dtype=np.float32),
        "cov_euc_raw": np.zeros((n, 43), dtype=np.float32),
    }
    deg_qrs_arr = np.zeros(n, dtype=np.int32)
    deg_stt_arr = np.zeros(n, dtype=np.int32)
    fb_qrs_tot = fb_stt_tot = 0
    cond_recs, med_conds = [], []

    if n_workers <= 1:
        results = map(extract_single_short_record, tasks)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(extract_single_short_record, tasks, chunksize=max(1, n // (n_workers * 4))))

    for i, d20, f43, dq, ds, fq, fs, cr, mc in results:
        out["cov_airm_dist"][i] = d20["airm"]
        out["cov_airm_full"][i] = f43["airm"]
        out["cov_le"][i] = f43["le"]
        out["cov_euc_trnorm"][i] = f43["euc_trnorm"]
        out["cov_euc_raw"][i] = f43["euc_raw"]
        deg_qrs_arr[i], deg_stt_arr[i] = dq, ds
        fb_qrs_tot += fq
        fb_stt_tot += fs
        if np.isfinite(cr):
            cond_recs.append(cr)
            med_conds.append(mc)

    for k, v in out.items():
        assert np.isfinite(v).all(), f"Non-finite in {k}"
    stats = dict(
        n_records=n,
        degenerate_qrs_count=int(deg_qrs_arr.sum()),
        degenerate_stt_count=int(deg_stt_arr.sum()),
        fallback_qrs_count=int(fb_qrs_tot),
        fallback_stt_count=int(fb_stt_tot),
        cond_rec_qrs_quantiles={q: float(np.percentile(cond_recs, p)) for q, p in (("p50", 50), ("p90", 90), ("p99", 99), ("max", 100))} if cond_recs else {},
        med_beat_cond_qrs_quantiles={q: float(np.percentile(med_conds, p)) for q, p in (("p50", 50), ("p90", 90), ("p99", 99), ("max", 100))} if med_conds else {},
    )
    return out, deg_qrs_arr, deg_stt_arr, stats


def sample_perturbations(n: int, mode: str, seed: int):
    rng = np.random.default_rng(seed)
    Ws = []
    for _ in range(n):
        d = np.exp(rng.uniform(-math.log(2.0), math.log(2.0), size=8))
        D = np.diag(d)
        if mode == "gain":
            W = D
        elif mode == "affine":
            while True:
                A = rng.normal(0.0, 1.0, size=(8, 8))
                np.fill_diagonal(A, 0.0)
                W = D @ (np.eye(8) + 0.15 * A)
                if abs(np.linalg.det(W)) > 1e-2 and np.linalg.cond(W) < 20.0:
                    break
        else:
            raise ValueError(mode)
        Ws.append(W.astype(np.float64))
    return Ws


def compute_corr40_perturbed(waves, valid_masks, transform_list):
    """Recompute corr40_le on transformed 8-lead waves (exact same peak positions, transformed xf)."""
    from beat_riemann_gated_dl_20261123 import within_record_11d_features
    from riem_v2_dualpath_upgrade_20261123 import cluster_snr_10d, energy_summary_4d, stt_summary_4d
    n = len(waves)
    out = np.zeros((n, 40), dtype=np.float32)
    eye8 = np.eye(8)
    for i in range(n):
        vl = max(min(int(valid_masks[i].sum()), 1000), 30)
        xf = highpass(waves[i], vl)[SELECT]
        peaks = detect_r(xf, vl)
        peaks = peaks[(peaks >= 10) & (peaks <= vl - 15)]
        if transform_list is not None:
            xf = transform_list[i] @ xf
        vp = vq = vraw_corr = None
        if len(peaks) >= 3:
            sn = xf[:, peaks[:, None] + np.arange(-10, 15)].transpose(1, 0, 2)
            cc = sn - sn.mean(axis=2, keepdims=True)
            nm = np.linalg.norm(cc, axis=2, keepdims=True)
            good = (nm > 0).all(axis=(1, 2)) & np.isfinite(nm).all(axis=(1, 2))
            if good.sum() >= 3:
                vp, vq = peaks[good], cc[good]
                un = vq / nm[good]
                vraw_corr = un @ un.transpose(0, 2, 1)
        if vp is not None and len(vp) >= 3:
            if len(vp) > MAX_BEATS:
                take = np.linspace(0, len(vp) - 1, MAX_BEATS).round().astype(int)
                vp, vq, vraw_corr = vp[take], vq[take], vraw_corr[take]
            c15 = 0.85 * vraw_corr + 0.15 * eye8
            l15 = riemann.logm(c15)
            fr15 = within_record_11d_features(l15)
            qrs22 = np.concatenate([fr15.mean(axis=0), fr15.max(axis=0)])
            c10 = cluster_snr_10d(l15, fr15)
            stt4 = np.zeros(4, dtype=np.float32)
            sp = vp[vp <= vl - 45]
            if len(sp) >= 3:
                ssn = xf[:, sp[:, None] + np.arange(15, 45)].transpose(1, 0, 2)
                scc = ssn - ssn.mean(axis=2, keepdims=True)
                snm = np.linalg.norm(scc, axis=2, keepdims=True)
                sg = (snm > 0).all(axis=(1, 2)) & np.isfinite(snm).all(axis=(1, 2))
                if sg.sum() >= 3:
                    sun = scc[sg] / snm[sg]
                    sc25 = 0.75 * (sun @ sun.transpose(0, 2, 1)) + 0.25 * eye8
                    stt4 = stt_summary_4d(riemann.logm(sc25))
            e4 = energy_summary_4d(vq)
            out[i] = np.concatenate([qrs22, c10, stt4, e4]).astype(np.float32)
    return out


# ---------------- INCART Part B & C ----------------
def _extract_incart_record_worker(args_tuple):
    record, raw_dir, patient_id, flip_labels, perturb_mode, perturb_seed = args_tuple
    import wfdb
    from scipy.signal import resample_poly
    from dprobe_mechanism import align_annotations
    from incart_within_window_riemann_20261123 import LEADS, within_window_deviation_features

    leads = [name.upper() for name in LEADS]
    name = str(raw_dir / record)
    path = wfdb.rdrecord(name)
    ann = wfdb.rdann(name, "atr")
    positions = [list(map(str.upper, path.sig_name)).index(lead) for lead in leads]
    rng = np.random.default_rng(perturb_seed)

    rows = []
    deg_count = 0
    for win_idx, start in enumerate(range(0, path.sig_len - 2569, 2570)):
        block = resample_poly(path.p_signal[start:start + 2570, positions].T, 100, 257, axis=1)
        selected = (ann.sample >= start) & (ann.sample < start + 2570)
        centers = np.rint((ann.sample[selected] - start) * 100 / 257).astype(int)
        raw_symbols = np.asarray(ann.symbol)[selected]
        if flip_labels:
            raw_symbols = np.where(raw_symbols == "N", "V", np.where(raw_symbols == "V", "N", raw_symbols))
        peaks, labels = align_annotations(block, centers, raw_symbols, refine=True)
        in_bounds = np.flatnonzero((peaks >= 10) & (peaks <= block.shape[1] - 15))
        if len(in_bounds) < 3:
            continue
        wave = highpass(block, block.shape[1])[SELECT]
        if perturb_mode is not None:
            d = np.exp(rng.uniform(-math.log(2.0), math.log(2.0), size=8))
            D = np.diag(d)
            if perturb_mode == "gain":
                W = D
            else:
                while True:
                    A = rng.normal(0.0, 1.0, size=(8, 8))
                    np.fill_diagonal(A, 0.0)
                    W = D @ (np.eye(8) + 0.15 * A)
                    if abs(np.linalg.det(W)) > 1e-2 and np.linalg.cond(W) < 20.0:
                        break
            wave = W @ wave

        snippets = wave[:, peaks[in_bounds, None] + np.arange(-10, 15)].transpose(1, 0, 2)
        centered = snippets - snippets.mean(axis=2, keepdims=True)
        norm = np.linalg.norm(centered, axis=2, keepdims=True)
        good_mask = (norm > 0).all(axis=(1, 2)) & np.isfinite(norm).all(axis=(1, 2))
        good_peak_idx = in_bounds[good_mask]
        if len(good_peak_idx) < 3:
            continue

        all_rr = np.diff(peaks) / 100.0
        med_rr_win = float(np.median(all_rr)) if len(all_rr) > 0 else np.nan
        if not np.isfinite(med_rr_win) or med_rr_win <= 0:
            continue
        eval_local = np.flatnonzero(np.isin(labels[good_peak_idx], ("N", "V")) & (good_peak_idx > 0) & (good_peak_idx < len(peaks) - 1))
        if not len(eval_local):
            continue

        # Corr features (3d)
        un = centered[good_mask] / norm[good_mask]
        corrs = 0.95 * (un @ un.transpose(0, 2, 1)) + 0.05 * np.eye(8)
        win_corr_euc = within_window_deviation_features(corrs)
        win_corr_le = within_window_deviation_features(riemann.logm(corrs))

        # Record-targeted true covariance (7d per beat for airm/le/euc_trnorm)
        C_hat, deg, _, _ = build_record_targeted_covs(centered[good_mask], QRS_ALPHA)
        if deg:
            deg_count += 1
        m = len(C_hat)
        mask = ~np.eye(m, dtype=bool)

        # AIRM beat-level
        pd_a = pairwise_airm_dist(C_hat)
        S_a = np.empty_like(C_hat)
        for k in range(m):
            Mk = karcher_mean_equiv(np.delete(C_hat, k, axis=0), maxiter=12, tol=1e-7)
            Mik = eigh_fn(Mk, lambda w: 1.0 / np.sqrt(w))
            S_a[k] = eigh_fn(sym(Mik @ C_hat[k] @ Mik), np.log)
        nf_a, vol_a, dev_a, lmax_a, lmin_a, _ = spectral_from_sym_mats(S_a)
        f0_a = np.log1p(np.median(pd_a[mask].reshape(m, m - 1), axis=1))
        win_cov_airm_dist = np.column_stack((f0_a, np.log1p(nf_a), f0_a - np.median(f0_a)))
        win_cov_airm_full = np.column_stack((win_cov_airm_dist, vol_a, np.log1p(dev_a), lmax_a, lmin_a))

        # LE beat-level
        L = eigh_fn(C_hat, np.log)
        pd_le = pairwise_frob_dist(L)
        S_le = L - (L.sum(axis=0, keepdims=True) - L) / float(m - 1)
        nf_le, vol_le, dev_le, lmax_le, lmin_le, _ = spectral_from_sym_mats(S_le)
        f0_le = np.log1p(np.median(pd_le[mask].reshape(m, m - 1), axis=1))
        win_cov_le = np.column_stack((f0_le, np.log1p(nf_le), f0_le - np.median(f0_le), vol_le, np.log1p(dev_le), lmax_le, lmin_le))

        # Euc TrNorm beat-level
        med_tr = max(float(np.median(np.trace(C_hat, axis1=1, axis2=2))), 1e-12)
        C_tn = C_hat / med_tr
        pd_et = pairwise_frob_dist(C_tn)
        S_et = C_tn - (C_tn.sum(axis=0, keepdims=True) - C_tn) / float(m - 1)
        nf_et, vol_et, dev_et, lmax_et, lmin_et, _ = spectral_from_sym_mats(S_et)
        f0_et = np.log1p(np.median(pd_et[mask].reshape(m, m - 1), axis=1))
        win_cov_et = np.column_stack((f0_et, np.log1p(nf_et), f0_et - np.median(f0_et), vol_et, np.log1p(dev_et), lmax_et, lmin_et))

        idx = good_peak_idx[eval_local]
        prev_rr = (peaks[idx] - peaks[idx - 1]) / 100.0
        next_rr = (peaks[idx + 1] - peaks[idx]) / 100.0
        rr = np.column_stack((prev_rr, next_rr))
        rr_rel = np.column_stack((prev_rr, next_rr, prev_rr / med_rr_win, next_rr / med_rr_win, prev_rr / np.maximum(next_rr, 1e-3)))
        y = (labels[idx] == "V").astype(int)
        rows.append((
            rr.astype(np.float32), rr_rel.astype(np.float32),
            win_corr_euc[eval_local].astype(np.float32), win_corr_le[eval_local].astype(np.float32),
            win_cov_et[eval_local].astype(np.float32), win_cov_le[eval_local].astype(np.float32),
            win_cov_airm_dist[eval_local].astype(np.float32), win_cov_airm_full[eval_local].astype(np.float32),
            y.astype(np.int32), np.repeat(patient_id, len(y)),
        ))
    if not rows:
        return None, deg_count
    return tuple(np.concatenate(c) for c in zip(*rows)), deg_count


def run_incart_suite(project_root: Path, smoke: bool = False, n_workers: int = 16):
    from dprobe_incart import official_mapping
    from incart_within_window_riemann_20261123 import ap_bootstrap

    incart_root = project_root / "execution" / "d-mechanism-20261106-v1" / "incart-raw-20261106-v1"
    if not (incart_root / "raw" / "I02.hea").exists():
        for cand in (
            project_root / "execution" / "d-mechanism-20261106-v1" / "DATA_incart_probe_20261106_v1",
            project_root / "data" / "incart",
            project_root / "data" / "raw" / "incart",
        ):
            if (cand / "raw" / "I02.hea").exists():
                incart_root = cand
                break
    raw_dir = incart_root / "raw"
    mapping = official_mapping(raw_dir / "files-patients-diagnoses.txt")
    records = sorted(mapping)[:2] if smoke else sorted(mapping)

    def extract_all(flip=False, pmode=None):
        tasks = [(rec, raw_dir, mapping[rec], flip, pmode, 9000 + idx) for idx, rec in enumerate(records)]
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
            res = list(ex.map(_extract_incart_record_worker, tasks))
        parts = [r[0] for r in res if r[0] is not None]
        deg = sum(r[1] for r in res)
        return tuple(np.concatenate(c) for c in zip(*parts)), deg

    clean_data, deg_clean = extract_all(flip=False, pmode=None)
    if smoke:
        flip_data, _ = extract_all(flip=True, pmode=None)
        for col in range(2, 8):
            diff = float(np.max(np.abs(clean_data[col] - flip_data[col])))
            assert diff == 0.0, f"INCART label leak col {col}: {diff}"
        return {"incart_smoke_label_flip_max_diff": 0.0, "incart_smoke_deg_windows": deg_clean}

    gain_data, _ = extract_all(flip=False, pmode="gain")
    aff_data, _ = extract_all(flip=False, pmode="affine")

    rr, rr_rel, w_ce, w_cl, w_et, w_le, w_ad, w_af, y, groups = clean_data
    feat_drift = {}
    for name, col_idx in (("corr_euc", 2), ("corr_le", 3), ("cov_euc_trnorm", 4), ("cov_le", 5), ("cov_airm_dist", 6), ("cov_airm_full", 7)):
        base = clean_data[col_idx].astype(np.float64)
        denom = max(float(np.linalg.norm(base)), 1e-12)
        feat_drift[name] = dict(
            gain_rel_l2=float(np.linalg.norm(gain_data[col_idx] - base) / denom),
            gain_max_abs=float(np.max(np.abs(gain_data[col_idx] - base))),
            affine_rel_l2=float(np.linalg.norm(aff_data[col_idx] - base) / denom),
            affine_max_abs=float(np.max(np.abs(aff_data[col_idx] - base))),
        )

    arm_specs = [
        ("RR", lambda d: d[0]),
        ("RR_rel", lambda d: d[1]),
        ("RR_plus_corr_euc", lambda d: np.c_[d[0], d[2]]),
        ("RR_plus_corr_le", lambda d: np.c_[d[0], d[3]]),
        ("RR_plus_cov_euc_trnorm", lambda d: np.c_[d[0], d[4]]),
        ("RR_plus_cov_le", lambda d: np.c_[d[0], d[5]]),
        ("RR_plus_cov_airm_dist", lambda d: np.c_[d[0], d[6]]),
        ("RR_plus_cov_airm_full", lambda d: np.c_[d[0], d[7]]),
        ("RR_rel_plus_corr_euc", lambda d: np.c_[d[1], d[2]]),
        ("RR_rel_plus_corr_le", lambda d: np.c_[d[1], d[3]]),
        ("RR_rel_plus_cov_euc_trnorm", lambda d: np.c_[d[1], d[4]]),
        ("RR_rel_plus_cov_le", lambda d: np.c_[d[1], d[5]]),
        ("RR_rel_plus_cov_airm_dist", lambda d: np.c_[d[1], d[6]]),
        ("RR_rel_plus_cov_airm_full", lambda d: np.c_[d[1], d[7]]),
        ("cov_airm_full_only", lambda d: d[7]),
        ("cov_le_only", lambda d: d[5]),
        ("cov_euc_trnorm_only", lambda d: d[4]),
    ]
    arm_names = [a[0] for a in arm_specs]
    pr_clean = np.full((len(y), len(arm_names)), np.nan)
    pr_gain = np.full((len(y), len(arm_names)), np.nan)
    pr_aff = np.full((len(y), len(arm_names)), np.nan)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (fit, test) in enumerate(split.split(rr, y, groups)):
        _, pidx, cnt = np.unique(groups[fit], return_inverse=True, return_counts=True)
        w = 1.0 / cnt[pidx]
        w /= w.mean()
        for ai, (_, fn) in enumerate(arm_specs):
            xc = fn(clean_data)
            xg = fn(gain_data)
            xa = fn(aff_data)
            sc = StandardScaler().fit(xc[fit], sample_weight=w)
            clf = LogisticRegression(C=1.0, max_iter=1500).fit(sc.transform(xc[fit]), y[fit], sample_weight=w)
            pr_clean[test, ai] = clf.predict_proba(sc.transform(xc[test]))[:, 1]
            pr_gain[test, ai] = clf.predict_proba(sc.transform(xg[test]))[:, 1]
            pr_aff[test, ai] = clf.predict_proba(sc.transform(xa[test]))[:, 1]

    _, g_inv, g_cnt = np.unique(groups, return_inverse=True, return_counts=True)
    pw = 1.0 / g_cnt[g_inv]
    n_g = len(g_cnt)
    draws = np.random.default_rng(42).multinomial(n_g, np.full(n_g, 1.0 / n_g), size=5000)

    def score_table(pr_mat):
        res = {}
        for ai, an in enumerate(arm_names):
            s = pr_mat[:, ai]
            pat_aps = [float(average_precision_score(y[g_inv == g], s[g_inv == g])) for g in range(n_g) if len(np.unique(y[g_inv == g])) == 2]
            res[an] = dict(
                ap=float(average_precision_score(y, s, sample_weight=pw)),
                auroc=float(roc_auc_score(y, s, sample_weight=pw)),
                patient_median_ap=float(np.median(pat_aps)),
            )
        return res

    clean_scores = score_table(pr_clean)
    gain_scores = score_table(pr_gain)
    aff_scores = score_table(pr_aff)

    boot_clean = {an: ap_bootstrap(y, pr_clean[:, ai], g_inv, g_cnt, draws) for ai, an in enumerate(arm_names)}
    boot_gain = {an: ap_bootstrap(y, pr_gain[:, ai], g_inv, g_cnt, draws) for ai, an in enumerate(arm_names)}
    boot_aff = {an: ap_bootstrap(y, pr_aff[:, ai], g_inv, g_cnt, draws) for ai, an in enumerate(arm_names)}

    def contrast_pair(boot_map, score_map, a, b):
        diff = boot_map[a] - boot_map[b]
        dv = diff[np.isfinite(diff)]
        p = min(1.0, float(2.0 * min((np.sum(dv <= 0.0) + 1) / (len(dv) + 1), (np.sum(dv >= 0.0) + 1) / (len(dv) + 1))))
        return dict(delta_ap=float(score_map[a]["ap"] - score_map[b]["ap"]), ci95=[float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))], p_two_sided=p)

    incart_pairs = [
        ("RR_plus_cov_airm_full", "RR_plus_cov_euc_trnorm"),
        ("RR_plus_cov_airm_full", "RR_plus_cov_le"),
        ("RR_plus_cov_airm_full", "RR_plus_cov_airm_dist"),
        ("RR_plus_cov_airm_full", "RR_plus_corr_le"),
        ("RR_rel_plus_cov_airm_full", "RR_rel_plus_cov_euc_trnorm"),
        ("RR_rel_plus_cov_airm_full", "RR_rel_plus_cov_le"),
        ("RR_rel_plus_cov_airm_full", "RR_rel_plus_corr_le"),
        ("RR_rel_plus_cov_airm_full", "RR_rel"),
        ("cov_airm_full_only", "cov_euc_trnorm_only"),
        ("cov_airm_full_only", "cov_le_only"),
    ]
    return dict(
        n_beats=int(len(y)), n_N=int((y == 0).sum()), n_V=int((y == 1).sum()), n_patients=int(n_g),
        degenerate_windows=int(deg_clean),
        feature_drift=feat_drift,
        clean=clean_scores,
        gain_perturbed=gain_scores,
        affine_perturbed=aff_scores,
        clean_contrasts={f"{a}_minus_{b}": contrast_pair(boot_clean, clean_scores, a, b) for a, b in incart_pairs},
        gain_contrasts={f"{a}_minus_{b}": contrast_pair(boot_gain, gain_scores, a, b) for a, b in incart_pairs},
        affine_contrasts={f"{a}_minus_{b}": contrast_pair(boot_aff, aff_scores, a, b) for a, b in incart_pairs},
    )


# ---------------- Part A: Zero-training error diagnosis ----------------
def run_error_diagnosis(project_root: Path, data: dict):
    res_dir = project_root / ".scratch" / "20261123-resnet1d-cross-backbone-6seed" / "formal"
    inc_dir = project_root / ".scratch" / "20261123-riem-morph-rhythm-coupled-6seed" / "formal"
    s1_res_dir = res_dir / "frozen_s1_resnet"

    # 1. ResNet CPSC public: drift of z_base & h_glob and stage2_ep
    cpsc_fit = np.flatnonzero((data["source"] != "CPSC") & (data["role"] == "T"))
    cpsc_val = np.flatnonzero((data["source"] != "CPSC") & (data["role"] == "V"))
    cpsc_tgt_pub = np.flatnonzero((data["source"] == "CPSC") & (data["role"] == "V") & (data["site"] == "cpsc_public"))

    drift_rows, s2_eps = [], []
    p_base_all, p_s2_all, p_r40_all = [], [], []
    for s in SEEDS:
        z1 = np.load(s1_res_dir / f"s1_resnet_seed{s}_CPSC.npz")
        zb, hg = z1["z_base_all"], z1["h_glob_all"]
        drift_rows.append(dict(
            seed=s,
            z_fit_mean=float(zb[cpsc_fit].mean()), z_fit_std=float(zb[cpsc_fit].std()),
            z_val_mean=float(zb[cpsc_val].mean()), z_tgt_mean=float(zb[cpsc_tgt_pub].mean()), z_tgt_std=float(zb[cpsc_tgt_pub].std()),
            h_fit_l2=float(np.linalg.norm(hg[cpsc_fit], axis=1).mean()),
            h_val_l2=float(np.linalg.norm(hg[cpsc_val], axis=1).mean()),
            h_tgt_l2=float(np.linalg.norm(hg[cpsc_tgt_pub], axis=1).mean()),
            h_mean_shift_l2=float(np.linalg.norm(hg[cpsc_tgt_pub].mean(axis=0) - hg[cpsc_fit].mean(axis=0))),
        ))
        z_b = np.load(res_dir / f"seed{s}" / "CPSC__stage1_base.npz")
        z_g = np.load(res_dir / f"seed{s}" / "CPSC__stage2_global_only.npz")
        z_r = np.load(res_dir / f"seed{s}" / "CPSC__riem_morph40_only.npz")
        sub = data["site"][z_b["tgt_idx"]] == "cpsc_public"
        y_s_pub = data["y"][z_b["tgt_idx"]][sub]
        s2_eps.append(dict(
            seed=s,
            s1_ep=int(z1["best_s1_ep"]),
            s1_val_ap=float(z1["best_s1_ap"]),
            seed_ap_base=float(average_precision_score(y_s_pub, z_b["tgt_probs_cal"][sub])),
            seed_ap_s2_only=float(average_precision_score(y_s_pub, z_g["tgt_probs_cal"][sub])),
            seed_ap_r40=float(average_precision_score(y_s_pub, z_r["tgt_probs_cal"][sub])),
        ))
        p_base_all.append(z_b["tgt_probs_cal"][sub])
        p_s2_all.append(z_g["tgt_probs_cal"][sub])
        p_r40_all.append(z_r["tgt_probs_cal"][sub])

    pb, ps2, pr40 = np.mean(p_base_all, axis=0), np.mean(p_s2_all, axis=0), np.mean(p_r40_all, axis=0)
    t_idx = z_b["tgt_idx"][sub]
    y_pub = data["y"][t_idx]
    rb = np.argsort(np.argsort(-pb))
    rs2 = np.argsort(np.argsort(-ps2))
    rr40 = np.argsort(np.argsort(-pr40))
    pos_idx = np.flatnonzero(y_pub == 1)
    neg_idx = np.flatnonzero(y_pub == 0)
    worst_pos_drop = sorted(pos_idx, key=lambda i: int(rs2[i] - rb[i]), reverse=True)[:8]
    worst_neg_rise = sorted(neg_idx, key=lambda i: int(rs2[i] - rb[i]))[:8]

    cpsc_diag = dict(
        ap_base=float(average_precision_score(y_pub, pb)),
        ap_s2_global_only=float(average_precision_score(y_pub, ps2)),
        ap_r40=float(average_precision_score(y_pub, pr40)),
        drift_summary=dict(
            mean_h_fit_l2=float(np.mean([r["h_fit_l2"] for r in drift_rows])),
            mean_h_val_l2=float(np.mean([r["h_val_l2"] for r in drift_rows])),
            mean_h_tgt_l2=float(np.mean([r["h_tgt_l2"] for r in drift_rows])),
            mean_h_shift_l2=float(np.mean([r["h_mean_shift_l2"] for r in drift_rows])),
        ),
        s2_epochs_and_temps=s2_eps,
        worst_pos_rank_drops=[dict(row=int(data["rows"][t_idx[i]]), rank_base=int(rb[i]), rank_s2=int(rs2[i]), rank_r40=int(rr40[i]), p_base=float(pb[i]), p_s2=float(ps2[i]), p_r40=float(pr40[i])) for i in worst_pos_drop],
        worst_neg_rank_rises=[dict(row=int(data["rows"][t_idx[i]]), rank_base=int(rb[i]), rank_s2=int(rs2[i]), rank_r40=int(rr40[i]), p_base=float(pb[i]), p_s2=float(ps2[i]), p_r40=float(pr40[i])) for i in worst_neg_rise],
    )

    # 2. Chapman-Ningbo (579/22) error analysis on Inception1D & ResNet
    cn_diag = {}
    for bname, bdir in (("inception1d", inc_dir), ("resnet1d", res_dir)):
        pb_l, ps_l, pr_l = [], [], []
        for s in SEEDS:
            zb = np.load(bdir / f"seed{s}" / "Chapman-Ningbo__stage1_base.npz")
            zs = np.load(bdir / f"seed{s}" / "Chapman-Ningbo__stage2_global_only.npz")
            zr = np.load(bdir / f"seed{s}" / "Chapman-Ningbo__riem_morph40_only.npz")
            pb_l.append(zb["tgt_probs_cal"])
            ps_l.append(zs["tgt_probs_cal"])
            pr_l.append(zr["tgt_probs_cal"])
        t_cn = zb["tgt_idx"]
        y_cn = data["y"][t_cn]
        pb_c, ps_c, pr_c = np.mean(pb_l, axis=0), np.mean(ps_l, axis=0), np.mean(pr_l, axis=0)
        rb_c, rr_c = np.argsort(np.argsort(-pb_c)), np.argsort(np.argsort(-pr_c))
        pos_c = np.flatnonzero(y_cn == 1)
        neg_c = np.flatnonzero(y_cn == 0)
        # Count beats for top dropped positives & top false positives
        def beat_info(local_i):
            g_i = t_cn[local_i]
            vl = max(min(int(data["valid_mask"][g_i].sum()), 1000), 30)
            xf = highpass(data["wave"][g_i], vl)[SELECT]
            pk = detect_r(xf, vl)
            return dict(row=int(data["rows"][g_i]), n_beats=int(len(pk)), rms=float(np.sqrt(np.mean(xf[:, :vl] ** 2))),
                        rank_base=int(rb_c[local_i]), rank_r40=int(rr_c[local_i]), p_base=float(pb_c[local_i]), p_s2=float(ps_c[local_i]), p_r40=float(pr_c[local_i]))
        drop_pos = sorted(pos_c, key=lambda i: int(rr_c[i] - rb_c[i]), reverse=True)[:6]
        high_neg = sorted(neg_c, key=lambda i: float(pr_c[i]), reverse=True)[:6]
        cn_diag[bname] = dict(
            ap_base=float(average_precision_score(y_cn, pb_c)),
            ap_s2=float(average_precision_score(y_cn, ps_c)),
            ap_r40=float(average_precision_score(y_cn, pr_c)),
            dropped_positives=[beat_info(i) for i in drop_pos],
            top_false_positives=[beat_info(i) for i in high_neg],
        )
    return dict(resnet_cpsc_public_drop=cpsc_diag, chapman_ningbo=cn_diag)


# ---------------- Stage 2 Training & Perturbation Evaluation on Cached Frozen Backbones ----------------
def train_stage2_on_frozen(z_base_all, h_glob_all, best_s1_ap, feat_arr, fit_idx, val_idx, tgt_idx, y_all, src_all, seed, device, smoke=False, extra_tgt_feats=None):
    y_t = torch.as_tensor(y_all.astype(np.float32), device=device)
    val_src = src_all[val_idx]
    val_sources = np.unique(val_src)
    y_val = y_all[val_idx]

    def std_arr(arr, m, s):
        return torch.as_tensor(((arr - m[None, :]) / s[None, :]).astype(np.float32), device=device)

    if feat_arr is None:
        x_in_all = h_glob_all
        m_f = s_f = None
    else:
        m_f = feat_arr[fit_idx].mean(axis=0)
        s_f = np.maximum(feat_arr[fit_idx].std(axis=0), 1e-6)
        x_in_all = torch.cat([h_glob_all, std_arr(feat_arr, m_f, s_f)], dim=1)

    set_deterministic(seed + 40000)
    head = SingleConcatHead(int(x_in_all.shape[1])).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    rng = np.random.default_rng(seed + 700)

    def eval_idx(indices, custom_x=None):
        head.eval()
        with torch.inference_mode():
            x_use = x_in_all[indices] if custom_x is None else custom_x
            return head(z_base_all[indices], x_use).cpu().numpy()

    best_ap, best_ep = float(best_s1_ap), 0
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    for ep2 in range(1, (3 if smoke else 60) + 1):
        head.train()
        for batch in np.array_split(rng.permutation(fit_idx), max(1, math.ceil(len(fit_idx) / 64))):
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(head(z_base_all[batch], x_in_all[batch]), y_t[batch]).backward()
            opt.step()
        vz = eval_idx(val_idx)
        m_ap = float(np.mean([average_precision_score(y_val[val_src == sn], vz[val_src == sn]) for sn in val_sources]))
        if m_ap > best_ap:
            best_ap, best_ep = m_ap, ep2
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if not smoke and ep2 >= 5 and (ep2 - best_ep) >= 10:
            break

    head.load_state_dict(best_state)
    vz = eval_idx(val_idx)
    tz = eval_idx(tgt_idx)
    temp = fit_temperature(vz, y_val)
    res = dict(
        val_probs=sigmoid_np(vz / temp),
        tgt_probs=sigmoid_np(tz / temp),
        temperature=float(temp),
        best_ep=int(best_ep),
    )
    if extra_tgt_feats is not None and feat_arr is not None:
        pert_probs = {}
        for pname, p_arr in extra_tgt_feats.items():
            x_p = torch.cat([h_glob_all[tgt_idx], std_arr(p_arr[tgt_idx], m_f, s_f)], dim=1)
            pert_probs[pname] = sigmoid_np(eval_idx(tgt_idx, custom_x=x_p) / temp)
        res["pert_tgt_probs"] = pert_probs
    return res


def eval_backbone_suite(backbone: str, frozen_dir: Path, file_prefix: str, data: dict, feats_clean: dict, feats_gain: dict, feats_aff: dict, arms: tuple, extra_pairs: list, device: torch.device):
    preds = {a: {} for a in arms}
    vpreds = {a: {} for a in arms}
    pert_preds = {"gain": {a: {} for a in arms}, "affine": {a: {} for a in arms}}

    for seed in SEEDS:
        for held in HELD_SOURCES:
            fit_idx = np.flatnonzero((data["source"] != held) & (data["role"] == "T"))
            val_idx = np.flatnonzero((data["source"] != held) & (data["role"] == "V"))
            tgt_idx = np.flatnonzero((data["source"] == held) & (data["role"] == "V"))
            z1 = np.load(frozen_dir / f"{file_prefix}_seed{seed}_{held}.npz")
            zb = torch.as_tensor(z1["z_base_all"], device=device)
            hg = torch.as_tensor(z1["h_glob_all"], device=device)
            best_s1_ap = float(z1["best_s1_ap"])

            # stage1_base
            vz0, tz0 = zb[val_idx].cpu().numpy(), zb[tgt_idx].cpu().numpy()
            t0 = fit_temperature(vz0, data["y"][val_idx])
            vpreds["stage1_base"][(seed, held)] = (val_idx, sigmoid_np(vz0 / t0))
            preds["stage1_base"][(seed, held)] = (tgt_idx, sigmoid_np(tz0 / t0))
            pert_preds["gain"]["stage1_base"][(seed, held)] = (tgt_idx, sigmoid_np(tz0 / t0))
            pert_preds["affine"]["stage1_base"][(seed, held)] = (tgt_idx, sigmoid_np(tz0 / t0))

            for arm in arms[1:]:
                f_c = None if arm == "stage2_global_only" else feats_clean[arm]
                ex_f = None
                if arm in feats_gain:
                    ex_f = {"gain": feats_gain[arm], "affine": feats_aff[arm]}
                r = train_stage2_on_frozen(zb, hg, best_s1_ap, f_c, fit_idx, val_idx, tgt_idx, data["y"], data["source"], seed, device, smoke=False, extra_tgt_feats=ex_f)
                vpreds[arm][(seed, held)] = (val_idx, r["val_probs"])
                preds[arm][(seed, held)] = (tgt_idx, r["tgt_probs"])
                if "pert_tgt_probs" in r:
                    pert_preds["gain"][arm][(seed, held)] = (tgt_idx, r["pert_tgt_probs"]["gain"])
                    pert_preds["affine"][arm][(seed, held)] = (tgt_idx, r["pert_tgt_probs"]["affine"])
                else:
                    pert_preds["gain"][arm][(seed, held)] = (tgt_idx, r["tgt_probs"])
                    pert_preds["affine"][arm][(seed, held)] = (tgt_idx, r["tgt_probs"])
        print(f"BACKBONE_DONE {backbone} seed={seed}", flush=True)

    # Summarize clean + gain + affine
    cohorts = [("ptb_xl", "PTB-XL", "ptb_xl"), ("chapman_ningbo", "Chapman-Ningbo", "chapman_ningbo"), ("cpsc_public", "CPSC", "cpsc_public"), ("cpsc_supplemental", "CPSC", "cpsc_supplemental")]
    base_pairs = [
        ("cov_airm_full", "stage1_base"),
        ("cov_airm_full", "stage2_global_only"),
        ("cov_airm_full", "corr40_le"),
        ("cov_airm_full", "cov_euc_trnorm"),
        ("cov_airm_full", "cov_euc_raw"),
        ("cov_airm_full", "cov_le"),
        ("cov_airm_full", "cov_airm_dist"),
        ("cov_airm_dist", "stage2_global_only"),
        ("cov_le", "cov_euc_trnorm"),
        ("corr40_le", "corr40_euc"),
        ("corr40_le", "stage2_global_only"),
    ] + extra_pairs

    def summarize_pred_map(pmap, compute_contrasts=True):
        out_c, out_con = {}, {}
        py, pg, pids, pk = [], [], [], 0
        pens = {a: [] for a in arms}
        pseed = {a: {s: [] for s in SEEDS} for a in arms}

        def do_block(cname, y_c, g_c, ids_c, K_val, emap, smap):
            res_c = dict(n_records=int(len(y_c)), n_positive=int(y_c.sum()), n_groups=int(len(np.unique(g_c))), alarm_budget_K=int(K_val), arms={})
            for a in arms:
                ep = emap[a]
                p05 = (ep >= 0.5).astype(int)
                rk = np.lexsort((ids_c, -ep))
                s_aps = [float(average_precision_score(y_c, smap[a][s])) for s in SEEDS]
                res_c["arms"][a] = dict(
                    mean_ap=float(np.mean(s_aps)), std_ap=float(np.std(s_aps, ddof=1)),
                    ens_ap=float(average_precision_score(y_c, ep)), ens_auroc=float(roc_auc_score(y_c, ep)),
                    ens_brier=float(brier_score_loss(y_c, ep)), ens_f1_05=float(f1_score(y_c, p05, zero_division=0)),
                    ens_prec_05=float(precision_score(y_c, p05, zero_division=0)), ens_rec_05=float(recall_score(y_c, p05, zero_division=0)),
                    ens_eq_tp=int(y_c[rk[:K_val]].sum()) if K_val > 0 else 0,
                )
            out_c[cname] = res_c
            if not compute_contrasts:
                return
            _, g_inv = np.unique(g_c, return_inverse=True)
            n_g = int(g_inv.max() + 1)
            mult = np.random.default_rng(20261123).multinomial(n_g, np.full(n_g, 1.0 / n_g), size=10000)
            draws = {a: vectorized_ap_bootstrap(y_c, emap[a], g_inv, mult) for a in arms}
            con_c = {}
            for na, ra in base_pairs:
                if na not in arms or ra not in arms:
                    continue
                diff = draws[na] - draws[ra]
                dv = diff[np.isfinite(diff)]
                p_ap = min(1.0, float(2.0 * min((np.sum(dv <= 0.0) + 1) / (len(dv) + 1), (np.sum(dv >= 0.0) + 1) / (len(dv) + 1))))
                psd = [float(average_precision_score(y_c, smap[na][s]) - average_precision_score(y_c, smap[ra][s])) for s in SEEDS]
                d_br, p_br = paired_brier_group_p(y_c, emap[na], emap[ra], g_inv)
                p_auc = delong_pvalue(y_c, emap[na], emap[ra])
                pn, pr = (emap[na] >= 0.5).astype(int), (emap[ra] >= 0.5).astype(int)
                con_c[f"{na}_minus_{ra}"] = dict(
                    delta_ap=float(res_c["arms"][na]["ens_ap"] - res_c["arms"][ra]["ens_ap"]),
                    ci95=[float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))], p_ap_two_sided=p_ap,
                    mean_seed_delta_ap=float(np.mean(psd)), positive_seeds=int(sum(x > 0 for x in psd)), n_seeds=len(SEEDS),
                    delta_auroc=float(res_c["arms"][na]["ens_auroc"] - res_c["arms"][ra]["ens_auroc"]), p_auroc_delong=p_auc,
                    delta_brier=d_br, p_brier_perm=p_br,
                    delta_f1_05=float(f1_score(y_c, pn, zero_division=0) - f1_score(y_c, pr, zero_division=0)),
                    p_f1_05=paired_f1_group_p(y_c, pn, pr, g_inv, mult),
                    delta_eq_tp=int(res_c["arms"][na]["ens_eq_tp"] - res_c["arms"][ra]["ens_eq_tp"]),
                )
            out_con[cname] = con_c

        for cname, held, sk in cohorts:
            v_idx0, _ = vpreds["stage1_base"][(SEEDS[0], held)]
            t_idx0, _ = pmap["stage1_base"][(SEEDS[0], held)]
            sub = data["site"][t_idx0] == sk
            y_c = data["y"][t_idx0][sub]
            g_c = np.array([f"{cname}::{x}" for x in data["groups"][t_idx0][sub]])
            ids_c = data["rows"][t_idx0][sub]
            thr = threshold_at_sp95(data["y"][v_idx0], np.mean([vpreds["stage1_base"][(s, held)][1] for s in SEEDS], axis=0))
            K_val = int(np.sum(np.mean([preds["stage1_base"][(s, held)][1][sub] for s in SEEDS], axis=0) >= thr))
            emap, smap = {}, {a: {} for a in arms}
            for a in arms:
                arr = [pmap[a][(s, held)][1][sub] for s in SEEDS]
                for si, s in enumerate(SEEDS):
                    smap[a][s] = arr[si]
                emap[a] = np.mean(arr, axis=0)
            do_block(cname, y_c, g_c, ids_c, K_val, emap, smap)
            if cname != "cpsc_supplemental":
                py.append(y_c); pg.append(g_c); pids.append(ids_c); pk += K_val
                for a in arms:
                    pens[a].append(emap[a])
                    for s in SEEDS: pseed[a][s].append(smap[a][s])
        do_block("pooled_3main", np.concatenate(py), np.concatenate(pg), np.concatenate(pids), pk,
                 {a: np.concatenate(pens[a]) for a in arms}, {a: {s: np.concatenate(pseed[a][s]) for s in SEEDS} for a in arms})
        return out_c, out_con

    clean_c, clean_con = summarize_pred_map(preds, compute_contrasts=True)
    gain_c, _ = summarize_pred_map(pert_preds["gain"], compute_contrasts=False)
    aff_c, _ = summarize_pred_map(pert_preds["affine"], compute_contrasts=False)
    return dict(clean_cohorts=clean_c, clean_contrasts=clean_con, gain_perturbed_cohorts=gain_c, affine_perturbed_cohorts=aff_c)


def run_smoke(project_root: Path, device: torch.device):
    data = load_tv_data(project_root)
    # Pick 16 real records from T/V
    sub_idx = np.arange(16)
    sub_w, sub_m = data["wave"][sub_idx], data["valid_mask"][sub_idx]
    f_clean, deg_q, deg_s, _ = extract_short_cov_features(sub_w, sub_m, transform_list=None, n_workers=4)
    Ws = sample_perturbations(16, "affine", seed=12345)
    f_aff, _, _, _ = extract_short_cov_features(sub_w, sub_m, transform_list=Ws, n_workers=4)

    ok_mask = (deg_q == 0) & (deg_s == 0)
    assert ok_mask.sum() >= 10, f"Too few non-degenerate smoke records: {ok_mask.sum()}"
    err_airm_dist = float(np.max(np.abs(f_clean["cov_airm_dist"][ok_mask] - f_aff["cov_airm_dist"][ok_mask])))
    err_airm_full = float(np.max(np.abs(f_clean["cov_airm_full"][ok_mask] - f_aff["cov_airm_full"][ok_mask])))
    err_le = float(np.max(np.abs(f_clean["cov_le"][ok_mask] - f_aff["cov_le"][ok_mask])))
    err_et = float(np.max(np.abs(f_clean["cov_euc_trnorm"][ok_mask] - f_aff["cov_euc_trnorm"][ok_mask])))
    print(f"SMOKE_GL8_AFFINE_ERR: airm_dist={err_airm_dist:.3e}, airm_full={err_airm_full:.3e}, cov_le={err_le:.3e}, cov_euc_trnorm={err_et:.3e}", flush=True)
    assert err_airm_dist < 1e-4, f"AIRM dist not affine invariant: {err_airm_dist}"
    assert err_airm_full < 1e-4, f"AIRM full not affine invariant: {err_airm_full}"

    # INCART label flip test
    inc_smoke = run_incart_suite(project_root, smoke=True, n_workers=2)
    print(f"SMOKE_INCART: {inc_smoke}", flush=True)

    # GPU 3 determinism test on cached frozen Stage 1 Inception1D
    frozen_dir = project_root / ".scratch" / "20261123-riem-component-shrinkage-6seed" / "formal" / "frozen_s1"
    z1 = np.load(frozen_dir / "s1_seed101_PTB-XL.npz")
    zb = torch.as_tensor(z1["z_base_all"], device=device)
    hg = torch.as_tensor(z1["h_glob_all"], device=device)
    fit_idx = np.flatnonzero((data["source"] != "PTB-XL") & (data["role"] == "T"))[:128]
    val_idx = np.flatnonzero((data["source"] != "PTB-XL") & (data["role"] == "V"))[:64]
    tgt_idx = np.flatnonzero((data["source"] == "PTB-XL") & (data["role"] == "V"))[:64]
    dummy_feat = np.zeros((len(data["y"]), 43), dtype=np.float32)
    dummy_feat[sub_idx] = f_clean["cov_airm_full"]
    r0 = train_stage2_on_frozen(zb, hg, float(z1["best_s1_ap"]), dummy_feat, fit_idx, val_idx, tgt_idx, data["y"], data["source"], 101, device, smoke=True)
    r1 = train_stage2_on_frozen(zb, hg, float(z1["best_s1_ap"]), dummy_feat, fit_idx, val_idx, tgt_idx, data["y"], data["source"], 101, device, smoke=True)
    det_diff = float(np.max(np.abs(r0["tgt_probs"] - r1["tgt_probs"])))
    print(f"SMOKE_GPU_DET_DIFF={det_diff:.3e}", flush=True)
    assert det_diff == 0.0
    print("SMOKE_ALL_PASS", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "formal"), required=True)
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "smoke":
        run_smoke(args.project_root, device)
        return

    t0 = time.time()
    data = load_tv_data(args.project_root)

    # Part A: Error diagnosis + covariance spectrum audit
    print("[Part A] Running zero-training error diagnosis...", flush=True)
    part_a_err = run_error_diagnosis(args.project_root, data)

    print("[Part A/B] Extracting clean record-targeted covariance features (7,112 records)...", flush=True)
    cov_clean, deg_q, deg_s, cov_stats = extract_short_cov_features(data["wave"], data["valid_mask"], transform_list=None, n_workers=args.workers)
    print(f"Cov stats: {cov_stats}", flush=True)

    # Perturbed short-record features (only need V records, but extracting all or V-masked keeps alignment trivial)
    print("[Part C] Extracting gain & affine perturbed short-record features...", flush=True)
    Ws_gain = sample_perturbations(len(data["y"]), "gain", seed=20261124)
    Ws_aff = sample_perturbations(len(data["y"]), "affine", seed=20261125)
    cov_gain, _, _, _ = extract_short_cov_features(data["wave"], data["valid_mask"], transform_list=Ws_gain, n_workers=args.workers)
    cov_aff, _, _, _ = extract_short_cov_features(data["wave"], data["valid_mask"], transform_list=Ws_aff, n_workers=args.workers)

    # Load existing corr40 + morph_rhythm caches
    shrink_z = np.load(args.project_root / ".scratch" / "20261123-riem-component-shrinkage-6seed" / "feat_cache_shrinkage.npz")
    mr_z = np.load(args.project_root / ".scratch" / "20261123-riem-morph-rhythm-coupled-6seed" / "feat_cache_morph_rhythm.npz")
    corr40_le = shrink_z["riem_full40_s20"].astype(np.float32)
    corr40_euc = shrink_z["euc_full40_s20"].astype(np.float32)
    corr40_le_gain = compute_corr40_perturbed(data["wave"], data["valid_mask"], Ws_gain)
    corr40_le_aff = compute_corr40_perturbed(data["wave"], data["valid_mask"], Ws_aff)

    # Short-record feature drift on non-degenerate V records
    v_ok = (data["role"] == "V") & (deg_q == 0) & (deg_s == 0)
    short_feat_drift = {}
    for k, arr_c, arr_g, arr_a in (
        ("cov_airm_dist", cov_clean["cov_airm_dist"], cov_gain["cov_airm_dist"], cov_aff["cov_airm_dist"]),
        ("cov_airm_full", cov_clean["cov_airm_full"], cov_gain["cov_airm_full"], cov_aff["cov_airm_full"]),
        ("cov_le", cov_clean["cov_le"], cov_gain["cov_le"], cov_aff["cov_le"]),
        ("cov_euc_trnorm", cov_clean["cov_euc_trnorm"], cov_gain["cov_euc_trnorm"], cov_aff["cov_euc_trnorm"]),
        ("cov_euc_raw", cov_clean["cov_euc_raw"], cov_gain["cov_euc_raw"], cov_aff["cov_euc_raw"]),
        ("corr40_le", corr40_le, corr40_le_gain, corr40_le_aff),
    ):
        bc = arr_c[v_ok].astype(np.float64)
        denom = max(float(np.linalg.norm(bc)), 1e-12)
        short_feat_drift[k] = dict(
            n_eval_non_deg=int(v_ok.sum()),
            gain_rel_l2=float(np.linalg.norm(arr_g[v_ok] - bc) / denom),
            gain_max_abs=float(np.max(np.abs(arr_g[v_ok] - bc))),
            affine_rel_l2=float(np.linalg.norm(arr_a[v_ok] - bc) / denom),
            affine_max_abs=float(np.max(np.abs(arr_a[v_ok] - bc))),
        )
    print(f"Short-record feature drift: {json.dumps(short_feat_drift, indent=2)}", flush=True)

    feats_clean = dict(corr40_le=corr40_le, corr40_euc=corr40_euc, **cov_clean,
                       resnet_morph40_rr12=mr_z["riem_morph40_rr12"].astype(np.float32),
                       resnet_full60_coupled=mr_z["riem_full60_coupled"].astype(np.float32))
    feats_gain = dict(corr40_le=corr40_le_gain, **cov_gain)
    feats_aff = dict(corr40_le=corr40_le_aff, **cov_aff)

    # Part B1: INCART 32-patient 5-fold (clean + gain + affine)
    print("[Part B1] Running INCART 32-patient 5-fold suite...", flush=True)
    incart_res = run_incart_suite(args.project_root, smoke=False, n_workers=args.workers)

    # Part B2: Inception1D 6-seed on cached frozen Stage 1
    print("[Part B2] Running Inception1D 6-seed on frozen Stage 1 (GPU 3)...", flush=True)
    inc_frozen = args.project_root / ".scratch" / "20261123-riem-component-shrinkage-6seed" / "formal" / "frozen_s1"
    inc_res = eval_backbone_suite("inception1d", inc_frozen, "s1", data, feats_clean, feats_gain, feats_aff, ARMS_COMMON, [], device)

    # Part B3: 1D-ResNet 6-seed on cached frozen Stage 1 + 52-dim & 60-dim direct contrast
    print("[Part B3] Running 1D-ResNet 6-seed on frozen Stage 1 + 52d contrast (GPU 3)...", flush=True)
    res_frozen = args.project_root / ".scratch" / "20261123-resnet1d-cross-backbone-6seed" / "formal" / "frozen_s1_resnet"
    res_arms = ARMS_COMMON + ("resnet_morph40_rr12", "resnet_full60_coupled")
    res_extra_pairs = [
        ("resnet_full60_coupled", "resnet_morph40_rr12"),
        ("resnet_morph40_rr12", "corr40_le"),
        ("resnet_full60_coupled", "corr40_le"),
        ("cov_airm_full", "resnet_full60_coupled"),
    ]
    res_res = eval_backbone_suite("resnet1d", res_frozen, "s1_resnet", data, feats_clean, feats_gain, feats_aff, res_arms, res_extra_pairs, device)

    summary = dict(
        batch_id="20261124-airm-record-targeted-cov-6seed",
        elapsed_sec=round(time.time() - t0, 2),
        script_sha256=sha256_file(Path(__file__).resolve()),
        part_a_cov_spectrum_audit=cov_stats,
        part_a_error_diagnosis=part_a_err,
        part_c_short_feature_drift=short_feat_drift,
        part_b_incart=incart_res,
        part_b_inception1d=inc_res,
        part_b_resnet1d=res_res,
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"FORMAL_ALL_DONE elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
