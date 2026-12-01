"""Batch 20261124-mt4-stage2-riemann-concat-and-mlp-6seed.

Zero Stage 1 retraining: reuses cached hp_aug_mt4_s1 frozen representations (z_all, h_all)
for BiGRU and Inception1D across 6 seeds (101-106) x 3 LOSO folds, and evaluates:
  - SingleConcatHead residual heads across matched Euclidean vs Riemannian geometries (40d, LSM, 46d lowrank, 60d coupled, 86d combo) + sham global_only
  - Decoupled pure-geometry GeoOnlyMLP (no h_all) convexly fused with calibrated mt4_s1_base
  - Cross-family Inception1D + BiGRU equal-weight ensemble
Strictly frozen dev T/V only (never reading E or Georgia).
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

import multitask_confounder_highpass_stage1_6seed_20261124 as mt4
from beat_riemann_gated_dl_20261123 import threshold_at_sp95
from dual_stream_beat_riemann_dl_20261123 import vectorized_ap_bootstrap
from two_stage_beat_riemann_dl_20261123 import fit_temperature, sigmoid_np
from riem_v2_dualpath_upgrade_20261123 import (
    delong_pvalue,
    paired_brier_group_p,
    paired_f1_group_p,
)
from riem_component_shrinkage_6seed_20261123 import SingleConcatHead
from multi_family_baselines_6seed_20261124 import set_full_deterministic, atomic_savez

HELD_SOURCES = ("PTB-XL", "Chapman-Ningbo", "CPSC")
COHORTS = (
    ("ptb_xl", "PTB-XL", "ptb_xl"),
    ("chapman_ningbo", "Chapman-Ningbo", "chapman_ningbo"),
    ("cpsc_public", "CPSC", "cpsc_public"),
    ("cpsc_supplemental", "CPSC", "cpsc_supplemental"),
)
W_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)

CONCAT_GEOS = (
    "euc40_s20",
    "riem40_s20",
    "euc40_low",
    "corr40_lsm",
    "euc_lowrank",
    "airm_nopt",
    "euc60",
    "riem60",
    "euc_combo",
    "riem_combo",
)
DMLP_GEOS = ("euc_lowrank", "airm_nopt", "euc_combo", "riem_combo")
ALL_ARMS = (
    ["mt4_s1_base", "mt4_s2_global_only"]
    + [f"mt4_concat_{g}" for g in CONCAT_GEOS]
    + [f"mt4_dmlp_{g}" for g in DMLP_GEOS]
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def macro_val_ap(y_val, val_src, val_sources, scores) -> float:
    return float(
        np.mean([average_precision_score(y_val[val_src == sn], scores[val_src == sn]) for sn in val_sources])
    )


def load_all_geo(project_root: Path, expected_rows: np.ndarray) -> dict[str, np.ndarray]:
    sh = np.load(project_root / ".scratch/20261123-riem-component-shrinkage-6seed/feat_cache_shrinkage.npz")
    c60 = np.load(project_root / ".scratch/20261123-riem-morph-rhythm-coupled-6seed/feat_cache_morph_rhythm.npz")
    ph = np.load(project_root / ".scratch/20261124-phcm-and-dipole-crosscov-6seed/features.npz")
    assert np.array_equal(ph["rows"], expected_rows)
    return {
        "euc40_s20": sh["euc_full40_s20"].astype(np.float32),
        "riem40_s20": sh["riem_full40_s20"].astype(np.float32),
        "euc40_low": ph["clean__corr40_euc_low"].astype(np.float32),
        "corr40_lsm": ph["clean__corr40_lsm"].astype(np.float32),
        "euc_lowrank": ph["clean__lowrank_euc_crosscov"].astype(np.float32),
        "airm_nopt": ph["clean__lowrank_airm_no_pt"].astype(np.float32),
        "euc60": c60["euc_full60_coupled"].astype(np.float32),
        "riem60": c60["riem_full60_coupled"].astype(np.float32),
        "euc_combo": np.concatenate([ph["clean__lowrank_euc_crosscov"], ph["clean__corr40_euc_low"]], axis=1).astype(np.float32),
        "riem_combo": np.concatenate([ph["clean__lowrank_airm_no_pt"], ph["clean__corr40_lsm"]], axis=1).astype(np.float32),
    }


class GeoOnlyMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.35),
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def fit_single_concat(z_base_t, x_in_t, y_t, fit_idx, val_idx, tgt_idx, y_val, val_src, val_sources, best_s1_ap, seed, device, smoke=False):
    set_full_deterministic(seed + 40000)
    head = SingleConcatHead(int(x_in_t.shape[1])).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    rng = np.random.default_rng(seed + 700)

    def eval_s2(indices):
        head.eval()
        with torch.inference_mode():
            return head(z_base_t[indices], x_in_t[indices]).cpu().numpy().astype(np.float64)

    best_ap, best_ep = float(best_s1_ap), 0
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    max_ep = 3 if smoke else 60
    for ep in range(1, max_ep + 1):
        head.train()
        for batch in np.array_split(rng.permutation(fit_idx), max(1, math.ceil(len(fit_idx) / 64))):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(head(z_base_t[batch], x_in_t[batch]), y_t[batch])
            loss.backward()
            opt.step()
        m_ap = macro_val_ap(y_val, val_src, val_sources, eval_s2(val_idx))
        if m_ap > best_ap:
            best_ap, best_ep = m_ap, ep
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if not smoke and ep >= 5 and (ep - best_ep) >= 10:
            break

    head.load_state_dict(best_state)
    vz, tz = eval_s2(val_idx), eval_s2(tgt_idx)
    temp = fit_temperature(vz, y_val)
    return dict(
        val_probs_cal=sigmoid_np(vz / temp),
        tgt_probs_cal=sigmoid_np(tz / temp),
        temperature=float(temp),
        best_ep=int(best_ep),
    )


def fit_dmlp_fusion(x_geo_raw, vp_s1, tp_s1, data, fit_idx, val_idx, tgt_idx, seed, device, smoke=False):
    y_fit, y_val = data["y"][fit_idx], data["y"][val_idx]
    val_src = data["source"][val_idx]
    val_sources = np.unique(val_src)
    scaler = StandardScaler()
    xf = torch.as_tensor(scaler.fit_transform(x_geo_raw[fit_idx]).astype(np.float32), device=device)
    xv = torch.as_tensor(scaler.transform(x_geo_raw[val_idx]).astype(np.float32), device=device)
    xt = torch.as_tensor(scaler.transform(x_geo_raw[tgt_idx]).astype(np.float32), device=device)
    yf = torch.as_tensor(y_fit.astype(np.float32), device=device)

    set_full_deterministic(seed + 50000)
    model = GeoOnlyMLP(int(xf.shape[1])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    rng = np.random.default_rng(seed + 50700)

    best_ap, best_ep, best_state = -np.inf, 0, None
    max_ep = 3 if smoke else 60
    n_fit = len(fit_idx)
    for ep in range(1, max_ep + 1):
        model.train()
        perm = rng.permutation(n_fit)
        for i in range(0, n_fit, 64):
            b = perm[i : i + 64]
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(xf[b]), yf[b]).backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            vz = model(xv).cpu().numpy().astype(np.float64)
        m_ap = macro_val_ap(y_val, val_src, val_sources, vz)
        if m_ap > best_ap:
            best_ap, best_ep = m_ap, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if not smoke and ep >= 5 and (ep - best_ep) >= 10:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        vz = model(xv).cpu().numpy().astype(np.float64)
        tz = model(xt).cpu().numpy().astype(np.float64)
    temp = fit_temperature(vz, y_val)
    vp_g, tp_g = sigmoid_np(vz / temp), sigmoid_np(tz / temp)

    best_f_ap, best_w, best_vp, best_tp = -np.inf, 0.0, None, None
    for w in W_GRID:
        vp = (1.0 - w) * vp_s1 + w * vp_g
        m_ap = macro_val_ap(y_val, val_src, val_sources, vp)
        if m_ap > best_f_ap:
            best_f_ap, best_w, best_vp = m_ap, w, vp
            best_tp = (1.0 - w) * tp_s1 + w * tp_g
    return dict(
        val_probs_cal=best_vp,
        tgt_probs_cal=best_tp,
        temperature=float(temp),
        best_ep=int(best_ep),
        w_opt=float(best_w),
    )


def run_arch_seed_fold(project_root, data, geo_map, arch, seed, held, device, smoke=False):
    fit_idx = np.flatnonzero((data["source"] != held) & (data["role"] == "T"))
    val_idx = np.flatnonzero((data["source"] != held) & (data["role"] == "V"))
    tgt_idx = np.flatnonzero((data["source"] == held) & (data["role"] == "V"))
    if smoke:
        fit_idx = np.sort(np.concatenate([fit_idx[data["y"][fit_idx] == 1][:16], fit_idx[data["y"][fit_idx] == 0][:112]]))
    y_val = data["y"][val_idx]
    val_src = data["source"][val_idx]
    val_sources = np.unique(val_src)

    mt4_path = project_root / f".scratch/20261124-multitask-confounder-highpass-stage1-6seed/frozen_{arch}/hp_aug_mt4_s1__seed{seed}__{held}.npz"
    zm = np.load(mt4_path)
    z_base_np = zm["z_all"][:, 0].astype(np.float64)
    h_glob_np = zm["h_all"].astype(np.float32)

    z_base_t = torch.as_tensor(z_base_np.astype(np.float32), device=device)
    h_glob_t = torch.as_tensor(h_glob_np, device=device)
    y_t = torch.as_tensor(data["y"].astype(np.float32), device=device)

    vz0, tz0 = z_base_np[val_idx], z_base_np[tgt_idx]
    t0 = fit_temperature(vz0, y_val)
    vp0, tp0 = sigmoid_np(vz0 / t0), sigmoid_np(tz0 / t0)
    best_s1_ap = macro_val_ap(y_val, val_src, val_sources, vz0)

    out = {}
    out["mt4_s1_base"] = dict(val_idx=val_idx, tgt_idx=tgt_idx, val_probs_cal=vp0, tgt_probs_cal=tp0, temperature=float(t0), best_ep=0)
    r_glob = fit_single_concat(z_base_t, h_glob_t, y_t, fit_idx, val_idx, tgt_idx, y_val, val_src, val_sources, best_s1_ap, seed, device, smoke=smoke)
    out["mt4_s2_global_only"] = dict(val_idx=val_idx, tgt_idx=tgt_idx, **r_glob)

    for gname in CONCAT_GEOS:
        g_raw = geo_map[gname]
        m_f = g_raw[fit_idx].mean(axis=0)
        s_f = np.maximum(g_raw[fit_idx].std(axis=0), 1e-6)
        g_std = torch.as_tensor(((g_raw - m_f[None, :]) / s_f[None, :]).astype(np.float32), device=device)
        x_in = torch.cat([h_glob_t, g_std], dim=1)
        r = fit_single_concat(z_base_t, x_in, y_t, fit_idx, val_idx, tgt_idx, y_val, val_src, val_sources, best_s1_ap, seed, device, smoke=smoke)
        out[f"mt4_concat_{gname}"] = dict(val_idx=val_idx, tgt_idx=tgt_idx, **r)

    for gname in DMLP_GEOS:
        r = fit_dmlp_fusion(geo_map[gname], vp0, tp0, data, fit_idx, val_idx, tgt_idx, seed, device, smoke=smoke)
        out[f"mt4_dmlp_{gname}"] = dict(val_idx=val_idx, tgt_idx=tgt_idx, **r)

    return out


def run_smoke(project_root: Path, arch: str, seed: int, device: torch.device):
    data = mt4.load_tv_data_with_4tasks(project_root)
    geo_map = load_all_geo(project_root, data["rows"])
    p0 = run_arch_seed_fold(project_root, data, geo_map, arch, seed, "PTB-XL", device, smoke=True)
    p1 = run_arch_seed_fold(project_root, data, geo_map, arch, seed, "PTB-XL", device, smoke=True)
    max_d = 0.0
    for arm in ALL_ARMS:
        d = float(np.max(np.abs(p0[arm]["tgt_probs_cal"] - p1[arm]["tgt_probs_cal"])))
        assert np.isfinite(p0[arm]["tgt_probs_cal"]).all() and d == 0.0, f"Smoke fail {arch} {arm}: {d}"
        max_d = max(max_d, d)
    print(f"SMOKE_OK arch={arch} max_diff={max_d:.3e}", flush=True)


def run_train(project_root: Path, output_dir: Path, arch: str, seeds: list[int], device: torch.device, resume: bool):
    data = mt4.load_tv_data_with_4tasks(project_root)
    geo_map = load_all_geo(project_root, data["rows"])
    arch_dir = output_dir / arch
    arch_dir.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        sdir = arch_dir / f"seed{s}"
        sdir.mkdir(parents=True, exist_ok=True)
        for held in HELD_SOURCES:
            if resume and all((sdir / f"{held}__{arm}.npz").exists() for arm in ALL_ARMS):
                continue
            res = run_arch_seed_fold(project_root, data, geo_map, arch, s, held, device, smoke=False)
            for arm, r in res.items():
                atomic_savez(
                    sdir / f"{held}__{arm}.npz",
                    val_idx=r["val_idx"],
                    tgt_idx=r["tgt_idx"],
                    val_probs_cal=r["val_probs_cal"].astype(np.float64),
                    tgt_probs_cal=r["tgt_probs_cal"].astype(np.float64),
                    temperature=np.float32(r["temperature"]),
                    best_ep=np.int32(r["best_ep"]),
                )
        print(f"TRAIN_DONE arch={arch} seed={s}", flush=True)


def eval_block(y_c, g_c, ids_c, k_alarm, ens_map, per_seed_map, pairs, seeds):
    k_top5 = max(1, int(round(0.05 * len(y_c))))
    arms_out = {}
    for arm, ep in ens_map.items():
        p05 = (ep >= 0.5).astype(int)
        rank_e = np.lexsort((ids_c, -ep))
        s_aps = [float(average_precision_score(y_c, per_seed_map[arm][s])) for s in seeds]
        arms_out[arm] = dict(
            seed_ap=s_aps,
            mean_ap=float(np.mean(s_aps)),
            std_ap=float(np.std(s_aps, ddof=1)),
            ens_ap=float(average_precision_score(y_c, ep)),
            ens_auroc=float(roc_auc_score(y_c, ep)),
            ens_brier=float(brier_score_loss(y_c, ep)),
            ens_f1_05=float(f1_score(y_c, p05, zero_division=0)),
            ens_prec_05=float(precision_score(y_c, p05, zero_division=0)),
            ens_rec_05=float(recall_score(y_c, p05, zero_division=0)),
            ens_eq_tp=int(y_c[rank_e[:k_alarm]].sum()) if k_alarm > 0 else 0,
            ens_eq_tp_top5pct=int(y_c[rank_e[:k_top5]].sum()) if k_top5 > 0 else 0,
        )
    _, g_inv = np.unique(g_c, return_inverse=True)
    n_g = int(g_inv.max() + 1)
    mult = np.random.default_rng(20261123).multinomial(n_g, np.full(n_g, 1.0 / n_g), size=10000)
    arm_draws = {arm: vectorized_ap_bootstrap(y_c, ep, g_inv, mult) for arm, ep in ens_map.items()}
    contrasts = {}
    for new_arm, ref_arm in pairs:
        diff = arm_draws[new_arm] - arm_draws[ref_arm]
        dv = diff[np.isfinite(diff)]
        p_ap = min(1.0, float(2.0 * min((np.sum(dv <= 0.0) + 1) / (len(dv) + 1), (np.sum(dv >= 0.0) + 1) / (len(dv) + 1))))
        per_seed_d = [
            float(average_precision_score(y_c, per_seed_map[new_arm][s]) - average_precision_score(y_c, per_seed_map[ref_arm][s]))
            for s in seeds
        ]
        d_br, p_br = paired_brier_group_p(y_c, ens_map[new_arm], ens_map[ref_arm], g_inv)
        p_auc = delong_pvalue(y_c, ens_map[new_arm], ens_map[ref_arm])
        pn, pr = (ens_map[new_arm] >= 0.5).astype(int), (ens_map[ref_arm] >= 0.5).astype(int)
        contrasts[f"{new_arm}_minus_{ref_arm}"] = dict(
            delta_ap=float(arms_out[new_arm]["ens_ap"] - arms_out[ref_arm]["ens_ap"]),
            ci95=[float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))],
            p_ap_two_sided=p_ap,
            per_seed_delta_ap=per_seed_d,
            mean_seed_delta_ap=float(np.mean(per_seed_d)),
            positive_seeds=int(sum(x > 0 for x in per_seed_d)),
            n_seeds=len(seeds),
            delta_auroc=float(arms_out[new_arm]["ens_auroc"] - arms_out[ref_arm]["ens_auroc"]),
            p_auroc_delong=p_auc,
            delta_brier=d_br,
            p_brier_perm=p_br,
            delta_f1_05=float(f1_score(y_c, pn, zero_division=0) - f1_score(y_c, pr, zero_division=0)),
            p_f1_05=paired_f1_group_p(y_c, pn, pr, g_inv, mult),
            delta_eq_tp=int(arms_out[new_arm]["ens_eq_tp"] - arms_out[ref_arm]["ens_eq_tp"]),
        )
    return dict(n_records=int(len(y_c)), n_positive=int(y_c.sum()), n_groups=int(n_g), alarm_budget_K=int(k_alarm), arms=arms_out, contrasts=contrasts)


def run_summarize(project_root: Path, output_dir: Path, seeds: list[int]):
    data = mt4.load_tv_data_with_4tasks(project_root)
    pairs = [
        ("mt4_concat_riem40_s20", "mt4_s1_base"),
        ("mt4_concat_riem40_s20", "mt4_s2_global_only"),
        ("mt4_concat_riem40_s20", "mt4_concat_euc40_s20"),
        ("mt4_concat_corr40_lsm", "mt4_s1_base"),
        ("mt4_concat_corr40_lsm", "mt4_s2_global_only"),
        ("mt4_concat_corr40_lsm", "mt4_concat_euc40_low"),
        ("mt4_concat_airm_nopt", "mt4_s1_base"),
        ("mt4_concat_airm_nopt", "mt4_s2_global_only"),
        ("mt4_concat_airm_nopt", "mt4_concat_euc_lowrank"),
        ("mt4_concat_riem60", "mt4_s1_base"),
        ("mt4_concat_riem60", "mt4_s2_global_only"),
        ("mt4_concat_riem60", "mt4_concat_euc60"),
        ("mt4_concat_riem_combo", "mt4_s1_base"),
        ("mt4_concat_riem_combo", "mt4_s2_global_only"),
        ("mt4_concat_riem_combo", "mt4_concat_euc_combo"),
        ("mt4_dmlp_airm_nopt", "mt4_s1_base"),
        ("mt4_dmlp_airm_nopt", "mt4_dmlp_euc_lowrank"),
        ("mt4_dmlp_riem_combo", "mt4_s1_base"),
        ("mt4_dmlp_riem_combo", "mt4_dmlp_euc_combo"),
    ]

    all_v, all_t, arch_sum = {}, {}, {}
    for arch in ("bigru", "inception1d"):
        pv, pt = {}, {}
        for s in seeds:
            for held in HELD_SOURCES:
                for arm in ALL_ARMS:
                    z = np.load(output_dir / arch / f"seed{s}" / f"{held}__{arm}.npz")
                    pv[(s, held, arm)] = (z["val_idx"].astype(np.int64), z["val_probs_cal"].astype(np.float64))
                    pt[(s, held, arm)] = (z["tgt_idx"].astype(np.int64), z["tgt_probs_cal"].astype(np.float64))
        all_v[arch], all_t[arch] = pv, pt

        res = {}
        py, pg, pids, pk = [], [], [], 0
        pens = {a: [] for a in ALL_ARMS}
        pseed = {a: {s: [] for s in seeds} for a in ALL_ARMS}
        for cname, held, site_key in COHORTS:
            val_idx, _ = pv[(seeds[0], held, "mt4_s1_base")]
            tgt_idx, _ = pt[(seeds[0], held, "mt4_s1_base")]
            sub = data["site"][tgt_idx] == site_key
            y_c = data["y"][tgt_idx][sub]
            g_c = np.array([f"{cname}::{x}" for x in data["groups"][tgt_idx][sub]])
            ids_c = data["rows"][tgt_idx][sub]
            thr = threshold_at_sp95(data["y"][val_idx], np.mean([pv[(s, held, "mt4_s1_base")][1] for s in seeds], axis=0))
            k_c = int(np.sum(np.mean([pt[(s, held, "mt4_s1_base")][1][sub] for s in seeds], axis=0) >= thr))
            ens_map, per_seed_map = {}, {a: {} for a in ALL_ARMS}
            for a in ALL_ARMS:
                for s in seeds:
                    per_seed_map[a][s] = pt[(s, held, a)][1][sub]
                ens_map[a] = np.mean([per_seed_map[a][s] for s in seeds], axis=0)
            res[cname] = eval_block(y_c, g_c, ids_c, k_c, ens_map, per_seed_map, pairs, seeds)
            if cname != "cpsc_supplemental":
                py.append(y_c); pg.append(g_c); pids.append(ids_c); pk += k_c
                for a in ALL_ARMS:
                    pens[a].append(ens_map[a])
                    for s in seeds:
                        pseed[a][s].append(per_seed_map[a][s])
        res["pooled_3main"] = eval_block(
            np.concatenate(py), np.concatenate(pg), np.concatenate(pids), pk,
            {a: np.concatenate(pens[a]) for a in ALL_ARMS},
            {a: {s: np.concatenate(pseed[a][s]) for s in seeds} for a in ALL_ARMS},
            pairs, seeds,
        )
        arch_sum[arch] = res
        p3 = res["pooled_3main"]["arms"]
        print(
            f"[{arch:11s}] s1={p3['mt4_s1_base']['ens_ap']:.4f} glob={p3['mt4_s2_global_only']['ens_ap']:.4f} "
            f"| r40={p3['mt4_concat_riem40_s20']['ens_ap']:.4f} (e40={p3['mt4_concat_euc40_s20']['ens_ap']:.4f}) "
            f"| lsm={p3['mt4_concat_corr40_lsm']['ens_ap']:.4f} "
            f"| r60={p3['mt4_concat_riem60']['ens_ap']:.4f} (e60={p3['mt4_concat_euc60']['ens_ap']:.4f}) "
            f"| rcomb={p3['mt4_concat_riem_combo']['ens_ap']:.4f} "
            f"| dmlp_airm={p3['mt4_dmlp_airm_nopt']['ens_ap']:.4f} (euc={p3['mt4_dmlp_euc_lowrank']['ens_ap']:.4f})",
            flush=True,
        )

    # Cross-family Inc + BiGRU
    cf_res = {}
    py, pg, pids, pk = [], [], [], 0
    pens = {a: [] for a in ALL_ARMS}
    pseed = {a: {s: [] for s in seeds} for a in ALL_ARMS}
    for cname, held, site_key in COHORTS:
        val_idx, _ = all_v["bigru"][(seeds[0], held, "mt4_s1_base")]
        tgt_idx, _ = all_t["bigru"][(seeds[0], held, "mt4_s1_base")]
        sub = data["site"][tgt_idx] == site_key
        y_c = data["y"][tgt_idx][sub]
        g_c = np.array([f"{cname}::{x}" for x in data["groups"][tgt_idx][sub]])
        ids_c = data["rows"][tgt_idx][sub]
        vb = np.mean([0.5 * (all_v["bigru"][(s, held, "mt4_s1_base")][1] + all_v["inception1d"][(s, held, "mt4_s1_base")][1]) for s in seeds], axis=0)
        tb = np.mean([0.5 * (all_t["bigru"][(s, held, "mt4_s1_base")][1][sub] + all_t["inception1d"][(s, held, "mt4_s1_base")][1][sub]) for s in seeds], axis=0)
        k_c = int(np.sum(tb >= threshold_at_sp95(data["y"][val_idx], vb)))
        ens_map, per_seed_map = {}, {a: {} for a in ALL_ARMS}
        for a in ALL_ARMS:
            for s in seeds:
                per_seed_map[a][s] = 0.5 * (all_t["bigru"][(s, held, a)][1][sub] + all_t["inception1d"][(s, held, a)][1][sub])
            ens_map[a] = np.mean([per_seed_map[a][s] for s in seeds], axis=0)
        cf_res[cname] = eval_block(y_c, g_c, ids_c, k_c, ens_map, per_seed_map, pairs, seeds)
        if cname != "cpsc_supplemental":
            py.append(y_c); pg.append(g_c); pids.append(ids_c); pk += k_c
            for a in ALL_ARMS:
                pens[a].append(ens_map[a])
                for s in seeds:
                    pseed[a][s].append(per_seed_map[a][s])
    cf_res["pooled_3main"] = eval_block(
        np.concatenate(py), np.concatenate(pg), np.concatenate(pids), pk,
        {a: np.concatenate(pens[a]) for a in ALL_ARMS},
        {a: {s: np.concatenate(pseed[a][s]) for s in seeds} for a in ALL_ARMS},
        pairs, seeds,
    )
    p3c = cf_res["pooled_3main"]["arms"]
    print(
        f"[Inc+BiGRU  ] s1={p3c['mt4_s1_base']['ens_ap']:.4f} glob={p3c['mt4_s2_global_only']['ens_ap']:.4f} "
        f"| r40={p3c['mt4_concat_riem40_s20']['ens_ap']:.4f} (e40={p3c['mt4_concat_euc40_s20']['ens_ap']:.4f}) "
        f"| lsm={p3c['mt4_concat_corr40_lsm']['ens_ap']:.4f} "
        f"| r60={p3c['mt4_concat_riem60']['ens_ap']:.4f} (e60={p3c['mt4_concat_euc60']['ens_ap']:.4f}) "
        f"| rcomb={p3c['mt4_concat_riem_combo']['ens_ap']:.4f} "
        f"| dmlp_airm={p3c['mt4_dmlp_airm_nopt']['ens_ap']:.4f} (euc={p3c['mt4_dmlp_euc_lowrank']['ens_ap']:.4f})",
        flush=True,
    )

    summary = dict(
        batch_id="20261124-mt4-stage2-riemann-concat-and-mlp-6seed",
        seeds=seeds,
        script_sha256=sha256_file(Path(__file__).resolve()),
        architectures=arch_sum,
        cross_family_inc_bigru=cf_res,
    )
    out_json = output_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED_SUMMARY={out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "train", "summarize"), required=True)
    p.add_argument("--arch", choices=("inception1d", "bigru"), default="bigru")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105, 106])
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "smoke":
        run_smoke(args.project_root, args.arch, args.seed, device)
    elif args.mode == "train":
        run_train(args.project_root, args.output_dir, args.arch, args.seeds, device, args.resume)
    elif args.mode == "summarize":
        run_summarize(args.project_root, args.output_dir, args.seeds)


if __name__ == "__main__":
    main()
