"""Batch 20261124-decoupled-calibrated-riemann-fusion-6seed.

Decoupled calibrated linear Riemannian manifold expert fusion across all 5 cached
deep architecture families (Inception1D, BiGRU, 1D-ResNet, ConvTran, Mamba1D),
6 deterministic seeds (101-106), strictly on frozen dev T/V (never reading E or Georgia).
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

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
from sklearn.preprocessing import StandardScaler

import phcm_and_dipole_crosscov_6seed_20261124 as phcm
from beat_riemann_gated_dl_20261123 import set_deterministic, threshold_at_sp95
from dual_stream_beat_riemann_dl_20261123 import vectorized_ap_bootstrap
from two_stage_beat_riemann_dl_20261123 import fit_temperature, sigmoid_np
from riem_v2_dualpath_upgrade_20261123 import (
    delong_pvalue,
    paired_brier_group_p,
    paired_f1_group_p,
)

HELD_SOURCES = ("PTB-XL", "Chapman-Ningbo", "CPSC")
COHORTS = (
    ("ptb_xl", "PTB-XL", "ptb_xl"),
    ("chapman_ningbo", "Chapman-Ningbo", "chapman_ningbo"),
    ("cpsc_public", "CPSC", "cpsc_public"),
    ("cpsc_supplemental", "CPSC", "cpsc_supplemental"),
)
ARCHS = ("inception1d", "bigru", "resnet1d", "convtran", "mamba1d")
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
W_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)

GEO_SPECS = {
    "euc_full40_s20": ("shrink", ["euc_full40_s20"]),
    "riem_full40_s20": ("shrink", ["riem_full40_s20"]),
    "corr40_euc_low": ("phcm", ["corr40_euc_low"]),
    "corr40_le_low": ("phcm", ["corr40_le_low"]),
    "corr40_phcm_sym": ("phcm", ["corr40_phcm_sym"]),
    "corr40_lsm": ("phcm", ["corr40_lsm"]),
    "lowrank_euc_crosscov": ("phcm", ["lowrank_euc_crosscov"]),
    "lowrank_airm_no_pt": ("phcm", ["lowrank_airm_no_pt"]),
    "lowrank_airm_crosscov_r3": ("phcm", ["lowrank_airm_crosscov_r3"]),
    "gl8_tpca_airm_r3": ("phcm", ["gl8_tpca_airm_r3"]),
    "euc_combo": ("phcm", ["lowrank_euc_crosscov", "corr40_euc_low"]),
    "riem_combo": ("phcm", ["lowrank_airm_no_pt", "corr40_lsm"]),
}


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


def logit_np(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def load_geo_features(project_root: Path):
    phcm_z = np.load(project_root / ".scratch/20261124-phcm-and-dipole-crosscov-6seed/features.npz")
    shrink_z = np.load(project_root / ".scratch/20261123-riem-component-shrinkage-6seed/feat_cache_shrinkage.npz")
    val_rows = phcm_z["val_rows"].astype(np.int64)
    all_rows = phcm_z["rows"].astype(np.int64)

    feats_clean = {}
    feats_gain_v = {}
    feats_affine_v = {}
    for name, (src_type, keys) in GEO_SPECS.items():
        if src_type == "shrink":
            feats_clean[name] = np.concatenate([shrink_z[k].astype(np.float64) for k in keys], axis=1)
        else:
            feats_clean[name] = np.concatenate([phcm_z[f"clean__{k}"].astype(np.float64) for k in keys], axis=1)
            feats_gain_v[name] = np.concatenate([phcm_z[f"gain__{k}"].astype(np.float64) for k in keys], axis=1)
            feats_affine_v[name] = np.concatenate([phcm_z[f"affine__{k}"].astype(np.float64) for k in keys], axis=1)
    return feats_clean, feats_gain_v, feats_affine_v, all_rows, val_rows


def load_stage1_logits(project_root: Path, arch: str, seed: int, held: str) -> np.ndarray:
    if arch == "inception1d":
        p = project_root / f".scratch/20261123-riem-component-shrinkage-6seed/formal/frozen_s1/s1_seed{seed}_{held}.npz"
    elif arch == "resnet1d":
        p = project_root / f".scratch/20261123-resnet1d-cross-backbone-6seed/formal/frozen_s1_resnet/s1_resnet_seed{seed}_{held}.npz"
    else:
        p = project_root / f".scratch/20261124-multi-family-baselines-6seed/formal/frozen_s1_{arch}/s1_{arch}_seed{seed}_{held}.npz"
    return np.load(p)["z_base_all"].astype(np.float64)


def load_legacy_mlp_preds(project_root: Path, arch: str, seed: int, held: str):
    if arch == "inception1d":
        p = project_root / f".scratch/20261123-riem-component-shrinkage-6seed/formal/seed{seed}/{held}__riem_full40_s20.npz"
    elif arch == "resnet1d":
        p = project_root / f".scratch/20261123-resnet1d-cross-backbone-6seed/formal/seed{seed}/{held}__riem_morph40_only.npz"
    else:
        p = project_root / f".scratch/20261124-multi-family-baselines-6seed/formal/seed{seed}/{held}__{arch}__riem_morph40_only.npz"
    z = np.load(p)
    return z["val_idx"].astype(np.int64), z["val_probs_cal"].astype(np.float64), z["tgt_idx"].astype(np.int64), z["tgt_probs_cal"].astype(np.float64)


def fit_linear_geo_expert(x_all, data, held, x_pert_v=None, val_row_to_vpos=None):
    fit_idx = np.flatnonzero((data["source"] != held) & (data["role"] == "T"))
    val_idx = np.flatnonzero((data["source"] != held) & (data["role"] == "V"))
    tgt_idx = np.flatnonzero((data["source"] == held) & (data["role"] == "V"))
    y_fit, y_val = data["y"][fit_idx], data["y"][val_idx]
    val_src = data["source"][val_idx]
    val_sources = np.unique(val_src)

    scaler = StandardScaler()
    xf = scaler.fit_transform(x_all[fit_idx])
    xv = scaler.transform(x_all[val_idx])
    xt = scaler.transform(x_all[tgt_idx])

    best_ap, best_c, best_clf, best_vz = -np.inf, None, None, None
    for c_val in C_GRID:
        clf = LogisticRegression(C=c_val, penalty="l2", solver="lbfgs", max_iter=1000, random_state=20261124)
        clf.fit(xf, y_fit)
        vz = clf.decision_function(xv).astype(np.float64)
        m_ap = macro_val_ap(y_val, val_src, val_sources, vz)
        if m_ap > best_ap:
            best_ap, best_c, best_clf, best_vz = m_ap, c_val, clf, vz

    tz = best_clf.decision_function(xt).astype(np.float64)
    temp = fit_temperature(best_vz, y_val)
    out = dict(
        fit_idx=fit_idx,
        val_idx=val_idx,
        tgt_idx=tgt_idx,
        best_c=float(best_c),
        best_val_ap=float(best_ap),
        temperature=float(temp),
        val_z=best_vz,
        tgt_z=tz,
        val_z_cal=best_vz / temp,
        tgt_z_cal=tz / temp,
        val_p=sigmoid_np(best_vz / temp),
        tgt_p=sigmoid_np(tz / temp),
    )
    if x_pert_v is not None and val_row_to_vpos is not None:
        tgt_vpos = np.array([val_row_to_vpos[int(r)] for r in data["rows"][tgt_idx]], dtype=np.int64)
        xt_p = scaler.transform(x_pert_v[tgt_vpos])
        tz_p = best_clf.decision_function(xt_p).astype(np.float64)
        out["tgt_z_pert"] = tz_p
        out["tgt_z_cal_pert"] = tz_p / temp
        out["tgt_p_pert"] = sigmoid_np(tz_p / temp)
    return out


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


def fit_mlp_geo_expert(x_all, data, held, seed: int):
    fit_idx = np.flatnonzero((data["source"] != held) & (data["role"] == "T"))
    val_idx = np.flatnonzero((data["source"] != held) & (data["role"] == "V"))
    tgt_idx = np.flatnonzero((data["source"] == held) & (data["role"] == "V"))
    y_fit, y_val = data["y"][fit_idx], data["y"][val_idx]
    val_src = data["source"][val_idx]
    val_sources = np.unique(val_src)

    scaler = StandardScaler()
    xf = torch.as_tensor(scaler.fit_transform(x_all[fit_idx]).astype(np.float32))
    xv = torch.as_tensor(scaler.transform(x_all[val_idx]).astype(np.float32))
    xt = torch.as_tensor(scaler.transform(x_all[tgt_idx]).astype(np.float32))
    yf = torch.as_tensor(y_fit.astype(np.float32))

    set_deterministic(seed + 50000)
    model = GeoOnlyMLP(xf.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    rng = np.random.default_rng(seed + 50700)

    best_ap, best_ep, best_state = -np.inf, 0, None
    n_fit = len(fit_idx)
    for ep in range(1, 61):
        model.train()
        perm = rng.permutation(n_fit)
        for i in range(0, n_fit, 64):
            b = perm[i : i + 64]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xf[b]), yf[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            vz = model(xv).numpy().astype(np.float64)
        m_ap = macro_val_ap(y_val, val_src, val_sources, vz)
        if m_ap > best_ap:
            best_ap, best_ep = m_ap, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep >= 5 and (ep - best_ep) >= 10:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        vz = model(xv).numpy().astype(np.float64)
        tz = model(xt).numpy().astype(np.float64)
    temp = fit_temperature(vz, y_val)
    return dict(
        val_idx=val_idx,
        tgt_idx=tgt_idx,
        temperature=float(temp),
        val_z_cal=vz / temp,
        tgt_z_cal=tz / temp,
        val_p=sigmoid_np(vz / temp),
        tgt_p=sigmoid_np(tz / temp),
        best_ep=int(best_ep),
    )


def tune_convex_fusion(v_p1, t_p1, v_p2, t_p2, y_val, val_src, val_sources, mode="prob"):
    best_ap, best_w, best_vp, best_tp = -np.inf, 0.0, None, None
    for w in W_GRID:
        if mode == "prob":
            vp = (1.0 - w) * v_p1 + w * v_p2
            tp = (1.0 - w) * t_p1 + w * t_p2
        else:
            vz = (1.0 - w) * v_p1 + w * v_p2
            tz = (1.0 - w) * t_p1 + w * t_p2
            vp = sigmoid_np(vz)
            tp = sigmoid_np(tz)
        m_ap = macro_val_ap(y_val, val_src, val_sources, vp)
        if m_ap > best_ap:
            best_ap, best_w, best_vp, best_tp = m_ap, w, vp, tp
    return float(best_w), best_vp, best_tp, float(best_ap)


def compute_metrics_and_contrasts(y_c, g_c, ids_c, k_alarm, ens_map, per_seed_map, pairs, seeds):
    k_top5 = max(1, int(round(0.05 * len(y_c))))
    arms_out = {}
    for arm, ep in ens_map.items():
        p05 = (ep >= 0.5).astype(int)
        rank_e = np.lexsort((ids_c, -ep))
        entry = dict(
            ens_ap=float(average_precision_score(y_c, ep)),
            ens_auroc=float(roc_auc_score(y_c, ep)),
            ens_brier=float(brier_score_loss(y_c, ep)),
            ens_f1_05=float(f1_score(y_c, p05, zero_division=0)),
            ens_prec_05=float(precision_score(y_c, p05, zero_division=0)),
            ens_rec_05=float(recall_score(y_c, p05, zero_division=0)),
            ens_eq_tp=int(y_c[rank_e[:k_alarm]].sum()) if k_alarm > 0 else 0,
            ens_eq_tp_top5pct=int(y_c[rank_e[:k_top5]].sum()) if k_top5 > 0 else 0,
        )
        if per_seed_map is not None and arm in per_seed_map:
            s_aps = [float(average_precision_score(y_c, per_seed_map[arm][s])) for s in seeds]
            entry["seed_ap"] = s_aps
            entry["mean_ap"] = float(np.mean(s_aps))
            entry["std_ap"] = float(np.std(s_aps, ddof=1)) if len(s_aps) > 1 else 0.0
        arms_out[arm] = entry

    _, g_inv = np.unique(g_c, return_inverse=True)
    n_g = int(g_inv.max() + 1)
    mult = np.random.default_rng(20261123).multinomial(n_g, np.full(n_g, 1.0 / n_g), size=10000)
    arm_draws = {arm: vectorized_ap_bootstrap(y_c, ep, g_inv, mult) for arm, ep in ens_map.items()}
    contrasts = {}
    for new_arm, ref_arm in pairs:
        if new_arm not in ens_map or ref_arm not in ens_map:
            continue
        diff = arm_draws[new_arm] - arm_draws[ref_arm]
        dv = diff[np.isfinite(diff)]
        p_ap = min(1.0, float(2.0 * min((np.sum(dv <= 0.0) + 1) / (len(dv) + 1), (np.sum(dv >= 0.0) + 1) / (len(dv) + 1))))
        d_br, p_br = paired_brier_group_p(y_c, ens_map[new_arm], ens_map[ref_arm], g_inv)
        p_auc = delong_pvalue(y_c, ens_map[new_arm], ens_map[ref_arm])
        pn, pr = (ens_map[new_arm] >= 0.5).astype(int), (ens_map[ref_arm] >= 0.5).astype(int)
        c_entry = dict(
            delta_ap=float(arms_out[new_arm]["ens_ap"] - arms_out[ref_arm]["ens_ap"]),
            ci95=[float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))],
            p_ap_two_sided=p_ap,
            delta_auroc=float(arms_out[new_arm]["ens_auroc"] - arms_out[ref_arm]["ens_auroc"]),
            p_auroc_delong=p_auc,
            delta_brier=d_br,
            p_brier_perm=p_br,
            delta_f1_05=float(f1_score(y_c, pn, zero_division=0) - f1_score(y_c, pr, zero_division=0)),
            p_f1_05=paired_f1_group_p(y_c, pn, pr, g_inv, mult),
            delta_eq_tp=int(arms_out[new_arm]["ens_eq_tp"] - arms_out[ref_arm]["ens_eq_tp"]),
        )
        if per_seed_map is not None and new_arm in per_seed_map and ref_arm in per_seed_map:
            per_seed_d = [
                float(average_precision_score(y_c, per_seed_map[new_arm][s]) - average_precision_score(y_c, per_seed_map[ref_arm][s]))
                for s in seeds
            ]
            c_entry["per_seed_delta_ap"] = per_seed_d
            c_entry["mean_seed_delta_ap"] = float(np.mean(per_seed_d))
            c_entry["positive_seeds"] = int(sum(x > 0 for x in per_seed_d))
            c_entry["n_seeds"] = len(seeds)
        contrasts[f"{new_arm}_minus_{ref_arm}"] = c_entry

    return dict(
        n_records=int(len(y_c)),
        n_positive=int(y_c.sum()),
        n_groups=int(n_g),
        alarm_budget_K=int(k_alarm),
        alarm_budget_K_top5pct=int(k_top5),
        arms=arms_out,
        contrasts=contrasts,
    )


def run_all(project_root: Path, output_dir: Path, seeds: list[int], smoke: bool = False):
    output_dir.mkdir(parents=True, exist_ok=True)
    data = phcm.load_data(project_root)
    feats_clean, feats_gain_v, feats_affine_v, all_rows, val_rows = load_geo_features(project_root)
    assert np.array_equal(data["rows"], all_rows), "Row alignment mismatch between load_data and features.npz!"
    val_row_to_vpos = {int(r): idx for idx, r in enumerate(val_rows)}

    # -------------------- PART A: Pure Geometry-Only LOSO --------------------
    print("[Part A] Fitting pure linear geometry experts & MLP negative control...", flush=True)
    geo_experts = {}
    geo_experts_gain = {}
    geo_experts_affine = {}
    for gname in GEO_SPECS:
        geo_experts[gname] = {}
        geo_experts_gain[gname] = {}
        geo_experts_affine[gname] = {}
        for held in HELD_SOURCES:
            res = fit_linear_geo_expert(feats_clean[gname], data, held)
            geo_experts[gname][held] = res
            if gname in feats_gain_v:
                geo_experts_gain[gname][held] = fit_linear_geo_expert(
                    feats_clean[gname], data, held, x_pert_v=feats_gain_v[gname], val_row_to_vpos=val_row_to_vpos
                )
                geo_experts_affine[gname][held] = fit_linear_geo_expert(
                    feats_clean[gname], data, held, x_pert_v=feats_affine_v[gname], val_row_to_vpos=val_row_to_vpos
                )

    # MLP negative control on lowrank_airm_no_pt (6 seeds)
    mlp_geo = {s: {} for s in seeds}
    for s in seeds:
        for held in HELD_SOURCES:
            mlp_geo[s][held] = fit_mlp_geo_expert(feats_clean["lowrank_airm_no_pt"], data, held, seed=s)

    if smoke:
        # Determinism check: re-run one linear expert and one MLP expert and confirm exact 0.0 diff
        r1 = fit_linear_geo_expert(feats_clean["riem_combo"], data, "PTB-XL")
        r2 = fit_linear_geo_expert(feats_clean["riem_combo"], data, "PTB-XL")
        m1 = fit_mlp_geo_expert(feats_clean["lowrank_airm_no_pt"], data, "PTB-XL", seed=seeds[0])
        m2 = fit_mlp_geo_expert(feats_clean["lowrank_airm_no_pt"], data, "PTB-XL", seed=seeds[0])
        d_lin = float(np.max(np.abs(r1["tgt_p"] - r2["tgt_p"])))
        d_mlp = float(np.max(np.abs(m1["tgt_p"] - m2["tgt_p"])))
        assert d_lin == 0.0 and d_mlp == 0.0
        print(f"SMOKE_OK linear_diff={d_lin:.3e} mlp_diff={d_mlp:.3e}", flush=True)
        return

    part_a_pairs = [
        ("riem_full40_s20", "euc_full40_s20"),
        ("corr40_le_low", "corr40_euc_low"),
        ("corr40_phcm_sym", "corr40_euc_low"),
        ("corr40_lsm", "corr40_euc_low"),
        ("lowrank_airm_no_pt", "lowrank_euc_crosscov"),
        ("lowrank_airm_crosscov_r3", "lowrank_euc_crosscov"),
        ("gl8_tpca_airm_r3", "lowrank_euc_crosscov"),
        ("riem_combo", "euc_combo"),
        ("lowrank_airm_no_pt", "mlp_lowrank_airm_no_pt"),
        ("riem_combo", "riem_full40_s20"),
    ]
    part_a_summary = {}
    pool_y, pool_g, pool_ids = [], [], []
    pool_ens_a = {k: [] for k in list(GEO_SPECS.keys()) + ["mlp_lowrank_airm_no_pt"]}
    pool_k_a = 0
    for cname, held, site_key in COHORTS:
        tgt_idx = geo_experts["riem_combo"][held]["tgt_idx"]
        val_idx = geo_experts["riem_combo"][held]["val_idx"]
        sub = data["site"][tgt_idx] == site_key
        y_c = data["y"][tgt_idx][sub]
        g_c = np.array([f"{cname}::{x}" for x in data["groups"][tgt_idx][sub]])
        ids_c = data["rows"][tgt_idx][sub]
        thr = threshold_at_sp95(data["y"][val_idx], geo_experts["euc_combo"][held]["val_p"])
        k_c = int(np.sum(geo_experts["euc_combo"][held]["tgt_p"][sub] >= thr))
        ens_map = {g: geo_experts[g][held]["tgt_p"][sub] for g in GEO_SPECS}
        ens_map["mlp_lowrank_airm_no_pt"] = np.mean([mlp_geo[s][held]["tgt_p"][sub] for s in seeds], axis=0)
        part_a_summary[cname] = compute_metrics_and_contrasts(y_c, g_c, ids_c, k_c, ens_map, None, part_a_pairs, seeds)
        if cname != "cpsc_supplemental":
            pool_y.append(y_c); pool_g.append(g_c); pool_ids.append(ids_c); pool_k_a += k_c
            for k in pool_ens_a:
                pool_ens_a[k].append(ens_map[k])
    part_a_summary["pooled_3main"] = compute_metrics_and_contrasts(
        np.concatenate(pool_y), np.concatenate(pool_g), np.concatenate(pool_ids), pool_k_a,
        {k: np.concatenate(v) for k, v in pool_ens_a.items()}, None, part_a_pairs, seeds,
    )
    print(
        f"[Part A pooled_3main] euc_lowrank={part_a_summary['pooled_3main']['arms']['lowrank_euc_crosscov']['ens_ap']:.4f} "
        f"| airm_no_pt={part_a_summary['pooled_3main']['arms']['lowrank_airm_no_pt']['ens_ap']:.4f} "
        f"| mlp_airm={part_a_summary['pooled_3main']['arms']['mlp_lowrank_airm_no_pt']['ens_ap']:.4f} "
        f"| euc_combo={part_a_summary['pooled_3main']['arms']['euc_combo']['ens_ap']:.4f} "
        f"| riem_combo={part_a_summary['pooled_3main']['arms']['riem_combo']['ens_ap']:.4f}",
        flush=True,
    )

    # -------------------- PART B: All 5 Deep Families × 6 Seeds --------------------
    print("[Part B] Evaluating decoupled calibrated fusion across 5 deep families × 6 seeds...", flush=True)
    fused_geo_arms = [
        ("decoupled_euc_lowrank", "lowrank_euc_crosscov"),
        ("decoupled_airm_no_pt", "lowrank_airm_no_pt"),
        ("decoupled_airm_r3", "lowrank_airm_crosscov_r3"),
        ("decoupled_gl8_tpca", "gl8_tpca_airm_r3"),
        ("decoupled_euc_corr", "corr40_euc_low"),
        ("decoupled_lsm", "corr40_lsm"),
        ("decoupled_phcm", "corr40_phcm_sym"),
        ("decoupled_euc_combo", "euc_combo"),
        ("decoupled_riem_combo", "riem_combo"),
    ]
    part_b_arms = (
        ["stage1_base", "legacy_mlp_riem40", "decoupled_shuffle_riem", "decoupled_mlp_airm_no_pt"]
        + [a for a, _ in fused_geo_arms]
        + ["decoupled_euc_combo_logit", "decoupled_riem_combo_logit"]
    )
    part_b_pairs = [
        ("decoupled_riem_combo", "decoupled_euc_combo"),
        ("decoupled_riem_combo", "stage1_base"),
        ("decoupled_riem_combo", "legacy_mlp_riem40"),
        ("decoupled_riem_combo", "decoupled_shuffle_riem"),
        ("decoupled_airm_no_pt", "decoupled_euc_lowrank"),
        ("decoupled_airm_no_pt", "decoupled_mlp_airm_no_pt"),
        ("decoupled_airm_no_pt", "stage1_base"),
        ("decoupled_airm_no_pt", "legacy_mlp_riem40"),
        ("decoupled_airm_r3", "decoupled_euc_lowrank"),
        ("decoupled_gl8_tpca", "decoupled_euc_lowrank"),
        ("decoupled_lsm", "decoupled_euc_corr"),
        ("decoupled_phcm", "decoupled_euc_corr"),
        ("decoupled_riem_combo_logit", "decoupled_euc_combo_logit"),
        ("decoupled_riem_combo", "decoupled_riem_combo_logit"),
    ]

    part_b_summary = {}
    tuned_weights_log = {}
    arch_cached_s1 = {}  # arch -> (seed, held) -> (val_p, tgt_p, val_z_cal, tgt_z_cal)
    arch_cached_arm_preds = {}  # (arch, arm, seed, held) -> tgt_p

    for arch in ARCHS:
        tuned_weights_log[arch] = {}
        arch_cached_s1[arch] = {}
        preds_val = {}
        preds_tgt = {}

        for s in seeds:
            for held in HELD_SOURCES:
                val_idx = geo_experts["riem_combo"][held]["val_idx"]
                tgt_idx = geo_experts["riem_combo"][held]["tgt_idx"]
                y_val = data["y"][val_idx]
                val_src = data["source"][val_idx]
                val_sources = np.unique(val_src)

                z_all = load_stage1_logits(project_root, arch, s, held)
                vz_s1, tz_s1 = z_all[val_idx], z_all[tgt_idx]
                t_s1 = fit_temperature(vz_s1, y_val)
                vp_s1, tp_s1 = sigmoid_np(vz_s1 / t_s1), sigmoid_np(tz_s1 / t_s1)
                vz_s1_cal, tz_s1_cal = vz_s1 / t_s1, tz_s1 / t_s1
                arch_cached_s1[arch][(s, held)] = (vp_s1, tp_s1, vz_s1_cal, tz_s1_cal)

                preds_val[(s, held, "stage1_base")] = vp_s1
                preds_tgt[(s, held, "stage1_base")] = tp_s1

                l_vidx, l_vp, l_tidx, l_tp = load_legacy_mlp_preds(project_root, arch, s, held)
                assert np.array_equal(l_vidx, val_idx) and np.array_equal(l_tidx, tgt_idx)
                preds_val[(s, held, "legacy_mlp_riem40")] = l_vp
                preds_tgt[(s, held, "legacy_mlp_riem40")] = l_tp

                # Decoupled linear geometry experts (prob convex fusion, primary)
                for arm_name, gname in fused_geo_arms:
                    ge = geo_experts[gname][held]
                    w_opt, vp_f, tp_f, _ = tune_convex_fusion(
                        vp_s1, tp_s1, ge["val_p"], ge["tgt_p"], y_val, val_src, val_sources, mode="prob"
                    )
                    preds_val[(s, held, arm_name)] = vp_f
                    preds_tgt[(s, held, arm_name)] = tp_f
                    tuned_weights_log[arch].setdefault(arm_name, []).append(w_opt)
                    arch_cached_arm_preds[(arch, arm_name, s, held)] = (vp_f, tp_f, w_opt)

                # Diagnostic calibrated logit fusion for euc_combo vs riem_combo
                for arm_name, gname in (("decoupled_euc_combo_logit", "euc_combo"), ("decoupled_riem_combo_logit", "riem_combo")):
                    ge = geo_experts[gname][held]
                    w_opt, vp_f, tp_f, _ = tune_convex_fusion(
                        vz_s1_cal, tz_s1_cal, ge["val_z_cal"], ge["tgt_z_cal"], y_val, val_src, val_sources, mode="logit"
                    )
                    preds_val[(s, held, arm_name)] = vp_f
                    preds_tgt[(s, held, arm_name)] = tp_f
                    tuned_weights_log[arch].setdefault(arm_name, []).append(w_opt)

                # Negative control 1: Shuffled riem_combo within each site (using same tuned w as riem_combo)
                ge_r = geo_experts["riem_combo"][held]
                _, _, w_riem = arch_cached_arm_preds[(arch, "decoupled_riem_combo", s, held)]
                rng_sh = np.random.default_rng(20261124 + s * 31 + HELD_SOURCES.index(held) * 7)
                tp_sh = ge_r["tgt_p"].copy()
                for site_u in np.unique(data["site"][tgt_idx]):
                    m_s = np.flatnonzero(data["site"][tgt_idx] == site_u)
                    tp_sh[m_s] = tp_sh[rng_sh.permutation(m_s)]
                vp_sh = ge_r["val_p"].copy()
                for site_u in np.unique(data["site"][val_idx]):
                    m_s = np.flatnonzero(data["site"][val_idx] == site_u)
                    vp_sh[m_s] = vp_sh[rng_sh.permutation(m_s)]
                preds_val[(s, held, "decoupled_shuffle_riem")] = (1.0 - w_riem) * vp_s1 + w_riem * vp_sh
                preds_tgt[(s, held, "decoupled_shuffle_riem")] = (1.0 - w_riem) * tp_s1 + w_riem * tp_sh

                # Negative control 2: Decoupled MLP geometry expert on lowrank_airm_no_pt
                mg = mlp_geo[s][held]
                w_m, vp_m, tp_m, _ = tune_convex_fusion(
                    vp_s1, tp_s1, mg["val_p"], mg["tgt_p"], y_val, val_src, val_sources, mode="prob"
                )
                preds_val[(s, held, "decoupled_mlp_airm_no_pt")] = vp_m
                preds_tgt[(s, held, "decoupled_mlp_airm_no_pt")] = tp_m
                tuned_weights_log[arch].setdefault("decoupled_mlp_airm_no_pt", []).append(w_m)

        # Evaluate per cohort + pooled_3main for this architecture
        arch_res = {}
        p_y, p_g, p_ids = [], [], []
        p_ens = {arm: [] for arm in part_b_arms}
        p_seed = {arm: {s: [] for s in seeds} for arm in part_b_arms}
        p_k = 0
        for cname, held, site_key in COHORTS:
            tgt_idx = geo_experts["riem_combo"][held]["tgt_idx"]
            val_idx = geo_experts["riem_combo"][held]["val_idx"]
            sub = data["site"][tgt_idx] == site_key
            y_c = data["y"][tgt_idx][sub]
            g_c = np.array([f"{cname}::{x}" for x in data["groups"][tgt_idx][sub]])
            ids_c = data["rows"][tgt_idx][sub]
            y_val = data["y"][val_idx]
            thr = threshold_at_sp95(y_val, np.mean([preds_val[(s, held, "stage1_base")] for s in seeds], axis=0))
            k_c = int(np.sum(np.mean([preds_tgt[(s, held, "stage1_base")][sub] for s in seeds], axis=0) >= thr))

            ens_map, per_seed_map = {}, {arm: {} for arm in part_b_arms}
            for arm in part_b_arms:
                for s in seeds:
                    per_seed_map[arm][s] = preds_tgt[(s, held, arm)][sub]
                ens_map[arm] = np.mean([per_seed_map[arm][s] for s in seeds], axis=0)
            arch_res[cname] = compute_metrics_and_contrasts(y_c, g_c, ids_c, k_c, ens_map, per_seed_map, part_b_pairs, seeds)
            if cname != "cpsc_supplemental":
                p_y.append(y_c); p_g.append(g_c); p_ids.append(ids_c); p_k += k_c
                for arm in part_b_arms:
                    p_ens[arm].append(ens_map[arm])
                    for s in seeds:
                        p_seed[arm][s].append(per_seed_map[arm][s])

        arch_res["pooled_3main"] = compute_metrics_and_contrasts(
            np.concatenate(p_y), np.concatenate(p_g), np.concatenate(p_ids), p_k,
            {arm: np.concatenate(p_ens[arm]) for arm in part_b_arms},
            {arm: {s: np.concatenate(p_seed[arm][s]) for s in seeds} for arm in part_b_arms},
            part_b_pairs, seeds,
        )
        part_b_summary[arch] = arch_res
        p3 = arch_res["pooled_3main"]
        print(
            f"[Part B {arch:11s}] s1={p3['arms']['stage1_base']['ens_ap']:.4f} "
            f"| old_mlp={p3['arms']['legacy_mlp_riem40']['ens_ap']:.4f} "
            f"| euc_combo={p3['arms']['decoupled_euc_combo']['ens_ap']:.4f} "
            f"| airm_nopt={p3['arms']['decoupled_airm_no_pt']['ens_ap']:.4f} "
            f"| riem_combo={p3['arms']['decoupled_riem_combo']['ens_ap']:.4f} "
            f"(d_vs_euc={p3['contrasts']['decoupled_riem_combo_minus_decoupled_euc_combo']['delta_ap']*100:+.2f}pp, "
            f"p={p3['contrasts']['decoupled_riem_combo_minus_decoupled_euc_combo']['p_ap_two_sided']:.4f})",
            flush=True,
        )

    # -------------------- PART C: Cross-Family Inception1D + BiGRU + Perturbation Audit --------------------
    print("[Part C] Cross-family Inception1D + BiGRU & perturbation invariance audit...", flush=True)
    cf_arms = [
        "cf_inc_bigru_s1",
        "cf_inc_bigru_legacy_mlp",
        "cf_inc_bigru_decoupled_euc_combo",
        "cf_inc_bigru_decoupled_airm_no_pt",
        "cf_inc_bigru_decoupled_riem_combo",
        "cf_inc_bigru_decoupled_shuffle",
    ]
    cf_pairs = [
        ("cf_inc_bigru_decoupled_riem_combo", "cf_inc_bigru_decoupled_euc_combo"),
        ("cf_inc_bigru_decoupled_riem_combo", "cf_inc_bigru_s1"),
        ("cf_inc_bigru_decoupled_riem_combo", "cf_inc_bigru_legacy_mlp"),
        ("cf_inc_bigru_decoupled_riem_combo", "cf_inc_bigru_decoupled_shuffle"),
        ("cf_inc_bigru_decoupled_airm_no_pt", "cf_inc_bigru_decoupled_euc_combo"),
    ]
    cf_preds_val, cf_preds_tgt = {}, {}
    for s in seeds:
        for held in HELD_SOURCES:
            val_idx = geo_experts["riem_combo"][held]["val_idx"]
            tgt_idx = geo_experts["riem_combo"][held]["tgt_idx"]
            y_val = data["y"][val_idx]
            val_src = data["source"][val_idx]
            val_sources = np.unique(val_src)

            vp_inc, tp_inc, _, _ = arch_cached_s1["inception1d"][(s, held)]
            vp_gru, tp_gru, _, _ = arch_cached_s1["bigru"][(s, held)]
            vp_cf = 0.5 * (vp_inc + vp_gru)
            tp_cf = 0.5 * (tp_inc + tp_gru)
            cf_preds_val[(s, held, "cf_inc_bigru_s1")] = vp_cf
            cf_preds_tgt[(s, held, "cf_inc_bigru_s1")] = tp_cf

            _, lvp1, _, ltp1 = load_legacy_mlp_preds(project_root, "inception1d", s, held)
            _, lvp2, _, ltp2 = load_legacy_mlp_preds(project_root, "bigru", s, held)
            cf_preds_val[(s, held, "cf_inc_bigru_legacy_mlp")] = 0.5 * (lvp1 + lvp2)
            cf_preds_tgt[(s, held, "cf_inc_bigru_legacy_mlp")] = 0.5 * (ltp1 + ltp2)

            for cf_name, gname in (
                ("cf_inc_bigru_decoupled_euc_combo", "euc_combo"),
                ("cf_inc_bigru_decoupled_airm_no_pt", "lowrank_airm_no_pt"),
                ("cf_inc_bigru_decoupled_riem_combo", "riem_combo"),
            ):
                ge = geo_experts[gname][held]
                w_opt, vp_f, tp_f, _ = tune_convex_fusion(vp_cf, tp_cf, ge["val_p"], ge["tgt_p"], y_val, val_src, val_sources, mode="prob")
                cf_preds_val[(s, held, cf_name)] = vp_f
                cf_preds_tgt[(s, held, cf_name)] = tp_f
                if cf_name == "cf_inc_bigru_decoupled_riem_combo":
                    rng_sh = np.random.default_rng(20261199 + s * 17 + HELD_SOURCES.index(held))
                    tp_sh = ge["tgt_p"].copy()
                    for site_u in np.unique(data["site"][tgt_idx]):
                        m_s = np.flatnonzero(data["site"][tgt_idx] == site_u)
                        tp_sh[m_s] = tp_sh[rng_sh.permutation(m_s)]
                    cf_preds_val[(s, held, "cf_inc_bigru_decoupled_shuffle")] = vp_cf
                    cf_preds_tgt[(s, held, "cf_inc_bigru_decoupled_shuffle")] = (1.0 - w_opt) * tp_cf + w_opt * tp_sh

    part_c_summary = {}
    p_y, p_g, p_ids = [], [], []
    p_ens = {arm: [] for arm in cf_arms}
    p_seed = {arm: {s: [] for s in seeds} for arm in cf_arms}
    p_k = 0
    for cname, held, site_key in COHORTS:
        tgt_idx = geo_experts["riem_combo"][held]["tgt_idx"]
        val_idx = geo_experts["riem_combo"][held]["val_idx"]
        sub = data["site"][tgt_idx] == site_key
        y_c = data["y"][tgt_idx][sub]
        g_c = np.array([f"{cname}::{x}" for x in data["groups"][tgt_idx][sub]])
        ids_c = data["rows"][tgt_idx][sub]
        thr = threshold_at_sp95(data["y"][val_idx], np.mean([cf_preds_val[(s, held, "cf_inc_bigru_s1")] for s in seeds], axis=0))
        k_c = int(np.sum(np.mean([cf_preds_tgt[(s, held, "cf_inc_bigru_s1")][sub] for s in seeds], axis=0) >= thr))
        ens_map, per_seed_map = {}, {arm: {} for arm in cf_arms}
        for arm in cf_arms:
            for s in seeds:
                per_seed_map[arm][s] = cf_preds_tgt[(s, held, arm)][sub]
            ens_map[arm] = np.mean([per_seed_map[arm][s] for s in seeds], axis=0)
        part_c_summary[cname] = compute_metrics_and_contrasts(y_c, g_c, ids_c, k_c, ens_map, per_seed_map, cf_pairs, seeds)
        if cname != "cpsc_supplemental":
            p_y.append(y_c); p_g.append(g_c); p_ids.append(ids_c); p_k += k_c
            for arm in cf_arms:
                p_ens[arm].append(ens_map[arm])
                for s in seeds:
                    p_seed[arm][s].append(per_seed_map[arm][s])
    part_c_summary["pooled_3main"] = compute_metrics_and_contrasts(
        np.concatenate(p_y), np.concatenate(p_g), np.concatenate(p_ids), p_k,
        {arm: np.concatenate(p_ens[arm]) for arm in cf_arms},
        {arm: {s: np.concatenate(p_seed[arm][s]) for s in seeds} for arm in cf_arms},
        cf_pairs, seeds,
    )
    print(
        f"[Part C Inc+BiGRU] s1={part_c_summary['pooled_3main']['arms']['cf_inc_bigru_s1']['ens_ap']:.4f} "
        f"| old_mlp={part_c_summary['pooled_3main']['arms']['cf_inc_bigru_legacy_mlp']['ens_ap']:.4f} "
        f"| euc_combo={part_c_summary['pooled_3main']['arms']['cf_inc_bigru_decoupled_euc_combo']['ens_ap']:.4f} "
        f"| riem_combo={part_c_summary['pooled_3main']['arms']['cf_inc_bigru_decoupled_riem_combo']['ens_ap']:.4f}",
        flush=True,
    )

    # Perturbation audit on Inception1D decoupled arms
    pert_audit = {}
    for arm_name, gname in (
        ("decoupled_airm_no_pt", "lowrank_airm_no_pt"),
        ("decoupled_lsm", "corr40_lsm"),
        ("decoupled_riem_combo", "riem_combo"),
        ("decoupled_gl8_tpca", "gl8_tpca_airm_r3"),
        ("decoupled_euc_combo", "euc_combo"),
    ):
        for pert_name, g_dict in (("gain", geo_experts_gain), ("affine", geo_experts_affine)):
            p_y_p, p_clean, p_pert, max_prob_diff = [], [], [], 0.0
            for cname, held, site_key in COHORTS:
                if cname == "cpsc_supplemental":
                    continue
                tgt_idx = geo_experts[gname][held]["tgt_idx"]
                sub = data["site"][tgt_idx] == site_key
                y_c = data["y"][tgt_idx][sub]
                c_list, p_list = [], []
                for s in seeds:
                    _, tp_s1, _, _ = arch_cached_s1["inception1d"][(s, held)]
                    _, _, w_opt = arch_cached_arm_preds[("inception1d", arm_name, s, held)]
                    tp_c = (1.0 - w_opt) * tp_s1[sub] + w_opt * geo_experts[gname][held]["tgt_p"][sub]
                    tp_p = (1.0 - w_opt) * tp_s1[sub] + w_opt * g_dict[gname][held]["tgt_p_pert"][sub]
                    max_prob_diff = max(max_prob_diff, float(np.max(np.abs(tp_c - tp_p))))
                    c_list.append(tp_c); p_list.append(tp_p)
                p_y_p.append(y_c)
                p_clean.append(np.mean(c_list, axis=0))
                p_pert.append(np.mean(p_list, axis=0))
            ap_c = float(average_precision_score(np.concatenate(p_y_p), np.concatenate(p_clean)))
            ap_p = float(average_precision_score(np.concatenate(p_y_p), np.concatenate(p_pert)))
            pert_audit[f"{arm_name}__{pert_name}"] = dict(
                clean_ap=ap_c, pert_ap=ap_p, delta_ap_pp=(ap_p - ap_c) * 100.0, max_prob_diff=max_prob_diff
            )

    summary = dict(
        batch_id="20261124-decoupled-calibrated-riemann-fusion-6seed",
        seeds=seeds,
        script_sha256=sha256_file(Path(__file__).resolve()),
        geo_best_c={g: {h: geo_experts[g][h]["best_c"] for h in HELD_SOURCES} for g in GEO_SPECS},
        tuned_weights_summary={
            arch: {k: dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v))) for k, v in d.items()}
            for arch, d in tuned_weights_log.items()
        },
        part_a_pure_geometry=part_a_summary,
        part_b_five_families=part_b_summary,
        part_c_cross_family_inc_bigru=part_c_summary,
        perturbation_audit_inception1d=pert_audit,
    )
    out_json = output_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED_SUMMARY={out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105, 106])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run_all(args.project_root, args.output_dir, args.seeds, smoke=args.smoke)


if __name__ == "__main__":
    main()
