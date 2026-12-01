"""Batch 20261124-multitask-confounder-highpass-stage1-6seed.

Upgraded Stage 1 backbones (Inception1D, BiGRU) with:
  1) Per-record 0.5 Hz zero-phase highpass filtering strictly within valid_len
  2) Deterministic seeded physiological ECG augmentations strictly on T minibatches
  3) 4-task confounder-aware masked BCE supervision [PVC, PAC, AF, RBBB] on T
  4) Decoupled calibrated linear Riemannian expert (riem_combo vs euc_combo) +
     ultra-parsimonious 3-feature Confounder-Geometry Interaction Gate (cgate)
Strictly frozen dev T/V only (never reading E or Georgia).
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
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
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from features import highpass
import phcm_and_dipole_crosscov_6seed_20261124 as phcm
from beat_riemann_gated_dl_20261123 import InceptionBackbone, frozen, set_deterministic, threshold_at_sp95
from dual_stream_beat_riemann_dl_20261123 import vectorized_ap_bootstrap
from two_stage_beat_riemann_dl_20261123 import fit_temperature, sigmoid_np
from riem_v2_dualpath_upgrade_20261123 import (
    delong_pvalue,
    paired_brier_group_p,
    paired_f1_group_p,
)
from multi_family_baselines_6seed_20261124 import set_full_deterministic, atomic_savez

HELD_SOURCES = ("PTB-XL", "Chapman-Ningbo", "CPSC")
COHORTS = (
    ("ptb_xl", "PTB-XL", "ptb_xl"),
    ("chapman_ningbo", "Chapman-Ningbo", "chapman_ningbo"),
    ("cpsc_public", "CPSC", "cpsc_public"),
    ("cpsc_supplemental", "CPSC", "cpsc_supplemental"),
)
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
W_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)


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


def load_tv_data_with_4tasks(project_root: Path):
    """Load strictly verified frozen dev T/V data + 4-task labels/masks strictly on T/V rows."""
    data = phcm.load_data(project_root)
    data_root = project_root / frozen.DATA_ROOT_REL
    labels_mm = np.load(data_root / "labels.npy", mmap_mode="r", allow_pickle=False)
    masks_mm = np.load(data_root / "masks.npy", mmap_mode="r", allow_pickle=False)
    rows = data["rows"]
    y4 = np.asarray(labels_mm[rows], dtype=np.float32)
    m4 = np.asarray(masks_mm[rows], dtype=np.float32)
    assert np.array_equal(y4[:, 0].astype(np.int64), data["y"].astype(np.int64))
    assert np.all(m4[:, 0] == 1.0)
    data["y4"] = y4
    data["m4"] = m4
    return data


def get_highpass_waves(data: dict, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        z = np.load(cache_path)
        if np.array_equal(z["rows"], data["rows"]):
            return z["wave_hp"].astype(np.float32)
    waves = data["wave"]
    vmask = data["valid_mask"]
    n = len(waves)
    out = np.zeros_like(waves, dtype=np.float32)
    for i in range(n):
        vl = max(min(int(vmask[i].sum()), 1000), 30)
        wf = highpass(waves[i], vl)
        out[i, :, :vl] = wf[:, :vl]
    assert np.isfinite(out).all()
    atomic_savez(cache_path, rows=data["rows"], wave_hp=out)
    return out


def standardize_hp_on_fit(wave_hp: np.ndarray, valid_mask: np.ndarray, fit_idx: np.ndarray) -> np.ndarray:
    w_fit = wave_hp[fit_idx]
    m_fit = valid_mask[fit_idx, None, :]
    denom = float(m_fit.sum())
    w_mean = (w_fit * m_fit).sum(axis=(0, 2)) / denom
    w_std = np.sqrt(((w_fit - w_mean[None, :, None]) ** 2 * m_fit).sum(axis=(0, 2)) / denom)
    assert np.isfinite(w_std).all() and (w_std > 0).all()
    out = ((wave_hp - w_mean[None, :, None]) / w_std[None, :, None]).astype(np.float32)
    # Keep invalid padded tail strictly at 0
    out *= valid_mask[:, None, :].astype(np.float32)
    return out


def augment_ecg_batch(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Deterministic seeded physiological ECG augmentations on GPU/CPU tensor (B, 12, 1000)."""
    bsz, n_leads, seq_len = x.shape
    dev = x.device
    out = x.clone()

    # 1. Random per-lead positive gain scaling U(0.80, 1.25), prob 0.8
    p_gain = torch.rand((bsz, 1, 1), device=dev, generator=gen) < 0.8
    scales = 0.80 + 0.45 * torch.rand((bsz, n_leads, 1), device=dev, generator=gen)
    out = torch.where(p_gain, out * scales, out)

    # 2. Random temporal shift UniformInt(-25, +25) with zero padding, prob 0.8
    p_shift = torch.rand((bsz,), device=dev, generator=gen) < 0.8
    shifts = torch.randint(-25, 26, (bsz,), device=dev, generator=gen)
    if p_shift.any():
        shifted = torch.zeros_like(out)
        for i in range(bsz):
            if not p_shift[i]:
                shifted[i] = out[i]
                continue
            sh = int(shifts[i].item())
            if sh == 0:
                shifted[i] = out[i]
            elif sh > 0:
                shifted[i, :, sh:] = out[i, :, :-sh]
            else:
                shifted[i, :, :sh] = out[i, :, -sh:]
        out = shifted

    # 3. Mild additive Gaussian sensor noise sigma=0.03, prob 0.5
    p_noise = torch.rand((bsz, 1, 1), device=dev, generator=gen) < 0.5
    noise = torch.randn(out.shape, device=dev, generator=gen) * 0.03
    out = torch.where(p_noise, out + noise, out)

    # 4. Mild low-frequency baseline drift sine wave amp U(0,0.08), freq U(0.1,0.4) Hz, prob 0.3
    p_drift = torch.rand((bsz, 1, 1), device=dev, generator=gen) < 0.3
    if p_drift.any():
        t_grid = torch.linspace(0.0, 10.0, seq_len, device=dev).view(1, 1, seq_len)
        amp = 0.08 * torch.rand((bsz, n_leads, 1), device=dev, generator=gen)
        freq = 0.1 + 0.3 * torch.rand((bsz, 1, 1), device=dev, generator=gen)
        phase = 2.0 * math.pi * torch.rand((bsz, n_leads, 1), device=dev, generator=gen)
        drift = amp * torch.sin(2.0 * math.pi * freq * t_grid + phase)
        out = torch.where(p_drift, out + drift, out)

    # 5. Random single-lead silence, prob 0.15
    p_drop = torch.rand((bsz,), device=dev, generator=gen) < 0.15
    if p_drop.any():
        drop_lead = torch.randint(0, n_leads, (bsz,), device=dev, generator=gen)
        for i in range(bsz):
            if p_drop[i]:
                out[i, int(drop_lead[i].item()), :] = 0.0

    return out


class Stage1InceptionMT(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()
        self.backbone = InceptionBackbone()
        self.head = nn.Sequential(
            nn.BatchNorm1d(256),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.5),
            nn.Linear(128, out_dim),
        )

    def forward(self, x):
        feat = self.backbone(x)
        h_global = torch.cat([feat.amax(-1), feat.mean(-1)], dim=1)
        return self.head(h_global)

    @torch.inference_mode()
    def extract_frozen(self, x):
        feat = self.backbone(x)
        h_global = torch.cat([feat.amax(-1), feat.mean(-1)], dim=1)
        return self.head(h_global), h_global


class Stage1BiGRUMT(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, 5, stride=2, padding=2, bias=False), nn.BatchNorm1d(128), nn.GELU(),
        )
        self.gru = nn.GRU(128, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.25), nn.Linear(256, out_dim))

    def forward_features(self, x):
        out, _ = self.gru(self.stem(x).transpose(1, 2))
        return torch.cat([out.amax(dim=1), out.mean(dim=1)], dim=1)

    def forward(self, x):
        return self.head(self.forward_features(x))

    @torch.inference_mode()
    def extract_frozen(self, x):
        hg = self.forward_features(x)
        return self.head(hg), hg


def build_mt_model(arch: str, out_dim: int) -> nn.Module:
    if arch == "inception1d":
        return Stage1InceptionMT(out_dim)
    if arch == "bigru":
        return Stage1BiGRUMT(out_dim)
    raise ValueError(arch)


def train_stage1_arm(arch: str, mode_arm: str, data: dict, wave_hp: np.ndarray, held: str, seed: int, device: torch.device, smoke: bool = False):
    fit_idx = np.flatnonzero((data["source"] != held) & (data["role"] == "T"))
    val_idx = np.flatnonzero((data["source"] != held) & (data["role"] == "V"))
    tgt_idx = np.flatnonzero((data["source"] == held) & (data["role"] == "V"))
    if smoke:
        fit_idx = np.sort(np.concatenate([fit_idx[data["y"][fit_idx] == 1][:16], fit_idx[data["y"][fit_idx] == 0][:112]]))

    x_all = standardize_hp_on_fit(wave_hp, data["valid_mask"], fit_idx)
    x_t = torch.as_tensor(x_all, device=device)
    y4_t = torch.as_tensor(data["y4"], device=device)
    m4_t = torch.as_tensor(data["m4"], device=device)
    val_src = data["source"][val_idx]
    val_sources = np.unique(val_src)
    y_val = data["y"][val_idx]

    out_dim = 1 if mode_arm == "hp_aug_bin_s1" else 4
    seed_off = 0 if mode_arm == "hp_aug_bin_s1" else 1000
    set_full_deterministic(seed + seed_off)
    model = build_mt_model(arch, out_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(seed + seed_off)
    aug_gen = torch.Generator(device=device)
    aug_gen.manual_seed(seed + seed_off + 7777)

    def eval_pvc_logits(indices):
        model.eval()
        outs = []
        with torch.inference_mode():
            for chunk in np.array_split(indices, max(1, math.ceil(len(indices) / 128))):
                outs.append(model(x_t[chunk])[:, 0].cpu().numpy())
        return np.concatenate(outs)

    best_ap, best_ep, best_state = -np.inf, 0, None
    max_ep, min_ep = (2, 1) if smoke else (100, 7)
    for ep in range(1, max_ep + 1):
        model.train()
        for batch in np.array_split(rng.permutation(fit_idx), max(1, math.ceil(len(fit_idx) / 64))):
            opt.zero_grad(set_to_none=True)
            xb = augment_ecg_batch(x_t[batch], aug_gen)
            logits = model(xb)
            if out_dim == 1:
                loss = F.binary_cross_entropy_with_logits(logits[:, 0], y4_t[batch, 0])
            else:
                per_el = F.binary_cross_entropy_with_logits(logits, y4_t[batch], reduction="none") * m4_t[batch]
                denom = m4_t[batch].sum(dim=0).clamp(min=1.0)
                task_losses = per_el.sum(dim=0) / denom
                loss = task_losses[0] + 0.35 * (task_losses[1] + task_losses[2] + task_losses[3])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        v_pvc = eval_pvc_logits(val_idx)
        m_ap = macro_val_ap(y_val, val_src, val_sources, v_pvc)
        if m_ap > best_ap:
            best_ap, best_ep = m_ap, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if not smoke and ep >= min_ep and (ep - best_ep) >= 10:
            break

    model.load_state_dict(best_state)
    model.eval()
    all_needed = np.sort(np.unique(np.concatenate([fit_idx, val_idx, tgt_idx])))
    z_all = np.zeros((len(x_all), out_dim), dtype=np.float32)
    h_all = np.zeros((len(x_all), 256), dtype=np.float32)
    with torch.inference_mode():
        for chunk in np.array_split(all_needed, max(1, math.ceil(len(all_needed) / 128))):
            zb, hg = model.extract_frozen(x_t[chunk])
            z_all[chunk] = zb.cpu().numpy()
            h_all[chunk] = hg.cpu().numpy()

    return dict(
        val_idx=val_idx,
        tgt_idx=tgt_idx,
        z_all=z_all,
        h_all=h_all,
        best_val_ap=float(best_ap),
        best_ep=int(best_ep),
    )


def fit_linear_geo(x_all, data, held):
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
    return dict(
        val_idx=val_idx, tgt_idx=tgt_idx, best_c=float(best_c), temperature=float(temp),
        val_p=sigmoid_np(best_vz / temp), tgt_p=sigmoid_np(tz / temp),
    )


def tune_convex_prob(vp1, tp1, vp2, tp2, y_val, val_src, val_sources):
    best_ap, best_w, best_vp, best_tp = -np.inf, 0.0, None, None
    for w in W_GRID:
        vp = (1.0 - w) * vp1 + w * vp2
        tp = (1.0 - w) * tp1 + w * tp2
        m_ap = macro_val_ap(y_val, val_src, val_sources, vp)
        if m_ap > best_ap:
            best_ap, best_w, best_vp, best_tp = m_ap, w, vp, tp
    return float(best_w), best_vp, best_tp


def fit_confounder_gate(v_p4, t_p4, v_pg, t_pg, y_val, g_val):
    """Ultra-parsimonious 3-feature confounder-geometry interaction gate fit strictly on non-target V.

    Features: [logit(p_PVC), logit(p_geo), p_conf_max * (1 - p_geo)]
    C selected strictly by 5-fold GroupKFold CV inside non-target V.
    """
    v_conf = np.max(v_p4[:, 1:4], axis=1)
    t_conf = np.max(t_p4[:, 1:4], axis=1)
    xv = np.column_stack([logit_np(v_p4[:, 0]), logit_np(v_pg), v_conf * (1.0 - v_pg)])
    xt = np.column_stack([logit_np(t_p4[:, 0]), logit_np(t_pg), t_conf * (1.0 - t_pg)])

    scaler = StandardScaler()
    xvs = scaler.fit_transform(xv)
    xts = scaler.transform(xt)

    gkf = GroupKFold(n_splits=5)
    best_ap, best_c = -np.inf, 0.3
    for c_val in (0.1, 0.3, 1.0):
        oof = np.zeros(len(y_val), dtype=np.float64)
        for tr, va in gkf.split(xvs, y_val, g_val):
            clf = LogisticRegression(C=c_val, penalty="l2", solver="lbfgs", max_iter=1000, random_state=20261124)
            clf.fit(xvs[tr], y_val[tr])
            oof[va] = clf.decision_function(xvs[va])
        ap = float(average_precision_score(y_val, oof))
        if ap > best_ap:
            best_ap, best_c = ap, c_val

    clf = LogisticRegression(C=best_c, penalty="l2", solver="lbfgs", max_iter=1000, random_state=20261124)
    clf.fit(xvs, y_val)
    vz = clf.decision_function(xvs).astype(np.float64)
    tz = clf.decision_function(xts).astype(np.float64)
    temp = fit_temperature(vz, y_val)
    return sigmoid_np(vz / temp), sigmoid_np(tz / temp), float(best_c), clf.coef_[0].tolist()


def load_orig_s1_probs(project_root: Path, arch: str, seed: int, held: str):
    if arch == "inception1d":
        p = project_root / f".scratch/20261123-riem-component-shrinkage-6seed/formal/seed{seed}/{held}__stage1_base.npz"
    else:
        p = project_root / f".scratch/20261124-multi-family-baselines-6seed/formal/seed{seed}/{held}__{arch}__stage1_base.npz"
    z = np.load(p)
    return z["val_idx"].astype(np.int64), z["val_probs_cal"].astype(np.float64), z["tgt_idx"].astype(np.int64), z["tgt_probs_cal"].astype(np.float64)


def top20_fp_confounder_audit(y4_c: np.ndarray, probs_c: np.ndarray, ids_c: np.ndarray):
    neg_mask = y4_c[:, 0] == 0
    neg_idx = np.flatnonzero(neg_mask)
    order = np.lexsort((ids_c[neg_idx], -probs_c[neg_idx]))
    top20 = neg_idx[order[:20]]
    top5 = neg_idx[order[:5]]
    return dict(
        top20_pac_pct=float(y4_c[top20, 1].mean() * 100.0),
        top20_af_pct=float(y4_c[top20, 2].mean() * 100.0),
        top20_rbbb_pct=float(y4_c[top20, 3].mean() * 100.0),
        top20_any_conf_pct=float((y4_c[top20, 1:4].max(axis=1) > 0).mean() * 100.0),
        top5_pac_count=int(y4_c[top5, 1].sum()),
        top5_af_count=int(y4_c[top5, 2].sum()),
        top5_rbbb_count=int(y4_c[top5, 3].sum()),
    )


def eval_block(y_c, y4_c, g_c, ids_c, k_alarm, ens_map, per_seed_map, pairs, seeds):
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
            top20_fp_audit=top20_fp_confounder_audit(y4_c, ep, ids_c),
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
    return dict(
        n_records=int(len(y_c)),
        n_positive=int(y_c.sum()),
        n_groups=int(n_g),
        alarm_budget_K=int(k_alarm),
        arms=arms_out,
        contrasts=contrasts,
    )


def run_smoke(project_root: Path, output_dir: Path, arch: str, seed: int, device: torch.device):
    data = load_tv_data_with_4tasks(project_root)
    wave_hp = get_highpass_waves(data, output_dir / "wave_hp_cache.npz")
    max_diff = 0.0
    for mode_arm in ("hp_aug_bin_s1", "hp_aug_mt4_s1"):
        r0 = train_stage1_arm(arch, mode_arm, data, wave_hp, "PTB-XL", seed, device, smoke=True)
        r1 = train_stage1_arm(arch, mode_arm, data, wave_hp, "PTB-XL", seed, device, smoke=True)
        d = float(np.max(np.abs(r0["z_all"] - r1["z_all"])))
        assert np.isfinite(r0["z_all"]).all() and d == 0.0, f"Smoke fail {arch} {mode_arm}: diff={d}"
        max_diff = max(max_diff, d)
    print(f"SMOKE_OK arch={arch} max_diff={max_diff:.3e}", flush=True)


def run_train(project_root: Path, output_dir: Path, arch: str, seeds: list[int], device: torch.device, resume: bool):
    data = load_tv_data_with_4tasks(project_root)
    wave_hp = get_highpass_waves(data, output_dir / "wave_hp_cache.npz")
    save_dir = output_dir / f"frozen_{arch}"
    save_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for held in HELD_SOURCES:
            for mode_arm in ("hp_aug_bin_s1", "hp_aug_mt4_s1"):
                out_p = save_dir / f"{mode_arm}__seed{seed}__{held}.npz"
                if resume and out_p.exists():
                    continue
                res = train_stage1_arm(arch, mode_arm, data, wave_hp, held, seed, device, smoke=False)
                atomic_savez(
                    out_p,
                    val_idx=res["val_idx"],
                    tgt_idx=res["tgt_idx"],
                    z_all=res["z_all"],
                    h_all=res["h_all"],
                    best_val_ap=np.float32(res["best_val_ap"]),
                    best_ep=np.int32(res["best_ep"]),
                )
                print(f"DONE arch={arch} arm={mode_arm} seed={seed} held={held} ep={res['best_ep']} val_ap={res['best_val_ap']:.4f}", flush=True)


def run_summarize(project_root: Path, output_dir: Path, seeds: list[int]):
    data = load_tv_data_with_4tasks(project_root)
    phcm_z = np.load(project_root / ".scratch/20261124-phcm-and-dipole-crosscov-6seed/features.npz")
    assert np.array_equal(data["rows"], phcm_z["rows"])
    x_euc_combo = np.concatenate([phcm_z["clean__lowrank_euc_crosscov"], phcm_z["clean__corr40_euc_low"]], axis=1).astype(np.float64)
    x_riem_combo = np.concatenate([phcm_z["clean__lowrank_airm_no_pt"], phcm_z["clean__corr40_lsm"]], axis=1).astype(np.float64)

    geo = {
        "euc_combo": {h: fit_linear_geo(x_euc_combo, data, h) for h in HELD_SOURCES},
        "riem_combo": {h: fit_linear_geo(x_riem_combo, data, h) for h in HELD_SOURCES},
    }

    arms = [
        "orig_s1_base",
        "hp_aug_bin_s1",
        "hp_aug_mt4_s1",
        "hp_aug_mt4_plus_euc",
        "hp_aug_mt4_plus_riem",
        "hp_aug_mt4_plus_euc_cgate",
        "hp_aug_mt4_plus_riem_cgate",
    ]
    pairs = [
        ("hp_aug_bin_s1", "orig_s1_base"),
        ("hp_aug_mt4_s1", "orig_s1_base"),
        ("hp_aug_mt4_s1", "hp_aug_bin_s1"),
        ("hp_aug_mt4_plus_riem", "hp_aug_mt4_s1"),
        ("hp_aug_mt4_plus_riem", "hp_aug_mt4_plus_euc"),
        ("hp_aug_mt4_plus_riem", "orig_s1_base"),
        ("hp_aug_mt4_plus_riem_cgate", "hp_aug_mt4_s1"),
        ("hp_aug_mt4_plus_riem_cgate", "hp_aug_mt4_plus_riem"),
        ("hp_aug_mt4_plus_riem_cgate", "hp_aug_mt4_plus_euc_cgate"),
        ("hp_aug_mt4_plus_riem_cgate", "orig_s1_base"),
    ]

    all_arch_preds_val = {}
    all_arch_preds_tgt = {}
    arch_summaries = {}
    gate_coefs = {}

    for arch in ("inception1d", "bigru"):
        p_val, p_tgt = {}, {}
        gate_coefs[arch] = {}
        for s in seeds:
            for held in HELD_SOURCES:
                val_idx = geo["riem_combo"][held]["val_idx"]
                tgt_idx = geo["riem_combo"][held]["tgt_idx"]
                y_val = data["y"][val_idx]
                g_val = data["groups"][val_idx]
                val_src = data["source"][val_idx]
                val_sources = np.unique(val_src)

                ov_idx, ov_p, ot_idx, ot_p = load_orig_s1_probs(project_root, arch, s, held)
                assert np.array_equal(ov_idx, val_idx) and np.array_equal(ot_idx, tgt_idx)
                p_val[(s, held, "orig_s1_base")] = ov_p
                p_tgt[(s, held, "orig_s1_base")] = ot_p

                zb = np.load(output_dir / f"frozen_{arch}" / f"hp_aug_bin_s1__seed{s}__{held}.npz")["z_all"].astype(np.float64)
                tb = fit_temperature(zb[val_idx, 0], y_val)
                p_val[(s, held, "hp_aug_bin_s1")] = sigmoid_np(zb[val_idx, 0] / tb)
                p_tgt[(s, held, "hp_aug_bin_s1")] = sigmoid_np(zb[tgt_idx, 0] / tb)

                zm = np.load(output_dir / f"frozen_{arch}" / f"hp_aug_mt4_s1__seed{s}__{held}.npz")["z_all"].astype(np.float64)
                v_p4 = np.zeros((len(val_idx), 4), dtype=np.float64)
                t_p4 = np.zeros((len(tgt_idx), 4), dtype=np.float64)
                for j in range(4):
                    tj = fit_temperature(zm[val_idx, j], data["y4"][val_idx, j])
                    v_p4[:, j] = sigmoid_np(zm[val_idx, j] / tj)
                    t_p4[:, j] = sigmoid_np(zm[tgt_idx, j] / tj)
                p_val[(s, held, "hp_aug_mt4_s1")] = v_p4[:, 0]
                p_tgt[(s, held, "hp_aug_mt4_s1")] = t_p4[:, 0]

                # Convex fusion with euc_combo / riem_combo
                for aname, gkey in (("hp_aug_mt4_plus_euc", "euc_combo"), ("hp_aug_mt4_plus_riem", "riem_combo")):
                    _, vp_f, tp_f = tune_convex_prob(
                        v_p4[:, 0], t_p4[:, 0], geo[gkey][held]["val_p"], geo[gkey][held]["tgt_p"], y_val, val_src, val_sources
                    )
                    p_val[(s, held, aname)] = vp_f
                    p_tgt[(s, held, aname)] = tp_f

                # Confounder-Geometry Interaction Gate (3 features)
                for aname, gkey in (("hp_aug_mt4_plus_euc_cgate", "euc_combo"), ("hp_aug_mt4_plus_riem_cgate", "riem_combo")):
                    vp_g, tp_g, c_opt, coef = fit_confounder_gate(
                        v_p4, t_p4, geo[gkey][held]["val_p"], geo[gkey][held]["tgt_p"], y_val, g_val
                    )
                    p_val[(s, held, aname)] = vp_g
                    p_tgt[(s, held, aname)] = tp_g
                    gate_coefs[arch].setdefault(aname, []).append(dict(seed=s, held=held, c=c_opt, coef=coef))

        all_arch_preds_val[arch] = p_val
        all_arch_preds_tgt[arch] = p_tgt

        arch_res = {}
        py, py4, pg, pids = [], [], [], []
        pens = {a: [] for a in arms}
        pseed = {a: {s: [] for s in seeds} for a in arms}
        pk = 0
        for cname, held, site_key in COHORTS:
            tgt_idx = geo["riem_combo"][held]["tgt_idx"]
            val_idx = geo["riem_combo"][held]["val_idx"]
            sub = data["site"][tgt_idx] == site_key
            y_c, y4_c = data["y"][tgt_idx][sub], data["y4"][tgt_idx][sub]
            g_c = np.array([f"{cname}::{x}" for x in data["groups"][tgt_idx][sub]])
            ids_c = data["rows"][tgt_idx][sub]
            thr = threshold_at_sp95(data["y"][val_idx], np.mean([p_val[(s, held, "orig_s1_base")] for s in seeds], axis=0))
            k_c = int(np.sum(np.mean([p_tgt[(s, held, "orig_s1_base")][sub] for s in seeds], axis=0) >= thr))
            ens_map, per_seed_map = {}, {a: {} for a in arms}
            for a in arms:
                for s in seeds:
                    per_seed_map[a][s] = p_tgt[(s, held, a)][sub]
                ens_map[a] = np.mean([per_seed_map[a][s] for s in seeds], axis=0)
            arch_res[cname] = eval_block(y_c, y4_c, g_c, ids_c, k_c, ens_map, per_seed_map, pairs, seeds)
            if cname != "cpsc_supplemental":
                py.append(y_c); py4.append(y4_c); pg.append(g_c); pids.append(ids_c); pk += k_c
                for a in arms:
                    pens[a].append(ens_map[a])
                    for s in seeds:
                        pseed[a][s].append(per_seed_map[a][s])
        arch_res["pooled_3main"] = eval_block(
            np.concatenate(py), np.concatenate(py4), np.concatenate(pg), np.concatenate(pids), pk,
            {a: np.concatenate(pens[a]) for a in arms},
            {a: {s: np.concatenate(pseed[a][s]) for s in seeds} for a in arms},
            pairs, seeds,
        )
        arch_summaries[arch] = arch_res
        p3 = arch_res["pooled_3main"]["arms"]
        print(
            f"[SUMMARY {arch:11s}] orig={p3['orig_s1_base']['ens_ap']:.4f} | hp_bin={p3['hp_aug_bin_s1']['ens_ap']:.4f} "
            f"| hp_mt4={p3['hp_aug_mt4_s1']['ens_ap']:.4f} | +euc={p3['hp_aug_mt4_plus_euc']['ens_ap']:.4f} "
            f"| +riem={p3['hp_aug_mt4_plus_riem']['ens_ap']:.4f} | +riem_cgate={p3['hp_aug_mt4_plus_riem_cgate']['ens_ap']:.4f}",
            flush=True,
        )

    # Cross-family Inception1D + BiGRU equal-weight ensemble
    cf_res = {}
    py, py4, pg, pids = [], [], [], []
    pens = {a: [] for a in arms}
    pseed = {a: {s: [] for s in seeds} for a in arms}
    pk = 0
    for cname, held, site_key in COHORTS:
        tgt_idx = geo["riem_combo"][held]["tgt_idx"]
        val_idx = geo["riem_combo"][held]["val_idx"]
        sub = data["site"][tgt_idx] == site_key
        y_c, y4_c = data["y"][tgt_idx][sub], data["y4"][tgt_idx][sub]
        g_c = np.array([f"{cname}::{x}" for x in data["groups"][tgt_idx][sub]])
        ids_c = data["rows"][tgt_idx][sub]
        v_base_cf = np.mean(
            [0.5 * (all_arch_preds_val["inception1d"][(s, held, "orig_s1_base")] + all_arch_preds_val["bigru"][(s, held, "orig_s1_base")]) for s in seeds],
            axis=0,
        )
        t_base_cf = np.mean(
            [0.5 * (all_arch_preds_tgt["inception1d"][(s, held, "orig_s1_base")][sub] + all_arch_preds_tgt["bigru"][(s, held, "orig_s1_base")][sub]) for s in seeds],
            axis=0,
        )
        k_c = int(np.sum(t_base_cf >= threshold_at_sp95(data["y"][val_idx], v_base_cf)))
        ens_map, per_seed_map = {}, {a: {} for a in arms}
        for a in arms:
            for s in seeds:
                per_seed_map[a][s] = 0.5 * (
                    all_arch_preds_tgt["inception1d"][(s, held, a)][sub] + all_arch_preds_tgt["bigru"][(s, held, a)][sub]
                )
            ens_map[a] = np.mean([per_seed_map[a][s] for s in seeds], axis=0)
        cf_res[cname] = eval_block(y_c, y4_c, g_c, ids_c, k_c, ens_map, per_seed_map, pairs, seeds)
        if cname != "cpsc_supplemental":
            py.append(y_c); py4.append(y4_c); pg.append(g_c); pids.append(ids_c); pk += k_c
            for a in arms:
                pens[a].append(ens_map[a])
                for s in seeds:
                    pseed[a][s].append(per_seed_map[a][s])
    cf_res["pooled_3main"] = eval_block(
        np.concatenate(py), np.concatenate(py4), np.concatenate(pg), np.concatenate(pids), pk,
        {a: np.concatenate(pens[a]) for a in arms},
        {a: {s: np.concatenate(pseed[a][s]) for s in seeds} for a in arms},
        pairs, seeds,
    )
    p3c = cf_res["pooled_3main"]["arms"]
    print(
        f"[SUMMARY Inc+BiGRU] orig={p3c['orig_s1_base']['ens_ap']:.4f} | hp_bin={p3c['hp_aug_bin_s1']['ens_ap']:.4f} "
        f"| hp_mt4={p3c['hp_aug_mt4_s1']['ens_ap']:.4f} | +euc={p3c['hp_aug_mt4_plus_euc']['ens_ap']:.4f} "
        f"| +riem={p3c['hp_aug_mt4_plus_riem']['ens_ap']:.4f} | +riem_cgate={p3c['hp_aug_mt4_plus_riem_cgate']['ens_ap']:.4f}",
        flush=True,
    )

    summary = dict(
        batch_id="20261124-multitask-confounder-highpass-stage1-6seed",
        seeds=seeds,
        script_sha256=sha256_file(Path(__file__).resolve()),
        architectures=arch_summaries,
        cross_family_inc_bigru=cf_res,
        gate_coefs=gate_coefs,
    )
    out_json = output_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED_SUMMARY={out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "train", "summarize"), required=True)
    p.add_argument("--arch", choices=("inception1d", "bigru"), default="inception1d")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105, 106])
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "smoke":
        run_smoke(args.project_root, args.output_dir, args.arch, args.seed, device)
    elif args.mode == "train":
        run_train(args.project_root, args.output_dir, args.arch, args.seeds, device, args.resume)
    elif args.mode == "summarize":
        run_summarize(args.project_root, args.output_dir, args.seeds)


if __name__ == "__main__":
    main()
