"""Targeted upgrade batch: 40d within-record Riemannian biomarker (QRS manifold + cluster/SNR + ST-T manifold + relative energy) + Balanced Dual-Path Residual Calibration + Platt calibration on frozen Inception1D."""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from scipy import stats
from scipy.optimize import minimize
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

import riemann
from features import detect_r, highpass
from beat_riemann_gated_dl_20261123 import (
    GEO_DIM,
    MAX_BEATS,
    SELECT,
    load_tv_data,
    set_deterministic,
    threshold_at_sp95,
    within_record_11d_features,
)
from dual_stream_beat_riemann_dl_20261123 import vectorized_ap_bootstrap
from two_stage_beat_riemann_dl_20261123 import (
    Stage1Inception,
    fit_temperature,
    sigmoid_np,
)


ARMS = (
    "stage1_base",
    "stage2_global_only",
    "stage2_riem_v1_concat",
    "stage2_riem_v2_concat",
    "stage2_riem_v2_dualpath",
    "stage2_euc_v2_dualpath",
)


def cluster_snr_10d(mats: np.ndarray, beat_11d: np.ndarray) -> np.ndarray:
    """10-dim unsupervised cluster-structure & SNR summary from (M, 8, 8) beat matrices."""
    m = len(mats)
    flat = mats.reshape(m, -1)
    diff = flat[:, None, :] - flat[None, :, :]
    pdist = np.linalg.norm(diff, axis=2)
    off = pdist[~np.eye(m, dtype=bool)]
    q25, q50, q75, q90 = np.percentile(off, [25, 50, 75, 90])
    mx = float(off.max())
    bimodal_gap = math.log1p(q90) - math.log1p(q25)
    bimodal_ratio = float(q90 / (q25 + 0.1))

    f0 = beat_11d[:, 0]
    f2 = beat_11d[:, 2]
    med_f0 = float(np.median(f0))
    peak_snr = float(f0.max() / (med_f0 + 0.1))
    frac_out = float(np.mean(f2 > 0.35))
    iqr_f0 = float(np.percentile(f0, 75) - np.percentile(f0, 25))
    return np.asarray(
        [
            math.log1p(q25),
            math.log1p(q50),
            math.log1p(q75),
            math.log1p(q90),
            math.log1p(mx),
            bimodal_gap,
            math.log1p(bimodal_ratio),
            math.log1p(peak_snr),
            frac_out,
            iqr_f0,
        ],
        dtype=np.float32,
    )


def stt_summary_4d(mats: np.ndarray) -> np.ndarray:
    """4-dim unsupervised ST-T repolarization manifold deviation summary."""
    m = len(mats)
    flat = mats.reshape(m, -1)
    diff = flat[:, None, :] - flat[None, :, :]
    pdist = np.linalg.norm(diff, axis=2)
    mask = ~np.eye(m, dtype=bool)
    off_mat = pdist[mask].reshape(m, m - 1)
    f0 = np.log1p(np.median(off_mat, axis=1))
    f2 = f0 - np.median(f0)
    off = pdist[mask]
    q25, q90 = np.percentile(off, [25, 90])
    return np.asarray(
        [
            float(f0.mean()),
            float(f0.max()),
            float(f2.max()),
            math.log1p(q90) - math.log1p(q25),
        ],
        dtype=np.float32,
    )


def energy_summary_4d(qrs_centered: np.ndarray) -> np.ndarray:
    """4-dim strictly gain-invariant within-record beat QRS relative energy jump summary."""
    # qrs_centered: (M, 8, 25)
    glob_rms = np.sqrt(np.mean(qrs_centered ** 2, axis=(1, 2)))  # (M,)
    med_glob = float(np.median(glob_rms)) + 1e-6
    log_rel = np.log(np.maximum(glob_rms, 1e-6) / med_glob)

    lead_rms = np.sqrt(np.mean(qrs_centered ** 2, axis=2))  # (M, 8)
    med_lead = np.median(lead_rms, axis=0, keepdims=True) + 1e-6
    log_lead_rel = np.log(np.maximum(lead_rms, 1e-6) / med_lead)
    lead_dev = np.linalg.norm(log_lead_rel, axis=1)  # (M,)
    med_ld = float(np.median(lead_dev))
    return np.asarray(
        [
            float(np.max(np.abs(log_rel))),
            float(np.std(log_rel)),
            float(np.max(lead_dev)),
            math.log1p(float(np.max(lead_dev) / (med_ld + 0.1))),
        ],
        dtype=np.float32,
    )


def extract_v2_features(waves: np.ndarray, valid_masks: np.ndarray):
    """Extract 100% unsupervised within-record v1 (22d) and v2 (40d) Riemannian & Euclidean features."""
    n = len(waves)
    beat_pos = np.zeros((n, MAX_BEATS), dtype=np.int64)
    rec_riem_v1 = np.zeros((n, 22), dtype=np.float32)
    rec_euc_v1 = np.zeros((n, 22), dtype=np.float32)
    rec_riem_v2 = np.zeros((n, 40), dtype=np.float32)
    rec_euc_v2 = np.zeros((n, 40), dtype=np.float32)
    geo_valid = np.zeros(n, dtype=np.float32)
    stt_valid = np.zeros(n, dtype=np.float32)
    fallback_qrs = 0
    fallback_stt = 0

    for i in range(n):
        vl = max(min(int(valid_masks[i].sum()), 1000), 30)
        xf = highpass(waves[i], vl)[SELECT]
        peaks = detect_r(xf, vl)
        peaks = peaks[(peaks >= 10) & (peaks <= vl - 15)]

        valid_peaks = None
        valid_qrs_c = None
        valid_corrs = None
        if len(peaks) >= 3:
            snippets = xf[:, peaks[:, None] + np.arange(-10, 15)].transpose(1, 0, 2)  # (M, 8, 25)
            centered = snippets - snippets.mean(axis=2, keepdims=True)
            norm = np.linalg.norm(centered, axis=2, keepdims=True)
            good = (norm > 0).all(axis=(1, 2)) & np.isfinite(norm).all(axis=(1, 2))
            if good.sum() >= 3:
                valid_peaks = peaks[good]
                valid_qrs_c = centered[good]
                normalized = valid_qrs_c / norm[good]
                valid_corrs = 0.95 * (normalized @ normalized.transpose(0, 2, 1)) + 0.05 * np.eye(8)

        if valid_peaks is not None and len(valid_peaks) >= 3:
            if len(valid_peaks) > MAX_BEATS:
                take = np.linspace(0, len(valid_peaks) - 1, MAX_BEATS).round().astype(int)
                valid_peaks = valid_peaks[take]
                valid_qrs_c = valid_qrs_c[take]
                valid_corrs = valid_corrs[take]
            m = len(valid_peaks)
            beat_pos[i, :m] = valid_peaks
            log_corrs = riemann.logm(valid_corrs)

            # Block A: 22d (exact v1)
            f_riem = within_record_11d_features(log_corrs)
            f_euc = within_record_11d_features(valid_corrs)
            v1_r = np.concatenate([f_riem.mean(axis=0), f_riem.max(axis=0)])
            v1_e = np.concatenate([f_euc.mean(axis=0), f_euc.max(axis=0)])
            rec_riem_v1[i] = v1_r
            rec_euc_v1[i] = v1_e

            # Block B: 10d cluster/bimodality/SNR
            c10_r = cluster_snr_10d(log_corrs, f_riem)
            c10_e = cluster_snr_10d(valid_corrs, f_euc)

            # Block C1: 4d ST-T repolarization manifold [+150ms, +450ms]
            stt_peaks = valid_peaks[valid_peaks <= vl - 45]
            stt_r = np.zeros(4, dtype=np.float32)
            stt_e = np.zeros(4, dtype=np.float32)
            if len(stt_peaks) >= 3:
                stt_sn = xf[:, stt_peaks[:, None] + np.arange(15, 45)].transpose(1, 0, 2)  # (Ms, 8, 30)
                stt_c = stt_sn - stt_sn.mean(axis=2, keepdims=True)
                s_norm = np.linalg.norm(stt_c, axis=2, keepdims=True)
                sg = (s_norm > 0).all(axis=(1, 2)) & np.isfinite(s_norm).all(axis=(1, 2))
                if sg.sum() >= 3:
                    sn_n = stt_c[sg] / s_norm[sg]
                    s_corr = 0.95 * (sn_n @ sn_n.transpose(0, 2, 1)) + 0.05 * np.eye(8)
                    s_log = riemann.logm(s_corr)
                    stt_r = stt_summary_4d(s_log)
                    stt_e = stt_summary_4d(s_corr)
                    stt_valid[i] = 1.0
                else:
                    fallback_stt += 1
            else:
                fallback_stt += 1

            # Block C2: 4d gain-invariant beat QRS relative energy
            e4 = energy_summary_4d(valid_qrs_c)

            rec_riem_v2[i] = np.concatenate([v1_r, c10_r, stt_r, e4])
            rec_euc_v2[i] = np.concatenate([v1_e, c10_e, stt_e, e4])
            geo_valid[i] = 1.0
        else:
            fallback_qrs += 1
            fallback_stt += 1
            fb_pos = np.linspace(15, max(vl - 20, 20), 5).round().astype(int)
            beat_pos[i, :5] = fb_pos

    assert np.isfinite(rec_riem_v1).all() and np.isfinite(rec_riem_v2).all() and np.isfinite(rec_euc_v2).all()
    return dict(
        beat_pos=beat_pos,
        rec_riem_v1=rec_riem_v1,
        rec_euc_v1=rec_euc_v1,
        rec_riem_v2=rec_riem_v2,
        rec_euc_v2=rec_euc_v2,
        geo_valid=geo_valid,
        stt_valid=stt_valid,
        fallback_qrs=int(fallback_qrs),
        fallback_stt=int(fallback_stt),
    )


def fit_platt(val_logits: np.ndarray, val_y: np.ndarray) -> tuple[float, float]:
    """Fit 2-parameter Platt calibration (slope a > 0, intercept b) strictly on non-target V."""
    z = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_y, dtype=np.float64)

    def nll(params):
        log_a, b = params
        a = math.exp(np.clip(log_a, -3.0, 3.0))
        u = np.clip(a * z + b, -40.0, 40.0)
        # Stable BCE + tiny L2 prior toward (a=1, b=0) to prevent extreme drift
        loss = np.mean(np.logaddexp(0.0, u) - y * u)
        reg = 1e-4 * (log_a ** 2 + b ** 2)
        return float(loss + reg)

    res = minimize(nll, x0=np.array([0.0, 0.0]), method="BFGS")
    a = float(math.exp(np.clip(res.x[0], -3.0, 3.0)))
    b = float(res.x[1])
    return a, b


class Stage2UpgradeHead(nn.Module):
    def __init__(self, arm: str, geo_dim: int):
        super().__init__()
        self.arm = arm
        if arm == "stage2_global_only":
            self.net = nn.Sequential(
                nn.LayerNorm(256),
                nn.Dropout(0.35),
                nn.Linear(256, 64),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        elif arm in ("stage2_riem_v1_concat", "stage2_riem_v2_concat"):
            self.net = nn.Sequential(
                nn.LayerNorm(256 + geo_dim),
                nn.Dropout(0.35),
                nn.Linear(256 + geo_dim, 64),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        elif arm in ("stage2_riem_v2_dualpath", "stage2_euc_v2_dualpath"):
            # Path A: Frozen deep calibration branch (32d bottleneck)
            self.deep_enc = nn.Sequential(
                nn.LayerNorm(256),
                nn.Dropout(0.35),
                nn.Linear(256, 32),
                nn.GELU(),
            )
            self.deep_out = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.deep_out[-1].weight)
            nn.init.zeros_(self.deep_out[-1].bias)

            # Path B: Dedicated Biomarker Anomaly Branch (undiluted by 256d h_global!)
            self.geo_enc = nn.Sequential(
                nn.LayerNorm(geo_dim),
                nn.Dropout(0.25),
                nn.Linear(geo_dim, 32),
                nn.GELU(),
            )
            self.geo_out = nn.Sequential(
                nn.Dropout(0.25),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.geo_out[-1].weight)
            nn.init.zeros_(self.geo_out[-1].bias)

            # Balanced 1:1 lightweight context gate (65 params total; zero-init -> starts at 1.0)
            self.u_deep_norm = nn.LayerNorm(32)
            self.u_geo_norm = nn.LayerNorm(32)
            self.gate_lin = nn.Linear(64, 1)
            nn.init.zeros_(self.gate_lin.weight)
            nn.init.zeros_(self.gate_lin.bias)
        else:
            raise ValueError(arm)

    def forward(self, z_base, h_global, geo):
        if self.arm == "stage2_global_only":
            return z_base + self.net(h_global).squeeze(1)
        if self.arm in ("stage2_riem_v1_concat", "stage2_riem_v2_concat"):
            return z_base + self.net(torch.cat([h_global, geo], dim=1)).squeeze(1)
        u_d = self.deep_enc(h_global)
        u_g = self.geo_enc(geo)
        d_deep = self.deep_out(u_d).squeeze(1)
        d_geo = self.geo_out(u_g).squeeze(1)
        gate_in = torch.cat([self.u_deep_norm(u_d), self.u_geo_norm(u_g)], dim=1)
        gate = 1.0 + 0.5 * torch.tanh(self.gate_lin(gate_in).squeeze(1))
        return z_base + d_deep + gate * d_geo


def run_fold_for_seed(
    data: dict,
    feats: dict,
    held_source: str,
    seed: int,
    device: torch.device,
    smoke: bool = False,
):
    fit_mask = (data["source"] != held_source) & (data["role"] == "T")
    val_mask = (data["source"] != held_source) & (data["role"] == "V")
    tgt_mask = (data["source"] == held_source) & (data["role"] == "V")

    fit_idx = np.flatnonzero(fit_mask)
    val_idx = np.flatnonzero(val_mask)
    tgt_idx = np.flatnonzero(tgt_mask)
    if smoke:
        pos = fit_idx[data["y"][fit_idx] == 1][:16]
        neg = fit_idx[data["y"][fit_idx] == 0][:112]
        fit_idx = np.sort(np.concatenate([pos, neg]))

    w_fit = data["wave"][fit_idx]
    m_fit = data["valid_mask"][fit_idx, None, :]
    denom = float(m_fit.sum())
    w_mean = (w_fit * m_fit).sum(axis=(0, 2)) / denom
    w_std = np.sqrt(((w_fit - w_mean[None, :, None]) ** 2 * m_fit).sum(axis=(0, 2)) / denom)
    x_all = ((data["wave"] - w_mean[None, :, None]) / w_std[None, :, None]).astype(np.float32)

    x_t = torch.as_tensor(x_all, device=device)
    y_t = torch.as_tensor(data["y"].astype(np.float32), device=device)
    bpos_t = torch.as_tensor(feats["beat_pos"], device=device)

    # ---------------- STAGE 1 (Bit-identical shared frozen Inception1D) ----------------
    set_deterministic(seed)
    s1 = Stage1Inception().to(device)
    opt1 = torch.optim.AdamW(s1.parameters(), lr=3e-4, weight_decay=1e-4)
    rng1 = np.random.default_rng(seed)
    val_sources = np.unique(data["source"][val_idx])

    def eval_s1(indices):
        s1.eval()
        out = []
        with torch.inference_mode():
            for chunk in np.array_split(indices, max(1, math.ceil(len(indices) / 128))):
                out.append(s1(x_t[chunk]).cpu().numpy())
        return np.concatenate(out)

    best_s1_ap, best_s1_ep, best_s1_state = -np.inf, 0, None
    max_ep1 = 2 if smoke else 100
    min_ep1 = 1 if smoke else 7
    for ep in range(1, max_ep1 + 1):
        s1.train()
        for batch in np.array_split(rng1.permutation(fit_idx), max(1, math.ceil(len(fit_idx) / 64))):
            opt1.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(s1(x_t[batch]), y_t[batch])
            loss.backward()
            opt1.step()
        vl = eval_s1(val_idx)
        m_ap = float(
            np.mean(
                [
                    average_precision_score(data["y"][val_idx][data["source"][val_idx] == sn], vl[data["source"][val_idx] == sn])
                    for sn in val_sources
                ]
            )
        )
        if m_ap > best_s1_ap:
            best_s1_ap, best_s1_ep = m_ap, ep
            best_s1_state = {k: v.detach().cpu().clone() for k, v in s1.state_dict().items()}
        if not smoke and ep >= min_ep1 and (ep - best_s1_ep) >= 10:
            break

    s1.load_state_dict(best_s1_state)
    s1.eval()
    for p in s1.parameters():
        p.requires_grad_(False)

    all_needed = np.sort(np.unique(np.concatenate([fit_idx, val_idx, tgt_idx])))
    z_base_all = torch.zeros(len(x_all), dtype=torch.float32, device=device)
    h_glob_all = torch.zeros((len(x_all), 256), dtype=torch.float32, device=device)
    with torch.inference_mode():
        for chunk in np.array_split(all_needed, max(1, math.ceil(len(all_needed) / 128))):
            zb, hg, _ = s1.extract_frozen(x_t[chunk], bpos_t[chunk])
            z_base_all[chunk] = zb
            h_glob_all[chunk] = hg

    # Standardize strictly on non-target T
    def std_block(arr):
        m = arr[fit_idx].mean(axis=0)
        s = np.maximum(arr[fit_idx].std(axis=0), 1e-6)
        return torch.as_tensor(((arr - m[None, :]) / s[None, :]).astype(np.float32), device=device)

    geo_map = {
        "stage2_global_only": torch.zeros((len(x_all), 1), dtype=torch.float32, device=device),
        "stage2_riem_v1_concat": std_block(feats["rec_riem_v1"]),
        "stage2_riem_v2_concat": std_block(feats["rec_riem_v2"]),
        "stage2_riem_v2_dualpath": std_block(feats["rec_riem_v2"]),
        "stage2_euc_v2_dualpath": std_block(feats["rec_euc_v2"]),
    }

    arm_outputs = {}
    v_z0 = z_base_all[val_idx].cpu().numpy()
    t_z0 = z_base_all[tgt_idx].cpu().numpy()
    temp0 = fit_temperature(v_z0, data["y"][val_idx])
    a0, b0 = fit_platt(v_z0, data["y"][val_idx])
    arm_outputs["stage1_base"] = dict(
        val_idx=val_idx,
        tgt_idx=tgt_idx,
        val_probs_raw=sigmoid_np(v_z0),
        tgt_probs_raw=sigmoid_np(t_z0),
        val_probs_temp=sigmoid_np(v_z0 / temp0),
        tgt_probs_temp=sigmoid_np(t_z0 / temp0),
        val_probs_platt=sigmoid_np(a0 * v_z0 + b0),
        tgt_probs_platt=sigmoid_np(a0 * t_z0 + b0),
        temperature=temp0,
        platt_a=a0,
        platt_b=b0,
        stage1_best_ep=best_s1_ep,
        stage2_best_ep=0,
        best_internal_val_ap=best_s1_ap,
    )
    print(
        f"[seed={seed} held={held_source} arm=stage1_base] s1_ep={best_s1_ep}/{ep} T={temp0:.3f} platt=({a0:.3f},{b0:+.3f}) "
        f"intV_AP={best_s1_ap:.4f} tgt_AP={average_precision_score(data['y'][tgt_idx], sigmoid_np(t_z0)):.4f}",
        flush=True,
    )

    for arm in ARMS[1:]:
        g_t = geo_map[arm]
        set_deterministic(seed + 40000)
        head = Stage2UpgradeHead(arm, int(g_t.shape[1])).to(device)
        opt2 = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
        rng2 = np.random.default_rng(seed + 700)

        def eval_s2(indices):
            head.eval()
            with torch.inference_mode():
                return head(z_base_all[indices], h_glob_all[indices], g_t[indices]).cpu().numpy()

        best_ap = best_s1_ap
        best_ep = 0
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        max_ep2 = 3 if smoke else 60
        for ep2 in range(1, max_ep2 + 1):
            head.train()
            for batch in np.array_split(rng2.permutation(fit_idx), max(1, math.ceil(len(fit_idx) / 64))):
                opt2.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(
                    head(z_base_all[batch], h_glob_all[batch], g_t[batch]), y_t[batch]
                )
                loss.backward()
                opt2.step()
            vl = eval_s2(val_idx)
            m_ap = float(
                np.mean(
                    [
                        average_precision_score(data["y"][val_idx][data["source"][val_idx] == sn], vl[data["source"][val_idx] == sn])
                        for sn in val_sources
                    ]
                )
            )
            if m_ap > best_ap:
                best_ap, best_ep = m_ap, ep2
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            if not smoke and ep2 >= 5 and (ep2 - best_ep) >= 10:
                break

        head.load_state_dict(best_state)
        v_z = eval_s2(val_idx)
        t_z = eval_s2(tgt_idx)
        temp = fit_temperature(v_z, data["y"][val_idx])
        pa, pb = fit_platt(v_z, data["y"][val_idx])
        arm_outputs[arm] = dict(
            val_idx=val_idx,
            tgt_idx=tgt_idx,
            val_probs_raw=sigmoid_np(v_z),
            tgt_probs_raw=sigmoid_np(t_z),
            val_probs_temp=sigmoid_np(v_z / temp),
            tgt_probs_temp=sigmoid_np(t_z / temp),
            val_probs_platt=sigmoid_np(pa * v_z + pb),
            tgt_probs_platt=sigmoid_np(pa * t_z + pb),
            temperature=temp,
            platt_a=pa,
            platt_b=pb,
            stage1_best_ep=best_s1_ep,
            stage2_best_ep=best_ep,
            best_internal_val_ap=best_ap,
        )
        print(
            f"[seed={seed} held={held_source} arm={arm}] s2_ep={best_ep}/{ep2} T={temp:.3f} platt=({pa:.3f},{pb:+.3f}) "
            f"intV_AP={best_ap:.4f} tgt_AP={average_precision_score(data['y'][tgt_idx], sigmoid_np(t_z)):.4f} "
            f"tgt_AUC={roc_auc_score(data['y'][tgt_idx], sigmoid_np(t_z)):.4f}",
            flush=True,
        )

    return arm_outputs


def delong_pvalue(y, s1, s2):
    pos = y == 1
    neg = y == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        return float("nan")
    def comps(s):
        sp = s[pos][:, None]
        sn = s[neg][None, :]
        c = (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(np.float64)
        v10 = c.mean(axis=1)
        v01 = c.mean(axis=0)
        return v10.mean(), v10, v01
    a1, v10_1, v01_1 = comps(s1)
    a2, v10_2, v01_2 = comps(s2)
    var = np.var(v10_1 - v10_2, ddof=1) / m + np.var(v01_1 - v01_2, ddof=1) / n
    if var <= 1e-18:
        return 1.0
    return float(2.0 * stats.norm.sf(abs((a1 - a2) / np.sqrt(var))))


def paired_brier_group_p(y, p1, p2, g_inv):
    n_g = int(g_inv.max() + 1)
    diff_rec = (p1 - y) ** 2 - (p2 - y) ** 2
    g_sum = np.bincount(g_inv, weights=diff_rec, minlength=n_g)
    obs = float(diff_rec.mean())
    rng = np.random.default_rng(20261123)
    signs = rng.choice([-1.0, 1.0], size=(20000, n_g))
    perm = (signs * g_sum[None, :]).sum(axis=1) / len(y)
    return obs, float((np.sum(np.abs(perm) >= abs(obs)) + 1) / (len(perm) + 1))


def paired_f1_group_p(y, pred1, pred2, g_inv, mult):
    w = mult[:, g_inv].astype(np.float64)
    tp1 = (w * (y * pred1)[None, :]).sum(axis=1)
    fp1 = (w * ((1 - y) * pred1)[None, :]).sum(axis=1)
    fn1 = (w * (y * (1 - pred1))[None, :]).sum(axis=1)
    f1_1 = np.where((2 * tp1 + fp1 + fn1) > 0, 2 * tp1 / (2 * tp1 + fp1 + fn1), 0.0)
    tp2 = (w * (y * pred2)[None, :]).sum(axis=1)
    fp2 = (w * ((1 - y) * pred2)[None, :]).sum(axis=1)
    fn2 = (w * (y * (1 - pred2))[None, :]).sum(axis=1)
    f1_2 = np.where((2 * tp2 + fp2 + fn2) > 0, 2 * tp2 / (2 * tp2 + fp2 + fn2), 0.0)
    d = f1_1 - f1_2
    return min(1.0, float(2.0 * min((np.sum(d <= 0.0) + 1) / (len(d) + 1), (np.sum(d >= 0.0) + 1) / (len(d) + 1))))


def best_f1_thresh(y, p):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t


def summarize(project_root: Path, output_dir: Path, seeds: list[int]):
    data = load_tv_data(project_root)
    cohorts = [
        ("ptb_xl", "PTB-XL", "ptb_xl"),
        ("chapman_ningbo", "Chapman-Ningbo", "chapman_ningbo"),
        ("cpsc_public", "CPSC", "cpsc_public"),
        ("cpsc_supplemental", "CPSC", "cpsc_supplemental"),
    ]
    preds_platt, val_platt = {}, {}
    preds_temp, val_temp = {}, {}
    for s in seeds:
        for held in ("PTB-XL", "Chapman-Ningbo", "CPSC"):
            for arm in ARMS:
                z = np.load(output_dir / f"seed{s}" / f"{held}__{arm}.npz")
                preds_platt[(s, held, arm)] = (z["tgt_idx"], z["tgt_probs_platt"])
                val_platt[(s, held, arm)] = (z["val_idx"], z["val_probs_platt"])
                preds_temp[(s, held, arm)] = (z["tgt_idx"], z["tgt_probs_temp"])
                val_temp[(s, held, arm)] = (z["val_idx"], z["val_probs_temp"])

    summary = {"seeds": seeds, "arms": list(ARMS), "cohorts": {}, "contrasts": {}}
    for cname, held, site_key in cohorts:
        val_idx0, _ = val_platt[(seeds[0], held, "stage1_base")]
        tgt_idx0, _ = preds_platt[(seeds[0], held, "stage1_base")]
        sub = data["site"][tgt_idx0] == site_key
        y_c = data["y"][tgt_idx0][sub]
        g_c = data["groups"][tgt_idx0][sub]
        ids_c = data["rows"][tgt_idx0][sub]
        y_val = data["y"][val_idx0]

        b_val_ens = np.mean([val_platt[(s, held, "stage1_base")][1] for s in seeds], axis=0)
        b_tgt_ens = np.mean([preds_platt[(s, held, "stage1_base")][1][sub] for s in seeds], axis=0)
        thr_sp95 = threshold_at_sp95(y_val, b_val_ens)
        k_ens = int(np.sum(b_tgt_ens >= thr_sp95))

        c_res = dict(
            n_records=int(len(y_c)),
            n_positive=int(y_c.sum()),
            n_groups=int(len(np.unique(g_c))),
            alarm_budget_K_ens=k_ens,
            arms={},
        )
        ens_platt = {}
        ens_temp = {}
        th_vopt = {}
        per_seed_scores = {arm: {} for arm in ARMS}
        for arm in ARMS:
            s_aps, s_aucs, s_br_p, s_br_t, s_f1_05, arr_p, arr_t, val_p = [], [], [], [], [], [], [], []
            for s in seeds:
                t_idx, tp = preds_platt[(s, held, arm)]
                _, tt = preds_temp[(s, held, arm)]
                _, vp = val_platt[(s, held, arm)]
                assert np.array_equal(t_idx, tgt_idx0)
                ps, ts = tp[sub], tt[sub]
                arr_p.append(ps)
                arr_t.append(ts)
                val_p.append(vp)
                per_seed_scores[arm][s] = ps
                s_aps.append(float(average_precision_score(y_c, ps)))
                s_aucs.append(float(roc_auc_score(y_c, ps)))
                s_br_p.append(float(brier_score_loss(y_c, ps)))
                s_br_t.append(float(brier_score_loss(y_c, ts)))
                s_f1_05.append(float(f1_score(y_c, (ps >= 0.5).astype(int), zero_division=0)))
            ep = np.mean(arr_p, axis=0)
            et = np.mean(arr_t, axis=0)
            evp = np.mean(val_p, axis=0)
            ens_platt[arm] = ep
            ens_temp[arm] = et
            th_vopt[arm] = best_f1_thresh(y_val, evp)
            p05 = (ep >= 0.5).astype(int)
            pt05 = (et >= 0.5).astype(int)
            pvo = (ep >= th_vopt[arm]).astype(int)
            rank_e = np.lexsort((ids_c, -ep))
            eqtp_ens = int(y_c[rank_e[:k_ens]].sum()) if k_ens > 0 else 0
            c_res["arms"][arm] = dict(
                seed_ap=s_aps,
                mean_ap=float(np.mean(s_aps)),
                ens_ap=float(average_precision_score(y_c, ep)),
                mean_auroc=float(np.mean(s_aucs)),
                ens_auroc=float(roc_auc_score(y_c, ep)),
                mean_brier_platt=float(np.mean(s_br_p)),
                ens_brier_platt=float(brier_score_loss(y_c, ep)),
                ens_brier_temp=float(brier_score_loss(y_c, et)),
                ens_f1_05_platt=float(f1_score(y_c, p05, zero_division=0)),
                ens_prec_05_platt=float(precision_score(y_c, p05, zero_division=0)),
                ens_rec_05_platt=float(recall_score(y_c, p05, zero_division=0)),
                ens_f1_05_temp=float(f1_score(y_c, pt05, zero_division=0)),
                ens_f1_vopt=float(f1_score(y_c, pvo, zero_division=0)),
                vopt_thresh=float(th_vopt[arm]),
                mean_f1_05_platt=float(np.mean(s_f1_05)),
                ens_eq_tp=eqtp_ens,
            )
        summary["cohorts"][cname] = c_res

        _, g_inv = np.unique(g_c, return_inverse=True)
        n_g = int(g_inv.max() + 1)
        rng = np.random.default_rng(20261123)
        mult = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=10000)
        arm_draws = {arm: vectorized_ap_bootstrap(y_c, ens_platt[arm], g_inv, mult) for arm in ARMS}
        assert np.allclose(
            vectorized_ap_bootstrap(y_c, ens_platt["stage1_base"], g_inv, np.ones((1, n_g)))[0],
            c_res["arms"]["stage1_base"]["ens_ap"],
            rtol=0,
            atol=1e-12,
        )

        pairs = [
            ("stage2_riem_v2_dualpath", "stage1_base"),
            ("stage2_riem_v2_dualpath", "stage2_global_only"),
            ("stage2_riem_v2_dualpath", "stage2_riem_v1_concat"),
            ("stage2_riem_v2_dualpath", "stage2_riem_v2_concat"),
            ("stage2_riem_v2_dualpath", "stage2_euc_v2_dualpath"),
            ("stage2_riem_v2_concat", "stage2_riem_v1_concat"),
            ("stage2_riem_v2_concat", "stage2_global_only"),
            ("stage2_riem_v1_concat", "stage2_global_only"),
        ]
        c_contrasts = {}
        for new_arm, ref_arm in pairs:
            diff = arm_draws[new_arm] - arm_draws[ref_arm]
            dv = diff[np.isfinite(diff)]
            p_ap_two = min(
                1.0,
                float(2.0 * min((np.sum(dv <= 0.0) + 1) / (len(dv) + 1), (np.sum(dv >= 0.0) + 1) / (len(dv) + 1))),
            )
            per_seed_d = [
                float(
                    average_precision_score(y_c, per_seed_scores[new_arm][s])
                    - average_precision_score(y_c, per_seed_scores[ref_arm][s])
                )
                for s in seeds
            ]
            d_br, p_br = paired_brier_group_p(y_c, ens_platt[new_arm], ens_platt[ref_arm], g_inv)
            p_auc = delong_pvalue(y_c, ens_platt[new_arm], ens_platt[ref_arm])
            pred_n = (ens_platt[new_arm] >= 0.5).astype(int)
            pred_r = (ens_platt[ref_arm] >= 0.5).astype(int)
            d_f05 = float(f1_score(y_c, pred_n, zero_division=0) - f1_score(y_c, pred_r, zero_division=0))
            p_f05 = paired_f1_group_p(y_c, pred_n, pred_r, g_inv, mult)
            c_contrasts[f"{new_arm}_minus_{ref_arm}"] = dict(
                delta_ap=float(c_res["arms"][new_arm]["ens_ap"] - c_res["arms"][ref_arm]["ens_ap"]),
                ci95=[float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))],
                p_ap_two_sided=p_ap_two,
                per_seed_delta_ap=per_seed_d,
                mean_seed_delta_ap=float(np.mean(per_seed_d)),
                positive_seeds=int(sum(x > 0 for x in per_seed_d)),
                delta_ens_auroc=float(c_res["arms"][new_arm]["ens_auroc"] - c_res["arms"][ref_arm]["ens_auroc"]),
                p_auroc_delong=p_auc,
                delta_ens_brier_platt=d_br,
                p_brier_perm=p_br,
                delta_ens_f1_05=d_f05,
                p_f1_05_boot=p_f05,
                delta_ens_eq_tp=int(c_res["arms"][new_arm]["ens_eq_tp"] - c_res["arms"][ref_arm]["ens_eq_tp"]),
            )
        summary["contrasts"][cname] = c_contrasts

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARIZE_OK", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--feat-cache", type=Path, required=True)
    p.add_argument("--mode", choices=("build_cache", "smoke", "train_seed", "summarize"), required=True)
    p.add_argument("--seed", type=int, default=104)
    p.add_argument("--seeds", type=int, nargs="+", default=[104, 105, 106])
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "build_cache":
        data = load_tv_data(args.project_root)
        feats = extract_v2_features(data["wave"], data["valid_mask"])
        args.feat_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.feat_cache, **{k: v for k, v in feats.items() if isinstance(v, np.ndarray)})
        print(
            f"CACHE_OK N={len(data['y'])} fallback_qrs={feats['fallback_qrs']} fallback_stt={feats['fallback_stt']} "
            f"stt_valid_rate={feats['stt_valid'].mean():.4f}",
            flush=True,
        )
        return

    if args.mode == "summarize":
        summarize(args.project_root, args.output_dir, args.seeds)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_tv_data(args.project_root)
    z = np.load(args.feat_cache)
    feats = {k: z[k] for k in z.files}

    if args.mode == "smoke":
        out_seed = args.output_dir / f"seed{args.seed}"
        out_seed.mkdir(parents=True, exist_ok=True)
        r1 = run_fold_for_seed(data, feats, "PTB-XL", args.seed, device, smoke=True)["stage2_riem_v2_dualpath"]["tgt_probs_platt"]
        r2 = run_fold_for_seed(data, feats, "PTB-XL", args.seed, device, smoke=True)["stage2_riem_v2_dualpath"]["tgt_probs_platt"]
        diff = float(np.max(np.abs(r1 - r2)))
        print(f"SMOKE_DETERMINISM_MAX_DIFF={diff:.3e}", flush=True)
        assert diff == 0.0, f"Non-deterministic output: {diff}"
        return

    if args.mode == "train_seed":
        out_seed = args.output_dir / f"seed{args.seed}"
        out_seed.mkdir(parents=True, exist_ok=True)
        receipts = []
        for held in ("PTB-XL", "Chapman-Ningbo", "CPSC"):
            res_map = run_fold_for_seed(data, feats, held, args.seed, device, smoke=False)
            for arm, res in res_map.items():
                np.savez_compressed(
                    out_seed / f"{held}__{arm}.npz",
                    val_idx=res["val_idx"],
                    tgt_idx=res["tgt_idx"],
                    val_probs_raw=res["val_probs_raw"],
                    tgt_probs_raw=res["tgt_probs_raw"],
                    val_probs_temp=res["val_probs_temp"],
                    tgt_probs_temp=res["tgt_probs_temp"],
                    val_probs_platt=res["val_probs_platt"],
                    tgt_probs_platt=res["tgt_probs_platt"],
                )
                tgt_y = data["y"][res["tgt_idx"]]
                receipts.append(
                    dict(
                        held_source=held,
                        seed=args.seed,
                        arm=arm,
                        stage1_best_ep=res["stage1_best_ep"],
                        stage2_best_ep=res["stage2_best_ep"],
                        temperature=res["temperature"],
                        platt_a=res["platt_a"],
                        platt_b=res["platt_b"],
                        best_internal_val_ap=res["best_internal_val_ap"],
                        target_ap=float(average_precision_score(tgt_y, res["tgt_probs_platt"])),
                        target_brier_platt=float(brier_score_loss(tgt_y, res["tgt_probs_platt"])),
                    )
                )
        (out_seed / "receipts.json").write_text(json.dumps(receipts, indent=2) + "\n")


if __name__ == "__main__":
    main()
