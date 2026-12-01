"""6-seed multi-family baselines & cross-architecture plug-in validation (frozen dev T/V LOSO 3-fold / 4-cohort)."""

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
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

from features import detect_r, highpass
from beat_riemann_gated_dl_20261123 import (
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
DL_ARCHS = ("bigru", "convtran", "mamba1d")
DL_SUBARMS = ("stage1_base", "stage2_global_only", "riem_morph40_only")
CPU_ARMS = ("hgb_basic_only", "hgb_basic_riem40", "minirocket_linear", "minirocket_plus_riem40")
ALL_ARMS = list(CPU_ARMS) + [f"{arch}__{sub}" for arch in DL_ARCHS for sub in DL_SUBARMS]

FAMILY_BASE_ARM = {
    "hgb": "hgb_basic_only",
    "minirocket": "minirocket_linear",
    "bigru": "bigru__stage1_base",
    "convtran": "convtran__stage1_base",
    "mamba1d": "mamba1d__stage1_base",
}
ARM_TO_FAMILY = {
    "hgb_basic_only": "hgb",
    "hgb_basic_riem40": "hgb",
    "minirocket_linear": "minirocket",
    "minirocket_plus_riem40": "minirocket",
    "bigru__stage1_base": "bigru",
    "bigru__stage2_global_only": "bigru",
    "bigru__riem_morph40_only": "bigru",
    "convtran__stage1_base": "convtran",
    "convtran__stage2_global_only": "convtran",
    "convtran__riem_morph40_only": "convtran",
    "mamba1d__stage1_base": "mamba1d",
    "mamba1d__stage2_global_only": "mamba1d",
    "mamba1d__riem_morph40_only": "mamba1d",
}
BASIC16_NAMES = (
    "hr_bpm", "rr_mean_s", "rr_std_s", "rr_rmssd_s", "rr_cv", "rr_min_ratio", "rr_max_ratio", "rr_iqr_s",
    "qrs_rms_mean", "qrs_rms_std", "qrs_rms_max_ratio", "qrs_ptp_mean", "qrs_ptp_std", "qrs_ptp_max_ratio",
    "lead_rms_spread", "sig_rms_whole",
)


def set_full_deterministic(seed: int):
    set_deterministic(seed)
    if torch.cuda.is_available():
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_savez(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def macro_val_ap(y_val, val_src, val_sources, scores) -> float:
    return float(np.mean([average_precision_score(y_val[val_src == sn], scores[val_src == sn]) for sn in val_sources]))


def standardize_waves_on_fit(data: dict, fit_idx: np.ndarray) -> np.ndarray:
    w_fit = data["wave"][fit_idx]
    m_fit = data["valid_mask"][fit_idx, None, :]
    denom = float(m_fit.sum())
    w_mean = (w_fit * m_fit).sum(axis=(0, 2)) / denom
    w_std = np.sqrt(((w_fit - w_mean[None, :, None]) ** 2 * m_fit).sum(axis=(0, 2)) / denom)
    assert np.isfinite(w_std).all() and (w_std > 0).all()
    return ((data["wave"] - w_mean[None, :, None]) / w_std[None, :, None]).astype(np.float32)


def get_fold_indices(data: dict, held_source: str, smoke: bool = False):
    fit_idx = np.flatnonzero((data["source"] != held_source) & (data["role"] == "T"))
    val_idx = np.flatnonzero((data["source"] != held_source) & (data["role"] == "V"))
    tgt_idx = np.flatnonzero((data["source"] == held_source) & (data["role"] == "V"))
    if smoke:
        fit_idx = np.sort(np.concatenate([fit_idx[data["y"][fit_idx] == 1][:16], fit_idx[data["y"][fit_idx] == 0][:112]]))
    return fit_idx, val_idx, tgt_idx


def extract_basic16_features(waves: np.ndarray, valid_masks: np.ndarray):
    n = len(waves)
    feats = np.zeros((n, 16), dtype=np.float32)
    fallback_count = 0
    for i in range(n):
        vl = max(min(int(valid_masks[i].sum()), 1000), 30)
        xf = highpass(waves[i], vl)[SELECT]
        peaks = detect_r(xf, vl)
        if len(peaks) >= 2:
            rr = np.diff(peaks).astype(np.float64) / 100.0
            rr_med, rr_mean, rr_std = float(np.median(rr)), float(np.mean(rr)), float(np.std(rr))
            rr_rmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) >= 2 else 0.0
            rr_cv = rr_std / max(rr_mean, 1e-3)
            rr_min_ratio = float(np.min(rr)) / max(rr_med, 1e-3)
            rr_max_ratio = float(np.max(rr)) / max(rr_med, 1e-3)
            rr_iqr = float(np.percentile(rr, 75) - np.percentile(rr, 25))
            hr_bpm = 60.0 / max(rr_med, 0.15)
        else:
            fallback_count += 1
            hr_bpm, rr_mean, rr_std, rr_rmssd, rr_cv, rr_min_ratio, rr_max_ratio, rr_iqr = 60.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0

        sig_rms_whole = float(np.sqrt(np.mean(xf[:, :vl] ** 2)))
        qrs_peaks = peaks[(peaks >= 10) & (peaks <= vl - 15)]
        if len(qrs_peaks) >= 1:
            sn = xf[:, qrs_peaks[:, None] + np.arange(-10, 15)].transpose(1, 0, 2)
            ptp = sn.max(axis=2) - sn.min(axis=2)
            rms = np.sqrt(np.mean(sn ** 2, axis=2))
            beat_ptp, beat_rms = ptp.mean(axis=1), rms.mean(axis=1)
            lead_rms_med = np.median(rms, axis=0)
            qrs_rms_mean, qrs_rms_std = float(np.mean(beat_rms)), float(np.std(beat_rms))
            qrs_rms_max_ratio = float(np.max(beat_rms)) / (float(np.median(beat_rms)) + 1e-6)
            qrs_ptp_mean, qrs_ptp_std = float(np.mean(beat_ptp)), float(np.std(beat_ptp))
            qrs_ptp_max_ratio = float(np.max(beat_ptp)) / (float(np.median(beat_ptp)) + 1e-6)
            lead_rms_spread = float(np.std(lead_rms_med)) / (float(np.mean(lead_rms_med)) + 1e-6)
        else:
            whole_ptp = float(np.mean(xf[:, :vl].max(axis=1) - xf[:, :vl].min(axis=1)))
            qrs_rms_mean, qrs_rms_std, qrs_rms_max_ratio = sig_rms_whole, 0.0, 1.0
            qrs_ptp_mean, qrs_ptp_std, qrs_ptp_max_ratio, lead_rms_spread = whole_ptp, 0.0, 1.0, 0.0

        feats[i] = np.asarray([
            hr_bpm, rr_mean, rr_std, rr_rmssd, rr_cv, rr_min_ratio, rr_max_ratio, rr_iqr,
            qrs_rms_mean, qrs_rms_std, qrs_rms_max_ratio, qrs_ptp_mean, qrs_ptp_std, qrs_ptp_max_ratio,
            lead_rms_spread, sig_rms_whole,
        ], dtype=np.float32)
    assert np.isfinite(feats).all()
    return feats, fallback_count


def load_or_build_basic16(data: dict, cache_path: Path | None):
    if cache_path is not None and cache_path.exists():
        z = np.load(cache_path)
        return z["basic16"], int(z["fallback_count"])
    feats, fb = extract_basic16_features(data["wave"], data["valid_mask"])
    if cache_path is not None:
        atomic_savez(cache_path, basic16=feats, fallback_count=np.int32(fb))
    return feats, fb


def run_hgb_arm(x_raw, data, fit_idx, val_idx, tgt_idx, seed, smoke=False):
    scaler = StandardScaler()
    x_fit = scaler.fit_transform(x_raw[fit_idx]).astype(np.float32)
    x_val = scaler.transform(x_raw[val_idx]).astype(np.float32)
    x_tgt = scaler.transform(x_raw[tgt_idx]).astype(np.float32)
    y_fit, y_val = data["y"][fit_idx], data["y"][val_idx]
    val_src = data["source"][val_idx]
    val_sources = np.unique(val_src)

    grid = [(15, 1.0)] if smoke else [(mln, l2) for mln in (15, 31) for l2 in (0.1, 1.0, 10.0)]
    max_iter = 20 if smoke else 300
    best_ap, best_v_z, best_t_z, best_meta = -np.inf, None, None, {}
    for cfg_idx, (mln, l2) in enumerate(grid):
        clf = HistGradientBoostingClassifier(
            max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=mln, min_samples_leaf=20,
            l2_regularization=l2, max_features=0.8, early_stopping=False, random_state=seed + cfg_idx * 1000,
        )
        clf.fit(x_fit, y_fit)
        best_it_ap, best_it_idx, best_it_vz = -np.inf, 0, None
        for it_idx, vz in enumerate(clf.staged_decision_function(x_val), start=1):
            vz_1d = np.asarray(vz, dtype=np.float64)
            m_ap = macro_val_ap(y_val, val_src, val_sources, vz_1d)
            if m_ap > best_it_ap:
                best_it_ap, best_it_idx, best_it_vz = m_ap, it_idx, vz_1d
        if best_it_ap > best_ap:
            best_ap, best_v_z = best_it_ap, best_it_vz
            for it_idx, tz in enumerate(clf.staged_decision_function(x_tgt), start=1):
                if it_idx == best_it_idx:
                    best_t_z = np.asarray(tz, dtype=np.float64)
                    break
            best_meta = dict(max_leaf_nodes=mln, l2=l2, best_iter=best_it_idx, best_val_ap=best_it_ap)
    temp = fit_temperature(best_v_z, y_val)
    return dict(
        val_idx=val_idx, tgt_idx=tgt_idx, val_probs_cal=sigmoid_np(best_v_z / temp),
        tgt_probs_cal=sigmoid_np(best_t_z / temp), temperature=float(temp),
        stage1_best_ep=int(best_meta["best_iter"]), stage2_best_ep=0, meta=best_meta,
    )


def make_minirocket(seed: int, num_kernels: int = 2000, n_jobs: int = 4):
    try:
        from aeon.transformations.collection.convolution_based import MiniRocketMultivariate as MR
        cls_name = "aeon.MiniRocketMultivariate"
    except ImportError:
        from aeon.transformations.collection.convolution_based import MiniRocket as MR
        cls_name = "aeon.MiniRocket"
    params = inspect.signature(MR.__init__).parameters
    kw = {"random_state": seed}
    kw["num_kernels" if "num_kernels" in params else "n_kernels"] = num_kernels
    if "n_jobs" in params:
        kw["n_jobs"] = n_jobs
    return MR(**kw), cls_name


def _fit_logreg_on_val(x_fit, y_fit, x_val, y_val, val_src, val_sources, x_tgt, seed, c_grid):
    scaler = StandardScaler()
    xf = scaler.fit_transform(x_fit).astype(np.float64)
    xv = scaler.transform(x_val).astype(np.float64)
    xt = scaler.transform(x_tgt).astype(np.float64)
    best_ap, best_c, best_vz, best_tz = -np.inf, None, None, None
    for c_val in c_grid:
        clf = LogisticRegression(C=c_val, penalty="l2", solver="lbfgs", max_iter=1000, random_state=seed)
        clf.fit(xf, y_fit)
        vz = clf.decision_function(xv).astype(np.float64)
        m_ap = macro_val_ap(y_val, val_src, val_sources, vz)
        if m_ap > best_ap:
            best_ap, best_c, best_vz = m_ap, c_val, vz
            best_tz = clf.decision_function(xt).astype(np.float64)
    temp = fit_temperature(best_vz, y_val)
    return dict(
        val_probs_cal=sigmoid_np(best_vz / temp), tgt_probs_cal=sigmoid_np(best_tz / temp),
        temperature=float(temp), best_c=float(best_c), best_val_ap=float(best_ap),
    )


def run_minirocket_pair(data, riem40, held_source, seed, n_jobs=4, smoke=False):
    fit_idx, val_idx, tgt_idx = get_fold_indices(data, held_source, smoke=smoke)
    x_all = standardize_waves_on_fit(data, fit_idx)
    mr, cls_name = make_minirocket(seed=seed, num_kernels=252 if smoke else 2000, n_jobs=n_jobs)
    mr.fit(np.ascontiguousarray(x_all[fit_idx], dtype=np.float32))
    z_fit = np.asarray(mr.transform(np.ascontiguousarray(x_all[fit_idx], dtype=np.float32)), dtype=np.float32)
    z_val = np.asarray(mr.transform(np.ascontiguousarray(x_all[val_idx], dtype=np.float32)), dtype=np.float32)
    z_tgt = np.asarray(mr.transform(np.ascontiguousarray(x_all[tgt_idx], dtype=np.float32)), dtype=np.float32)
    y_fit, y_val = data["y"][fit_idx], data["y"][val_idx]
    val_src = data["source"][val_idx]
    val_sources = np.unique(val_src)
    c_grid = [1e-2, 1.0] if smoke else [1e-3, 1e-2, 1e-1, 1.0, 10.0]

    res_lin = _fit_logreg_on_val(z_fit, y_fit, z_val, y_val, val_src, val_sources, z_tgt, seed, c_grid)
    res_plus = _fit_logreg_on_val(
        np.concatenate([z_fit, riem40[fit_idx]], axis=1), y_fit,
        np.concatenate([z_val, riem40[val_idx]], axis=1), y_val, val_src, val_sources,
        np.concatenate([z_tgt, riem40[tgt_idx]], axis=1), seed, c_grid,
    )
    out = {}
    for arm_name, r in (("minirocket_linear", res_lin), ("minirocket_plus_riem40", res_plus)):
        out[arm_name] = dict(
            val_idx=val_idx, tgt_idx=tgt_idx, val_probs_cal=r["val_probs_cal"], tgt_probs_cal=r["tgt_probs_cal"],
            temperature=r["temperature"], stage1_best_ep=0, stage2_best_ep=0,
            meta=dict(best_c=r["best_c"], best_val_ap=r["best_val_ap"], mr_class=cls_name, n_mr_feats=int(z_fit.shape[1])),
        )
    return out


class Stage1BiGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, 5, stride=2, padding=2, bias=False), nn.BatchNorm1d(128), nn.GELU(),
        )
        self.gru = nn.GRU(128, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.25), nn.Linear(256, 1))

    def forward_features(self, x):
        out, _ = self.gru(self.stem(x).transpose(1, 2))
        return torch.cat([out.amax(dim=1), out.mean(dim=1)], dim=1)

    def forward(self, x):
        return self.head(self.forward_features(x)).squeeze(1)

    def extract_frozen(self, x):
        hg = self.forward_features(x)
        return self.head(hg).squeeze(1), hg


class Stage1ConvTran(nn.Module):
    def __init__(self, seq_len: int = 125):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, 5, stride=2, padding=2, bias=False), nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm1d(128), nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, 128))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.post_norm = nn.LayerNorm(128)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.25), nn.Linear(256, 1))

    def forward_features(self, x):
        h = self.stem(x).transpose(1, 2)
        out = self.post_norm(self.encoder(h + self.pos_emb[:, : h.shape[1], :]))
        return torch.cat([out.amax(dim=1), out.mean(dim=1)], dim=1)

    def forward(self, x):
        return self.head(self.forward_features(x)).squeeze(1)

    def extract_frozen(self, x):
        hg = self.forward_features(x)
        return self.head(hg).squeeze(1), hg


class SelectiveSSMBlock(nn.Module):
    def __init__(self, d_model=128, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.dt_rank = max(16, d_model // 8)
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, padding=d_conv - 1, groups=self.d_inner, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        with torch.no_grad():
            dt_init = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), self.d_inner))
            self.dt_proj.bias.copy_(dt_init + torch.log(-torch.expm1(-dt_init)))
        a_init = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D_skip = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        bsz, seq_len, _ = x.shape
        x_branch, z_gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        xc = F.silu(self.conv1d(x_branch.transpose(1, 2))[..., :seq_len].transpose(1, 2))
        dt_raw, b_in, c_in = torch.split(self.x_proj(xc), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt_raw))
        a_neg = -torch.exp(self.A_log)
        dA = torch.exp(torch.clamp(dt.unsqueeze(-1) * a_neg.view(1, 1, self.d_inner, self.d_state), min=-20.0, max=0.0))
        dBx = (dt * xc).unsqueeze(-1) * b_in.unsqueeze(2)
        h = torch.zeros((bsz, self.d_inner, self.d_state), device=x.device, dtype=x.dtype)
        ys = []
        for a_t, bx_t, c_t in zip(dA.unbind(dim=1), dBx.unbind(dim=1), c_in.unbind(dim=1)):
            h = a_t * h + bx_t
            ys.append((h * c_t.unsqueeze(1)).sum(dim=-1))
        y = (torch.stack(ys, dim=1) + xc * self.D_skip.view(1, 1, -1)) * F.silu(z_gate)
        return x + self.dropout(self.out_proj(y))


class Stage1Mamba1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, 5, stride=2, padding=2, bias=False), nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm1d(128), nn.GELU(),
        )
        self.blocks = nn.Sequential(SelectiveSSMBlock(), SelectiveSSMBlock())
        self.post_norm = nn.LayerNorm(128)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.25), nn.Linear(256, 1))

    def forward_features(self, x):
        out = self.post_norm(self.blocks(self.stem(x).transpose(1, 2)))
        return torch.cat([out.amax(dim=1), out.mean(dim=1)], dim=1)

    def forward(self, x):
        return self.head(self.forward_features(x)).squeeze(1)

    def extract_frozen(self, x):
        hg = self.forward_features(x)
        return self.head(hg).squeeze(1), hg


def build_stage1_model(arch: str) -> nn.Module:
    return {"bigru": Stage1BiGRU, "convtran": Stage1ConvTran, "mamba1d": Stage1Mamba1D}[arch]()


def run_dl_arch_fold_for_seed(arch, data, riem40, held_source, seed, device, frozen_dir=None, smoke=False):
    fit_idx, val_idx, tgt_idx = get_fold_indices(data, held_source, smoke=smoke)
    x_all = standardize_waves_on_fit(data, fit_idx)
    x_t = torch.as_tensor(x_all, device=device)
    y_t = torch.as_tensor(data["y"].astype(np.float32), device=device)
    val_src, y_val = data["source"][val_idx], data["y"][val_idx]
    val_sources = np.unique(val_src)

    cache_s1 = (frozen_dir / f"s1_{arch}_seed{seed}_{held_source}.npz") if frozen_dir is not None else None
    if cache_s1 is not None and cache_s1.exists() and not smoke:
        z1 = np.load(cache_s1)
        z_base_all = torch.as_tensor(z1["z_base_all"], device=device)
        h_glob_all = torch.as_tensor(z1["h_glob_all"], device=device)
        best_s1_ap, best_s1_ep = float(z1["best_s1_ap"]), int(z1["best_s1_ep"])
    else:
        set_full_deterministic(seed)
        s1 = build_stage1_model(arch).to(device)
        opt1 = torch.optim.AdamW(s1.parameters(), lr=3e-4, weight_decay=1e-4)
        rng1 = np.random.default_rng(seed)

        def eval_s1(indices):
            s1.eval()
            with torch.inference_mode():
                return np.concatenate([s1(x_t[c]).cpu().numpy() for c in np.array_split(indices, max(1, math.ceil(len(indices) / 128)))])

        best_s1_ap, best_s1_ep, best_s1_state = -np.inf, 0, None
        max_ep1, min_ep1 = (2, 1) if smoke else (100, 7)
        for ep in range(1, max_ep1 + 1):
            s1.train()
            for batch in np.array_split(rng1.permutation(fit_idx), max(1, math.ceil(len(fit_idx) / 64))):
                opt1.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(s1(x_t[batch]), y_t[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(s1.parameters(), 1.0)
                opt1.step()
            m_ap = macro_val_ap(y_val, val_src, val_sources, eval_s1(val_idx))
            if m_ap > best_s1_ap:
                best_s1_ap, best_s1_ep = m_ap, ep
                best_s1_state = {k: v.detach().cpu().clone() for k, v in s1.state_dict().items()}
            if not smoke and ep >= min_ep1 and (ep - best_s1_ep) >= 10:
                break

        s1.load_state_dict(best_s1_state)
        s1.eval()
        all_needed = np.sort(np.unique(np.concatenate([fit_idx, val_idx, tgt_idx])))
        z_base_all = torch.zeros(len(x_all), dtype=torch.float32, device=device)
        h_glob_all = torch.zeros((len(x_all), 256), dtype=torch.float32, device=device)
        with torch.inference_mode():
            for chunk in np.array_split(all_needed, max(1, math.ceil(len(all_needed) / 128))):
                zb, hg = s1.extract_frozen(x_t[chunk])
                z_base_all[chunk], h_glob_all[chunk] = zb, hg
        if cache_s1 is not None:
            atomic_savez(
                cache_s1, z_base_all=z_base_all.cpu().numpy(), h_glob_all=h_glob_all.cpu().numpy(),
                best_s1_ap=np.float32(best_s1_ap), best_s1_ep=np.int32(best_s1_ep),
            )

    m_f = riem40[fit_idx].mean(axis=0)
    s_f = np.maximum(riem40[fit_idx].std(axis=0), 1e-6)
    riem40_std = torch.as_tensor(((riem40 - m_f[None, :]) / s_f[None, :]).astype(np.float32), device=device)

    arm_outputs = {}
    v_z0, t_z0 = z_base_all[val_idx].cpu().numpy(), z_base_all[tgt_idx].cpu().numpy()
    temp0 = fit_temperature(v_z0, y_val)
    arm_outputs[f"{arch}__stage1_base"] = dict(
        val_idx=val_idx, tgt_idx=tgt_idx, val_probs_cal=sigmoid_np(v_z0 / temp0),
        tgt_probs_cal=sigmoid_np(t_z0 / temp0), temperature=float(temp0), stage1_best_ep=best_s1_ep, stage2_best_ep=0,
    )

    for subarm in ("stage2_global_only", "riem_morph40_only"):
        x_in_all = h_glob_all if subarm == "stage2_global_only" else torch.cat([h_glob_all, riem40_std], dim=1)
        set_full_deterministic(seed + 40000)
        head = SingleConcatHead(int(x_in_all.shape[1])).to(device)
        opt2 = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
        rng2 = np.random.default_rng(seed + 700)

        def eval_s2(indices):
            head.eval()
            with torch.inference_mode():
                return head(z_base_all[indices], x_in_all[indices]).cpu().numpy()

        best_ap, best_ep = best_s1_ap, 0
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        for ep2 in range(1, (3 if smoke else 60) + 1):
            head.train()
            for batch in np.array_split(rng2.permutation(fit_idx), max(1, math.ceil(len(fit_idx) / 64))):
                opt2.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(head(z_base_all[batch], x_in_all[batch]), y_t[batch]).backward()
                opt2.step()
            m_ap = macro_val_ap(y_val, val_src, val_sources, eval_s2(val_idx))
            if m_ap > best_ap:
                best_ap, best_ep = m_ap, ep2
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            if not smoke and ep2 >= 5 and (ep2 - best_ep) >= 10:
                break

        head.load_state_dict(best_state)
        v_z, t_z = eval_s2(val_idx), eval_s2(tgt_idx)
        temp = fit_temperature(v_z, y_val)
        arm_outputs[f"{arch}__{subarm}"] = dict(
            val_idx=val_idx, tgt_idx=tgt_idx, val_probs_cal=sigmoid_np(v_z / temp),
            tgt_probs_cal=sigmoid_np(t_z / temp), temperature=float(temp), stage1_best_ep=best_s1_ep, stage2_best_ep=best_ep,
        )
    return arm_outputs


def save_arm_npz(out_seed: Path, held: str, arm: str, res: dict):
    atomic_savez(
        out_seed / f"{held}__{arm}.npz", val_idx=res["val_idx"], tgt_idx=res["tgt_idx"],
        val_probs_cal=res["val_probs_cal"], tgt_probs_cal=res["tgt_probs_cal"],
        temperature=np.float32(res["temperature"]), stage1_best_ep=np.int32(res["stage1_best_ep"]),
        stage2_best_ep=np.int32(res["stage2_best_ep"]),
    )


def run_smoke(data, riem40, output_dir, seed, device, mr_jobs):
    smoke_dir = output_dir / "smoke_tmp"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    basic16, _ = extract_basic16_features(data["wave"], data["valid_mask"])
    held = "PTB-XL"
    fit_idx, val_idx, tgt_idx = get_fold_indices(data, held, smoke=True)
    passes = [{}, {}]
    for p_idx in (0, 1):
        passes[p_idx]["hgb_basic_only"] = run_hgb_arm(basic16, data, fit_idx, val_idx, tgt_idx, seed, smoke=True)
        passes[p_idx]["hgb_basic_riem40"] = run_hgb_arm(np.concatenate([basic16, riem40], axis=1), data, fit_idx, val_idx, tgt_idx, seed, smoke=True)
        passes[p_idx].update(run_minirocket_pair(data, riem40, held, seed, n_jobs=mr_jobs, smoke=True))
        for arch in DL_ARCHS:
            passes[p_idx].update(run_dl_arch_fold_for_seed(arch, data, riem40, held, seed, device, frozen_dir=smoke_dir / f"frozen_s1_{arch}_p{p_idx}", smoke=True))
    max_diff = 0.0
    for arm in ALL_ARMS:
        d = float(np.max(np.abs(passes[0][arm]["tgt_probs_cal"] - passes[1][arm]["tgt_probs_cal"])))
        max_diff = max(max_diff, d)
        assert d == 0.0, f"Non-deterministic arm {arm}: {d}"
    for arch in DL_ARCHS:
        z0 = np.load(smoke_dir / f"frozen_s1_{arch}_p0" / f"s1_{arch}_seed{seed}_{held}.npz")
        z1 = np.load(smoke_dir / f"frozen_s1_{arch}_p1" / f"s1_{arch}_seed{seed}_{held}.npz")
        for k in ("z_base_all", "h_glob_all"):
            assert float(np.max(np.abs(z0[k] - z1[k]))) == 0.0
    print(f"SMOKE_DETERMINISM_MAX_DIFF={max_diff:.3e}", flush=True)


def run_train_cpu(data, riem40, output_dir, seeds, mr_jobs, resume):
    basic16, _ = load_or_build_basic16(data, output_dir / "basic16_cache.npz")
    x_hgb_riem = np.concatenate([basic16, riem40], axis=1)
    for seed in seeds:
        out_seed = output_dir / f"seed{seed}"
        out_seed.mkdir(parents=True, exist_ok=True)
        for held in HELD_SOURCES:
            fit_idx, val_idx, tgt_idx = get_fold_indices(data, held, smoke=False)
            for arm_name, x_mat in (("hgb_basic_only", basic16), ("hgb_basic_riem40", x_hgb_riem)):
                if resume and (out_seed / f"{held}__{arm_name}.npz").exists():
                    continue
                save_arm_npz(out_seed, held, arm_name, run_hgb_arm(x_mat, data, fit_idx, val_idx, tgt_idx, seed, smoke=False))
            if not (resume and (out_seed / f"{held}__minirocket_linear.npz").exists() and (out_seed / f"{held}__minirocket_plus_riem40.npz").exists()):
                for arm_name, res in run_minirocket_pair(data, riem40, held, seed, n_jobs=mr_jobs, smoke=False).items():
                    save_arm_npz(out_seed, held, arm_name, res)
        print(f"CPU_SEED_DONE {seed}", flush=True)


def run_train_dl(data, riem40, output_dir, seeds, archs, device, resume):
    for seed in seeds:
        out_seed = output_dir / f"seed{seed}"
        out_seed.mkdir(parents=True, exist_ok=True)
        for arch in archs:
            frozen_dir = output_dir / f"frozen_s1_{arch}"
            for held in HELD_SOURCES:
                if resume and (frozen_dir / f"s1_{arch}_seed{seed}_{held}.npz").exists() and all((out_seed / f"{held}__{arch}__{sub}.npz").exists() for sub in DL_SUBARMS):
                    continue
                for arm_name, res in run_dl_arch_fold_for_seed(arch, data, riem40, held, seed, device, frozen_dir=frozen_dir, smoke=False).items():
                    save_arm_npz(out_seed, held, arm_name, res)
            print(f"DL_DONE seed={seed} arch={arch}", flush=True)


def summarize(project_root: Path, output_dir: Path, seeds: list[int]):
    data = load_tv_data(project_root)
    cohorts = [("ptb_xl", "PTB-XL", "ptb_xl"), ("chapman_ningbo", "Chapman-Ningbo", "chapman_ningbo"), ("cpsc_public", "CPSC", "cpsc_public"), ("cpsc_supplemental", "CPSC", "cpsc_supplemental")]
    preds, val_preds = {}, {}
    for s in seeds:
        for held in HELD_SOURCES:
            for arm in ALL_ARMS:
                z = np.load(output_dir / f"seed{s}" / f"{held}__{arm}.npz")
                preds[(s, held, arm)] = (z["tgt_idx"], z["tgt_probs_cal"])
                val_preds[(s, held, arm)] = (z["val_idx"], z["val_probs_cal"])

    pairs = [
        ("hgb_basic_riem40", "hgb_basic_only"),
        ("minirocket_plus_riem40", "minirocket_linear"),
        ("bigru__riem_morph40_only", "bigru__stage1_base"),
        ("bigru__riem_morph40_only", "bigru__stage2_global_only"),
        ("bigru__stage2_global_only", "bigru__stage1_base"),
        ("convtran__riem_morph40_only", "convtran__stage1_base"),
        ("convtran__riem_morph40_only", "convtran__stage2_global_only"),
        ("convtran__stage2_global_only", "convtran__stage1_base"),
        ("mamba1d__riem_morph40_only", "mamba1d__stage1_base"),
        ("mamba1d__riem_morph40_only", "mamba1d__stage2_global_only"),
        ("mamba1d__stage2_global_only", "mamba1d__stage1_base"),
    ]
    summary = {
        "batch_id": "20261124-multi-family-baselines-6seed",
        "seeds": seeds,
        "arms": ALL_ARMS,
        "notes": {
            "xecg_status": "xECG unavailable on LJ (no outbound internet Errno 101 and no local HF weights).",
            "minirocket_input": "Standardized 12x1000 waveforms, MiniRocketMultivariate(num_kernels=2000).",
            "basic16_features": list(BASIC16_NAMES),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
        "cohorts": {}, "contrasts": {},
    }
    pool_y, pool_g, pool_ids = [], [], []
    pool_ens = {arm: [] for arm in ALL_ARMS}
    pool_seed = {arm: {s: [] for s in seeds} for arm in ALL_ARMS}
    pool_k_by_fam = {fam: 0 for fam in FAMILY_BASE_ARM}

    def eval_block(cname, y_c, g_c, ids_c, k_by_fam, ens_map, per_seed_map):
        k_top5 = max(1, int(round(0.05 * len(y_c))))
        c_res = dict(n_records=int(len(y_c)), n_positive=int(y_c.sum()), n_groups=int(len(np.unique(g_c))), alarm_budget_K_by_family={k: int(v) for k, v in k_by_fam.items()}, alarm_budget_K_top5pct=k_top5, arms={})
        for arm in ALL_ARMS:
            ep = ens_map[arm]
            p05 = (ep >= 0.5).astype(int)
            rank_e = np.lexsort((ids_c, -ep))
            k_fam = int(k_by_fam[ARM_TO_FAMILY[arm]])
            s_aps = [float(average_precision_score(y_c, per_seed_map[arm][s])) for s in seeds]
            c_res["arms"][arm] = dict(
                seed_ap=s_aps, mean_ap=float(np.mean(s_aps)), std_ap=float(np.std(s_aps, ddof=1)),
                ens_ap=float(average_precision_score(y_c, ep)), ens_auroc=float(roc_auc_score(y_c, ep)),
                ens_brier=float(brier_score_loss(y_c, ep)), ens_f1_05=float(f1_score(y_c, p05, zero_division=0)),
                ens_prec_05=float(precision_score(y_c, p05, zero_division=0)), ens_rec_05=float(recall_score(y_c, p05, zero_division=0)),
                ens_eq_tp=int(y_c[rank_e[:k_fam]].sum()) if k_fam > 0 else 0,
                ens_eq_tp_top5pct=int(y_c[rank_e[:k_top5]].sum()) if k_top5 > 0 else 0,
            )
        summary["cohorts"][cname] = c_res
        _, g_inv = np.unique(g_c, return_inverse=True)
        n_g = int(g_inv.max() + 1)
        mult = np.random.default_rng(20261123).multinomial(n_g, np.full(n_g, 1.0 / n_g), size=10000)
        arm_draws = {arm: vectorized_ap_bootstrap(y_c, ens_map[arm], g_inv, mult) for arm in ALL_ARMS}
        c_contrasts = {}
        for new_arm, ref_arm in pairs:
            diff = arm_draws[new_arm] - arm_draws[ref_arm]
            dv = diff[np.isfinite(diff)]
            p_ap = min(1.0, float(2.0 * min((np.sum(dv <= 0.0) + 1) / (len(dv) + 1), (np.sum(dv >= 0.0) + 1) / (len(dv) + 1))))
            per_seed_d = [float(average_precision_score(y_c, per_seed_map[new_arm][s]) - average_precision_score(y_c, per_seed_map[ref_arm][s])) for s in seeds]
            d_br, p_br = paired_brier_group_p(y_c, ens_map[new_arm], ens_map[ref_arm], g_inv)
            p_auc = delong_pvalue(y_c, ens_map[new_arm], ens_map[ref_arm])
            pn, pr = (ens_map[new_arm] >= 0.5).astype(int), (ens_map[ref_arm] >= 0.5).astype(int)
            c_contrasts[f"{new_arm}_minus_{ref_arm}"] = dict(
                delta_ap=float(c_res["arms"][new_arm]["ens_ap"] - c_res["arms"][ref_arm]["ens_ap"]),
                ci95=[float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))], p_ap_two_sided=p_ap,
                per_seed_delta_ap=per_seed_d, mean_seed_delta_ap=float(np.mean(per_seed_d)),
                positive_seeds=int(sum(x > 0 for x in per_seed_d)), n_seeds=len(seeds),
                delta_auroc=float(c_res["arms"][new_arm]["ens_auroc"] - c_res["arms"][ref_arm]["ens_auroc"]),
                p_auroc_delong=p_auc, delta_brier=d_br, p_brier_perm=p_br,
                delta_f1_05=float(f1_score(y_c, pn, zero_division=0) - f1_score(y_c, pr, zero_division=0)),
                p_f1_05=paired_f1_group_p(y_c, pn, pr, g_inv, mult),
                delta_eq_tp=int(c_res["arms"][new_arm]["ens_eq_tp"] - c_res["arms"][ref_arm]["ens_eq_tp"]),
            )
        summary["contrasts"][cname] = c_contrasts

    for cname, held, site_key in cohorts:
        val_idx0, _ = val_preds[(seeds[0], held, ALL_ARMS[0])]
        tgt_idx0, _ = preds[(seeds[0], held, ALL_ARMS[0])]
        sub = data["site"][tgt_idx0] == site_key
        y_c, g_c, ids_c = data["y"][tgt_idx0][sub], np.array([f"{cname}::{x}" for x in data["groups"][tgt_idx0][sub]]), data["rows"][tgt_idx0][sub]
        y_val = data["y"][val_idx0]
        k_by_fam = {}
        for fam, base_arm in FAMILY_BASE_ARM.items():
            thr_sp95 = threshold_at_sp95(y_val, np.mean([val_preds[(s, held, base_arm)][1] for s in seeds], axis=0))
            k_by_fam[fam] = int(np.sum(np.mean([preds[(s, held, base_arm)][1][sub] for s in seeds], axis=0) >= thr_sp95))
        ens_map, per_seed_map = {}, {arm: {} for arm in ALL_ARMS}
        for arm in ALL_ARMS:
            arr = []
            for s in seeds:
                p_sub = preds[(s, held, arm)][1][sub]
                per_seed_map[arm][s] = p_sub
                arr.append(p_sub)
            ens_map[arm] = np.mean(arr, axis=0)
        eval_block(cname, y_c, g_c, ids_c, k_by_fam, ens_map, per_seed_map)
        if cname != "cpsc_supplemental":
            pool_y.append(y_c); pool_g.append(g_c); pool_ids.append(ids_c)
            for fam in FAMILY_BASE_ARM: pool_k_by_fam[fam] += k_by_fam[fam]
            for arm in ALL_ARMS:
                pool_ens[arm].append(ens_map[arm])
                for s in seeds: pool_seed[arm][s].append(per_seed_map[arm][s])

    eval_block("pooled_3main", np.concatenate(pool_y), np.concatenate(pool_g), np.concatenate(pool_ids), pool_k_by_fam,
               {arm: np.concatenate(pool_ens[arm]) for arm in ALL_ARMS},
               {arm: {s: np.concatenate(pool_seed[arm][s]) for s in seeds} for arm in ALL_ARMS})
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARIZE_OK", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--shrink-cache", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "train_cpu", "train_dl", "summarize"), required=True)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105, 106])
    p.add_argument("--archs", type=str, nargs="+", default=list(DL_ARCHS), choices=list(DL_ARCHS))
    p.add_argument("--mr-jobs", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "summarize":
        summarize(args.project_root, args.output_dir, args.seeds); return
    data = load_tv_data(args.project_root)
    riem40 = np.load(args.shrink_cache)["riem_full40_s20"].astype(np.float32)
    if args.mode == "smoke":
        run_smoke(data, riem40, args.output_dir, args.seed, torch.device("cuda" if torch.cuda.is_available() else "cpu"), args.mr_jobs)
    elif args.mode == "train_cpu":
        run_train_cpu(data, riem40, args.output_dir, args.seeds, args.mr_jobs, args.resume)
    elif args.mode == "train_dl":
        run_train_dl(data, riem40, args.output_dir, args.seeds, args.archs, torch.device("cuda" if torch.cuda.is_available() else "cpu"), args.resume)


if __name__ == "__main__":
    main()
