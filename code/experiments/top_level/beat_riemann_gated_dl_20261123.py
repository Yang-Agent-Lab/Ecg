"""Leave-one-source-out cross-cohort PVC validation of beat-aligned within-record Riemannian gated fusion on Inception1D."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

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

import riemann
import run_paired as frozen
from features import detect_r, highpass


SELECT = [0, 1, 6, 7, 8, 9, 10, 11]
MAX_BEATS = 32
GEO_DIM = 11
ARMS = (
    "global_base",
    "global_concat",
    "beat_wave",
    "beat_euc_gate",
    "beat_riem_shuffle",
    "beat_riem_gate",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def within_record_11d_features(mats: np.ndarray) -> np.ndarray:
    """Compute 11-dim unsupervised leave-one-out relative deviation features within one 10s record.

    mats: (M, 8, 8), either shrinkage correlation matrices C_k or matrix logs L_k.
    Returns (M, 11):
      0: log1p(median_{j != k} ||M_k - M_j||_F)
      1: log1p(||M_k - mean_{j != k} M_j||_F)
      2: feat0 - median_i(feat0_i)
      3..10: for each of 8 leads l, log1p(median_{j != k} ||(M_k - M_j)[l, :]||_2)
    """
    m = len(mats)
    diff = mats[:, None, :, :] - mats[None, :, :, :]  # (M, M, 8, 8)
    mask = ~np.eye(m, dtype=bool)

    # Full matrix Frobenius distance
    pdist = np.linalg.norm(diff.reshape(m, m, -1), axis=2)  # (M, M)
    off_diag = pdist[mask].reshape(m, m - 1)
    med_dist = np.median(off_diag, axis=1)

    flat = mats.reshape(m, -1)
    loo_mean = (flat.sum(axis=0, keepdims=True) - flat) / (m - 1)
    mean_dist = np.linalg.norm(flat - loo_mean, axis=1)

    f0 = np.log1p(med_dist)
    f1 = np.log1p(mean_dist)
    f2 = f0 - np.median(f0)

    # Lead-wise row L2 deviation (M, M, 8)
    lead_dist = np.linalg.norm(diff, axis=3)  # (M, M, 8)
    lead_off = lead_dist[mask].reshape(m, m - 1, 8)
    lead_med = np.log1p(np.median(lead_off, axis=1))  # (M, 8)

    return np.concatenate([np.column_stack((f0, f1, f2)), lead_med], axis=1).astype(np.float32)


def load_tv_data(project_root: Path):
    """Load strictly frozen T and V splits for the 3 parent sources (4 reporting cohorts). Never accesses E."""
    data_root = project_root / frozen.DATA_ROOT_REL
    with (data_root / "records.csv").open(encoding="utf-8") as handle:
        metadata = list(csv.DictReader(handle))

    parts = []
    for cohort in ("ptb_xl", "chapman_ningbo", "cpsc_public"):
        source, split, sha = frozen.DATASETS[cohort]
        _, path, train, valid, waves, masks, labels, known, _, _, _ = frozen.verify_inputs(
            project_root, source, split, sha
        )
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for role, selected in (("T", train), ("V", valid)):
            rows = np.asarray(sorted(selected), dtype=np.int64)
            assert np.all(known[rows, 0] == 1)
            groups, sites = [], []
            for row in rows:
                meta = metadata[row]
                record = meta["record_id"]
                if source == "CPSC":
                    prefix = "restored_file_sha256:"
                    evidence = meta["source_identity_evidence"]
                    assert evidence.startswith(prefix)
                    group = evidence[len(prefix):]
                    assert record[0] in "AQ" and record[1:].isdigit()
                    site = "cpsc_public" if record[0] == "A" else "cpsc_supplemental"
                elif source == "Chapman-Ningbo":
                    assert record.startswith("JS") and 1 <= int(record[2:]) <= 45551
                    group = meta["patient_group"]
                    site = "chapman_ningbo"
                else:
                    group, site = meta["patient_group"], "ptb_xl"
                groups.append(group)
                sites.append(site)
            assert set(groups) == set(manifest["splits"][role]["group_keys"]), source
            parts.append(
                (
                    rows,
                    labels[rows, 0].astype(np.int64),
                    np.repeat(source, len(rows)),
                    np.asarray(groups),
                    np.asarray(sites),
                    np.repeat(role, len(rows)),
                    np.asarray(waves[rows], dtype=np.float32),
                    np.asarray(masks[rows], dtype=np.float32),
                )
            )
    rows, y, source, groups, site, role, wave, valid_mask = [np.concatenate(c) for c in zip(*parts)]
    assert len(np.unique(rows)) == len(rows) and np.isin(y, [0, 1]).all()
    return dict(
        rows=rows,
        y=y,
        source=source,
        groups=groups,
        site=site,
        role=role,
        wave=wave,
        valid_mask=valid_mask,
    )


def extract_beat_tensors(waves: np.ndarray, valid_masks: np.ndarray):
    """Extract unsupervised R-peaks and within-record 11d Riemannian & Euclidean beat deviations for all T/V records."""
    n = len(waves)
    beat_pos = np.zeros((n, MAX_BEATS), dtype=np.int64)
    beat_mask = np.zeros((n, MAX_BEATS), dtype=np.float32)
    beat_riem = np.zeros((n, MAX_BEATS, GEO_DIM), dtype=np.float32)
    beat_euc = np.zeros((n, MAX_BEATS, GEO_DIM), dtype=np.float32)
    geo_valid = np.zeros(n, dtype=np.float32)
    n_beats_raw = np.zeros(n, dtype=np.int32)
    fallback_count = 0

    for i in range(n):
        vl = int(valid_masks[i].sum())
        vl = max(min(vl, 1000), 30)
        xf = highpass(waves[i], vl)[SELECT]
        peaks = detect_r(xf, vl)
        peaks = peaks[(peaks >= 10) & (peaks <= vl - 15)]

        valid_peaks = []
        valid_corrs = []
        if len(peaks) >= 3:
            snippets = xf[:, peaks[:, None] + np.arange(-10, 15)].transpose(1, 0, 2)  # (M, 8, 25)
            centered = snippets - snippets.mean(axis=2, keepdims=True)
            norm = np.linalg.norm(centered, axis=2, keepdims=True)
            good = (norm > 0).all(axis=(1, 2)) & np.isfinite(norm).all(axis=(1, 2))
            if good.sum() >= 3:
                valid_peaks = peaks[good]
                normalized = centered[good] / norm[good]
                valid_corrs = 0.95 * (normalized @ normalized.transpose(0, 2, 1)) + 0.05 * np.eye(8)

        if len(valid_peaks) >= 3:
            if len(valid_peaks) > MAX_BEATS:
                # Deterministic evenly spaced subsample if > 32 beats in 10s (rare >192 bpm)
                take = np.linspace(0, len(valid_peaks) - 1, MAX_BEATS).round().astype(int)
                valid_peaks = valid_peaks[take]
                valid_corrs = valid_corrs[take]
            m = len(valid_peaks)
            log_corrs = riemann.logm(valid_corrs)
            f_riem = within_record_11d_features(log_corrs)
            f_euc = within_record_11d_features(valid_corrs)
            beat_pos[i, :m] = valid_peaks
            beat_mask[i, :m] = 1.0
            beat_riem[i, :m] = f_riem
            beat_euc[i, :m] = f_euc
            geo_valid[i] = 1.0
            n_beats_raw[i] = m
        else:
            fallback_count += 1
            m = 5
            fb_pos = np.linspace(15, max(vl - 20, 20), m).round().astype(int)
            beat_pos[i, :m] = fb_pos
            beat_mask[i, :m] = 1.0
            geo_valid[i] = 0.0
            n_beats_raw[i] = m

    assert np.isfinite(beat_riem).all() and np.isfinite(beat_euc).all()
    # Record-level summary of Riemannian beat deviations (for global_concat baseline): mean + max over valid beats = 22d
    rec_riem_summary = np.zeros((n, GEO_DIM * 2), dtype=np.float32)
    for i in range(n):
        m = int(beat_mask[i].sum())
        if geo_valid[i] > 0.5 and m > 0:
            sub = beat_riem[i, :m]
            rec_riem_summary[i, :GEO_DIM] = sub.mean(axis=0)
            rec_riem_summary[i, GEO_DIM:] = sub.max(axis=0)
    return dict(
        beat_pos=beat_pos,
        beat_mask=beat_mask,
        beat_riem=beat_riem,
        beat_euc=beat_euc,
        rec_riem_summary=rec_riem_summary,
        geo_valid=geo_valid,
        n_beats=n_beats_raw,
        fallback_count=fallback_count,
    )


def make_deranged_beats(beat_feat: np.ndarray, beat_mask: np.ndarray, seed: int) -> np.ndarray:
    """Deterministically permute beat geometry features within each record with zero fixed points (derangement)."""
    rng = np.random.default_rng(seed)
    out = beat_feat.copy()
    for i in range(len(beat_feat)):
        m = int(beat_mask[i].sum())
        if m < 2:
            continue
        # Cyclic shift by a random k in [1, m-1] guarantees a strict derangement (no beat keeps its own feature)
        shift = int(rng.integers(1, m))
        idx = (np.arange(m) + shift) % m
        assert np.all(idx != np.arange(m))
        out[i, :m] = beat_feat[i, idx]
    return out


class InceptionBlock(nn.Module):
    def __init__(self, ni: int):
        super().__init__()
        self.bottle = nn.Conv1d(ni, 32, 1, bias=False)
        self.conv = nn.ModuleList([nn.Conv1d(32, 32, k, padding=k // 2, bias=False) for k in (39, 19, 9)])
        self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(ni, 32, 1, bias=False))
        self.bn = nn.BatchNorm1d(128)

    def forward(self, x):
        b = self.bottle(x)
        return F.relu(self.bn(torch.cat([f(b) for f in self.conv] + [self.pool(x)], dim=1)))


class InceptionBackbone(nn.Module):
    """Exact frozen Inception1D backbone preserving 1000-step temporal resolution."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([InceptionBlock(12 if i == 0 else 128) for i in range(6)])
        self.shortcuts = nn.ModuleList(
            [nn.Sequential(nn.Conv1d(i, 128, 1, bias=False), nn.BatchNorm1d(128)) for i in (12, 128)]
        )

    def forward(self, x):
        r = x
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i % 3 == 2:
                x = F.relu(x + self.shortcuts[i // 3](r))
                r = x
        return x  # (B, 128, 1000)


class PVCModel(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.backbone = InceptionBackbone()
        if arm == "global_base":
            self.head = nn.Sequential(
                nn.BatchNorm1d(256),
                nn.Dropout(0.25),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.BatchNorm1d(128),
                nn.Dropout(0.5),
                nn.Linear(128, 1),
            )
        elif arm == "global_concat":
            self.head = nn.Sequential(
                nn.BatchNorm1d(256 + GEO_DIM * 2),
                nn.Dropout(0.25),
                nn.Linear(256 + GEO_DIM * 2, 128),
                nn.ReLU(),
                nn.BatchNorm1d(128),
                nn.Dropout(0.5),
                nn.Linear(128, 1),
            )
        elif arm == "beat_wave":
            self.beat_norm = nn.LayerNorm(256)
            self.attn = nn.Sequential(nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 1))
            self.beat_cls = nn.Sequential(
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 1),
            )
            self.bag_head = nn.Sequential(
                nn.LayerNorm(256),
                nn.Dropout(0.25),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, 1),
            )
        elif arm in ("beat_euc_gate", "beat_riem_shuffle", "beat_riem_gate"):
            self.beat_norm = nn.LayerNorm(256)
            # Geometry encoder + zero-initialized multiplicative FiLM/MFID modulation
            self.geo_enc = nn.Sequential(
                nn.Linear(GEO_DIM, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.GELU(),
            )
            self.film = nn.Linear(64, 512)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

            self.attn = nn.Sequential(nn.Linear(256 + 64, 64), nn.Tanh(), nn.Linear(64, 1))
            self.beat_cls = nn.Sequential(
                nn.Linear(256 + 64, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 1),
            )
            self.bag_head = nn.Sequential(
                nn.LayerNorm(256 + 64),
                nn.Dropout(0.25),
                nn.Linear(256 + 64, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, 1),
            )
        else:
            raise ValueError(arm)

        # Register beat neighborhood offsets [-10, +15) -> 25 steps
        self.register_buffer("offsets", torch.arange(-10, 15, dtype=torch.long))

    def pool_beats(self, feat: torch.Tensor, beat_pos: torch.Tensor) -> torch.Tensor:
        """Extract beat-aligned [mean, max] pooled features (B, M, 256) from temporal map (B, 128, 1000)."""
        b, c, t = feat.shape
        m = beat_pos.shape[1]
        idx = (beat_pos.unsqueeze(-1) + self.offsets.view(1, 1, -1)).clamp(0, t - 1)  # (B, M, 25)
        flat_idx = idx.reshape(b, m * 25).unsqueeze(1).expand(b, c, m * 25)
        gathered = torch.gather(feat, 2, flat_idx).reshape(b, c, m, 25)  # (B, C, M, 25)
        h_mean = gathered.mean(dim=-1).transpose(1, 2)  # (B, M, C)
        h_max = gathered.amax(dim=-1).transpose(1, 2)  # (B, M, C)
        return torch.cat([h_max, h_mean], dim=-1)  # (B, M, 256)

    def forward(self, x, beat_pos, beat_mask, beat_geo, rec_geo):
        feat = self.backbone(x)  # (B, 128, 1000)
        if self.arm == "global_base":
            h = torch.cat([feat.amax(-1), feat.mean(-1)], dim=1)
            return self.head(h).squeeze(1)
        if self.arm == "global_concat":
            h = torch.cat([feat.amax(-1), feat.mean(-1), rec_geo], dim=1)
            return self.head(h).squeeze(1)

        hb = self.beat_norm(self.pool_beats(feat, beat_pos))  # (B, M, 256)
        if self.arm == "beat_wave":
            fused = hb
        else:
            g_emb = self.geo_enc(beat_geo)  # (B, M, 64)
            gamma, beta = self.film(g_emb).chunk(2, dim=-1)
            hb_mod = (1.0 + torch.tanh(gamma)) * hb + beta
            fused = torch.cat([hb_mod, g_emb], dim=-1)  # (B, M, 320)

        attn_logits = self.attn(fused).squeeze(-1)  # (B, M)
        attn_logits = attn_logits.masked_fill(beat_mask < 0.5, -1e9)
        weights = torch.softmax(attn_logits, dim=1)  # (B, M)
        bag = (weights.unsqueeze(-1) * fused).sum(dim=1)  # (B, D)

        # Combine attention-pooled bag logit with max-beat logit (LogSumExp smooth max over valid beats)
        beat_logits = self.beat_cls(fused).squeeze(-1)  # (B, M)
        beat_logits_masked = beat_logits.masked_fill(beat_mask < 0.5, -1e9)
        max_beat_logit = beat_logits_masked.amax(dim=1)
        bag_logit = self.bag_head(bag).squeeze(1)
        return 0.5 * bag_logit + 0.5 * max_beat_logit


def set_deterministic(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_and_eval_one(
    data: dict,
    beats: dict,
    held_source: str,
    seed: int,
    arm: str,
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
        # Stratified-ish smoke subset keeping both classes
        pos = fit_idx[data["y"][fit_idx] == 1][:16]
        neg = fit_idx[data["y"][fit_idx] == 0][:112]
        fit_idx = np.sort(np.concatenate([pos, neg]))

    # Fit waveform normalization strictly on training sources T
    w_fit = data["wave"][fit_idx]
    m_fit = data["valid_mask"][fit_idx, None, :]
    denom = float(m_fit.sum())
    w_mean = (w_fit * m_fit).sum(axis=(0, 2)) / denom
    w_std = np.sqrt(((w_fit - w_mean[None, :, None]) ** 2 * m_fit).sum(axis=(0, 2)) / denom)
    assert np.isfinite(w_std).all() and (w_std > 0).all()
    x_all = ((data["wave"] - w_mean[None, :, None]) / w_std[None, :, None]).astype(np.float32)

    # Choose geometry tensor for this arm & fit standardization strictly on training T valid beats
    if arm == "beat_euc_gate":
        raw_beat_geo = beats["beat_euc"]
    elif arm == "beat_riem_shuffle":
        raw_beat_geo = make_deranged_beats(beats["beat_riem"], beats["beat_mask"], seed=seed * 1000 + 17)
    else:
        raw_beat_geo = beats["beat_riem"]

    fit_bmask = beats["beat_mask"][fit_idx] > 0.5
    fit_geo_rows = raw_beat_geo[fit_idx][fit_bmask]
    g_mean = fit_geo_rows.mean(axis=0)
    g_std = np.maximum(fit_geo_rows.std(axis=0), 1e-6)
    norm_beat_geo = ((raw_beat_geo - g_mean[None, None, :]) / g_std[None, None, :]) * beats["beat_mask"][:, :, None]
    norm_beat_geo = norm_beat_geo.astype(np.float32)

    # Record-level summary normalization strictly on training T
    r_mean = beats["rec_riem_summary"][fit_idx].mean(axis=0)
    r_std = np.maximum(beats["rec_riem_summary"][fit_idx].std(axis=0), 1e-6)
    norm_rec_geo = ((beats["rec_riem_summary"] - r_mean[None, :]) / r_std[None, :]).astype(np.float32)

    # Shared backbone initialization across arms for identical (held_source, seed)
    set_deterministic(seed)
    base_backbone = InceptionBackbone()
    base_state = {k: v.detach().clone() for k, v in base_backbone.state_dict().items()}

    set_deterministic(seed + 10000)
    model = PVCModel(arm).to(device)
    model.backbone.load_state_dict(base_state)

    x_t = torch.as_tensor(x_all, device=device)
    y_t = torch.as_tensor(data["y"].astype(np.float32), device=device)
    bpos_t = torch.as_tensor(beats["beat_pos"], device=device)
    bmask_t = torch.as_tensor(beats["beat_mask"], device=device)
    bgeo_t = torch.as_tensor(norm_beat_geo, device=device)
    rgeo_t = torch.as_tensor(norm_rec_geo, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    def predict_indices(indices: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        with torch.inference_mode():
            for chunk in np.array_split(indices, max(1, math.ceil(len(indices) / 128))):
                logits = model(x_t[chunk], bpos_t[chunk], bmask_t[chunk], bgeo_t[chunk], rgeo_t[chunk])
                out.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(out)

    rng = np.random.default_rng(seed)
    max_epochs = 2 if smoke else 100
    min_epochs = 1 if smoke else 7
    patience = 10
    best_val_ap = -np.inf
    best_epoch = 0
    best_state = None
    val_sources = np.unique(data["source"][val_idx])

    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(fit_idx)
        for batch in np.array_split(order, max(1, math.ceil(len(order) / 64))):
            opt.zero_grad(set_to_none=True)
            logits = model(x_t[batch], bpos_t[batch], bmask_t[batch], bgeo_t[batch], rgeo_t[batch])
            loss = F.binary_cross_entropy_with_logits(logits, y_t[batch])
            loss.backward()
            opt.step()

        val_probs = predict_indices(val_idx)
        val_aps = []
        for sname in val_sources:
            sm = data["source"][val_idx] == sname
            val_aps.append(float(average_precision_score(data["y"][val_idx][sm], val_probs[sm])))
        mean_val_ap = float(np.mean(val_aps))
        if mean_val_ap > best_val_ap:
            best_val_ap = mean_val_ap
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if not smoke and epoch >= min_epochs and (epoch - best_epoch) >= patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    val_probs = predict_indices(val_idx)
    tgt_probs = predict_indices(tgt_idx)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return dict(
        held_source=held_source,
        seed=seed,
        arm=arm,
        best_epoch=best_epoch,
        actual_epochs=epoch,
        best_internal_val_ap=best_val_ap,
        n_params=int(n_params),
        val_idx=val_idx,
        val_probs=val_probs,
        tgt_idx=tgt_idx,
        tgt_probs=tgt_probs,
    )


def run_seed_worker(project_root: Path, output_dir: Path, seed: int, smoke: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_tv_data(project_root)
    cache_path = output_dir / "beat_cache.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        beats = {k: z[k] for k in z.files}
        beats["fallback_count"] = int(beats["fallback_count"])
    else:
        beats = extract_beat_tensors(data["wave"], data["valid_mask"])
        tmp = output_dir / f"beat_cache.tmp.{os.getpid()}.npz"
        np.savez_compressed(tmp, **beats)
        tmp.replace(cache_path)

    held_sources = ["PTB-XL", "Chapman-Ningbo", "CPSC"]
    if smoke:
        held_sources = ["PTB-XL"]

    out_seed = output_dir / f"seed{seed}"
    out_seed.mkdir(parents=True, exist_ok=True)
    receipts = []
    for held in held_sources:
        for arm in ARMS:
            res = train_and_eval_one(data, beats, held, seed, arm, device, smoke=smoke)
            stem = out_seed / f"{held}__{arm}.npz"
            np.savez_compressed(
                stem,
                val_idx=res["val_idx"],
                val_probs=res["val_probs"],
                tgt_idx=res["tgt_idx"],
                tgt_probs=res["tgt_probs"],
            )
            tgt_y = data["y"][res["tgt_idx"]]
            tgt_ap = float(average_precision_score(tgt_y, res["tgt_probs"]))
            tgt_auc = float(roc_auc_score(tgt_y, res["tgt_probs"]))
            rec = dict(
                held_source=held,
                seed=seed,
                arm=arm,
                best_epoch=res["best_epoch"],
                actual_epochs=res["actual_epochs"],
                best_internal_val_ap=res["best_internal_val_ap"],
                n_params=res["n_params"],
                target_ap=tgt_ap,
                target_auroc=tgt_auc,
                fallback_records=int(beats["fallback_count"]),
            )
            receipts.append(rec)
            print(
                f"[seed={seed} held={held} arm={arm}] best_ep={res['best_epoch']}/{res['actual_epochs']} "
                f"intV_AP={res['best_internal_val_ap']:.4f} tgt_AP={tgt_ap:.4f} tgt_AUC={tgt_auc:.4f}",
                flush=True,
            )
    (out_seed / "receipts.json").write_text(json.dumps(receipts, indent=2) + "\n")


def threshold_at_sp95(y: np.ndarray, p: np.ndarray) -> float:
    neg_scores = np.sort(p[y == 0])
    if len(neg_scores) == 0:
        return 0.5
    idx = min(len(neg_scores) - 1, int(math.ceil(0.95 * len(neg_scores))) - 1)
    return float(neg_scores[idx])


def grouped_paired_bootstrap_ap(y, p_new, p_ref, groups, n_boot=5000, seed=20261123):
    uniq_g = np.unique(groups)
    g_members = [np.flatnonzero(groups == g) for g in uniq_g]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        chosen = rng.integers(len(g_members), size=len(g_members))
        ix = np.concatenate([g_members[c] for c in chosen])
        yi = y[ix]
        if yi.min() == yi.max():
            continue
        diffs.append(float(average_precision_score(yi, p_new[ix]) - average_precision_score(yi, p_ref[ix])))
    diffs = np.asarray(diffs)
    return dict(
        delta_ap=float(average_precision_score(y, p_new) - average_precision_score(y, p_ref)),
        ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        valid_draws=int(len(diffs)),
        p_one_sided=float((np.sum(diffs <= 0.0) + 1) / (len(diffs) + 1)),
    )


def summarize(project_root: Path, output_dir: Path, seeds: list[int]):
    data = load_tv_data(project_root)
    cohorts = [
        ("ptb_xl", "PTB-XL", "ptb_xl"),
        ("chapman_ningbo", "Chapman-Ningbo", "chapman_ningbo"),
        ("cpsc_public", "CPSC", "cpsc_public"),
        ("cpsc_supplemental", "CPSC", "cpsc_supplemental"),
    ]

    summary = {"seeds": seeds, "arms": list(ARMS), "cohorts": {}, "contrasts": {}}
    # Load all predictions
    preds = {}
    val_preds = {}
    for s in seeds:
        for held in ("PTB-XL", "Chapman-Ningbo", "CPSC"):
            for arm in ARMS:
                z = np.load(output_dir / f"seed{s}" / f"{held}__{arm}.npz")
                preds[(s, held, arm)] = (z["tgt_idx"], z["tgt_probs"])
                val_preds[(s, held, arm)] = (z["val_idx"], z["val_probs"])

    for cname, held, site_key in cohorts:
        # Determine reference K (alarm budget) from beat_wave at internal-V Sp95 threshold, per seed & averaged
        c_res = {"arms": {}}
        ens_scores = {}
        per_seed_scores = {arm: {} for arm in ARMS}
        ref_site_mask = None
        y_c = None
        g_c = None
        ids_c = None

        # First compute K per seed and ensemble K from beat_wave
        val_idx0, _ = val_preds[(seeds[0], held, "beat_wave")]
        tgt_idx0, _ = preds[(seeds[0], held, "beat_wave")]
        sub = data["site"][tgt_idx0] == site_key
        y_c = data["y"][tgt_idx0][sub]
        g_c = data["groups"][tgt_idx0][sub]
        ids_c = data["rows"][tgt_idx0][sub]

        # Ensemble beat_wave internal V score for Sp95 threshold -> K
        bw_val_ens = np.mean([val_preds[(s, held, "beat_wave")][1] for s in seeds], axis=0)
        bw_tgt_ens = np.mean([preds[(s, held, "beat_wave")][1][sub] for s in seeds], axis=0)
        thr_bw_ens = threshold_at_sp95(data["y"][val_idx0], bw_val_ens)
        k_ens = int(np.sum(bw_tgt_ens >= thr_bw_ens))
        k_per_seed = {}
        for s in seeds:
            thr_s = threshold_at_sp95(data["y"][val_idx0], val_preds[(s, held, "beat_wave")][1])
            k_per_seed[s] = int(np.sum(preds[(s, held, "beat_wave")][1][sub] >= thr_s))

        c_res["n_records"] = int(len(y_c))
        c_res["n_positive"] = int(y_c.sum())
        c_res["n_groups"] = int(len(np.unique(g_c)))
        c_res["alarm_budget_K_ens"] = k_ens
        c_res["alarm_budget_K_per_seed"] = k_per_seed

        for arm in ARMS:
            seed_aps, seed_aucs, seed_briers, seed_eqtp, seed_f1s = [], [], [], [], []
            arrs = []
            for s in seeds:
                t_idx, t_p = preds[(s, held, arm)]
                assert np.array_equal(t_idx, tgt_idx0)
                p_sub = t_p[sub]
                arrs.append(p_sub)
                per_seed_scores[arm][s] = p_sub
                seed_aps.append(float(average_precision_score(y_c, p_sub)))
                seed_aucs.append(float(roc_auc_score(y_c, p_sub)))
                seed_briers.append(float(brier_score_loss(y_c, p_sub)))
                seed_f1s.append(float(f1_score(y_c, p_sub >= 0.5, zero_division=0)))
                rank = np.lexsort((ids_c, -p_sub))
                seed_eqtp.append(int(y_c[rank[: k_per_seed[s]]].sum()) if k_per_seed[s] > 0 else 0)
            ens_p = np.mean(arrs, axis=0)
            ens_scores[arm] = ens_p
            rank_e = np.lexsort((ids_c, -ens_p))
            eqtp_ens = int(y_c[rank_e[:k_ens]].sum()) if k_ens > 0 else 0
            c_res["arms"][arm] = dict(
                seed_ap=seed_aps,
                mean_ap=float(np.mean(seed_aps)),
                std_ap=float(np.std(seed_aps, ddof=1)) if len(seed_aps) > 1 else 0.0,
                ens_ap=float(average_precision_score(y_c, ens_p)),
                mean_auroc=float(np.mean(seed_aucs)),
                ens_auroc=float(roc_auc_score(y_c, ens_p)),
                mean_brier=float(np.mean(seed_briers)),
                mean_f1_05=float(np.mean(seed_f1s)),
                mean_eq_tp=float(np.mean(seed_eqtp)),
                seed_eq_tp=seed_eqtp,
                ens_eq_tp=eqtp_ens,
            )
        summary["cohorts"][cname] = c_res

        # Key paired contrasts
        pairs = [
            ("beat_riem_gate", "global_base"),
            ("beat_riem_gate", "beat_wave"),
            ("beat_riem_gate", "global_concat"),
            ("beat_riem_gate", "beat_riem_shuffle"),
            ("beat_riem_gate", "beat_euc_gate"),
            ("beat_wave", "global_base"),
            ("global_concat", "global_base"),
        ]
        c_contrasts = {}
        for new_arm, ref_arm in pairs:
            boot = grouped_paired_bootstrap_ap(y_c, ens_scores[new_arm], ens_scores[ref_arm], g_c)
            per_seed_delta = [
                float(
                    average_precision_score(y_c, per_seed_scores[new_arm][s])
                    - average_precision_score(y_c, per_seed_scores[ref_arm][s])
                )
                for s in seeds
            ]
            boot["per_seed_delta_ap"] = per_seed_delta
            boot["mean_seed_delta_ap"] = float(np.mean(per_seed_delta))
            boot["positive_seeds"] = int(sum(d > 0 for d in per_seed_delta))
            boot["delta_ens_eq_tp"] = int(
                c_res["arms"][new_arm]["ens_eq_tp"] - c_res["arms"][ref_arm]["ens_eq_tp"]
            )
            boot["delta_mean_eq_tp"] = float(
                c_res["arms"][new_arm]["mean_eq_tp"] - c_res["arms"][ref_arm]["mean_eq_tp"]
            )
            c_contrasts[f"{new_arm}_minus_{ref_arm}"] = boot
        summary["contrasts"][cname] = c_contrasts

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "train_seed", "summarize"), required=True)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--seeds", type=int, nargs="+", default=[91, 92, 93])
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        # Verify cache build + 6 arms CUDA smoke + determinism + derangement non-fixed-point check
        run_seed_worker(args.project_root, args.output_dir, args.seed, smoke=True)
        # Re-run beat_riem_gate once more to confirm exact deterministic reproduction
        data = load_tv_data(args.project_root)
        z = np.load(args.output_dir / "beat_cache.npz")
        beats = {k: z[k] for k in z.files}
        beats["fallback_count"] = int(beats["fallback_count"])
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        r2 = train_and_eval_one(data, beats, "PTB-XL", args.seed, "beat_riem_gate", dev, smoke=True)
        r1 = np.load(args.output_dir / f"seed{args.seed}" / "PTB-XL__beat_riem_gate.npz")["tgt_probs"]
        max_det_diff = float(np.max(np.abs(r1 - r2["tgt_probs"])))
        print(f"SMOKE_DETERMINISM_MAX_DIFF={max_det_diff:.3e}", flush=True)
        assert max_det_diff == 0.0, f"Non-deterministic output: {max_det_diff}"
    elif args.mode == "train_seed":
        run_seed_worker(args.project_root, args.output_dir, args.seed, smoke=False)
    elif args.mode == "summarize":
        summarize(args.project_root, args.output_dir, args.seeds)


if __name__ == "__main__":
    main()
