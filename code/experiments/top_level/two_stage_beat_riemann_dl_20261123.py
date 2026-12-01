"""Two-stage decoupled beat-aligned within-record Riemannian gated residual fusion on frozen Inception1D."""

import argparse
import json
import math
import os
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
    roc_auc_score,
)

from beat_riemann_gated_dl_20261123 import (
    GEO_DIM,
    InceptionBackbone,
    load_tv_data,
    make_deranged_beats,
    set_deterministic,
    threshold_at_sp95,
)
from dual_stream_beat_riemann_dl_20261123 import vectorized_ap_bootstrap


ARMS = (
    "stage1_base",
    "stage2_global_concat",
    "stage2_beat_wave",
    "stage2_beat_euc_gate",
    "stage2_beat_riem_shuffle",
    "stage2_beat_riem_gate",
)


class Stage1Inception(nn.Module):
    """Standard frozen-architecture Inception1D waveform backbone + global head."""

    def __init__(self):
        super().__init__()
        self.backbone = InceptionBackbone()
        self.head = nn.Sequential(
            nn.BatchNorm1d(256),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )
        self.register_buffer("offsets", torch.arange(-10, 15, dtype=torch.long))

    def forward(self, x):
        feat = self.backbone(x)
        h_global = torch.cat([feat.amax(-1), feat.mean(-1)], dim=1)
        return self.head(h_global).squeeze(1)

    @torch.inference_mode()
    def extract_frozen(self, x, beat_pos):
        feat = self.backbone(x)  # (B, 128, 1000)
        h_global = torch.cat([feat.amax(-1), feat.mean(-1)], dim=1)  # (B, 256)
        z_base = self.head(h_global).squeeze(1)  # (B,)

        b, c, t = feat.shape
        m = beat_pos.shape[1]
        idx = (beat_pos.unsqueeze(-1) + self.offsets.view(1, 1, -1)).clamp(0, t - 1)
        flat_idx = idx.reshape(b, m * 25).unsqueeze(1).expand(b, c, m * 25)
        gathered = torch.gather(feat, 2, flat_idx).reshape(b, c, m, 25)
        hb = torch.cat([gathered.amax(dim=-1).transpose(1, 2), gathered.mean(dim=-1).transpose(1, 2)], dim=-1)
        return z_base, h_global, hb


class Stage2ResidualHead(nn.Module):
    """Lightweight strongly-regularized residual head operating strictly on frozen Stage 1 features."""

    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        if arm == "stage2_global_concat":
            self.net = nn.Sequential(
                nn.LayerNorm(256 + GEO_DIM * 2),
                nn.Dropout(0.35),
                nn.Linear(256 + GEO_DIM * 2, 64),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        elif arm == "stage2_beat_wave":
            self.beat_proj = nn.Sequential(
                nn.LayerNorm(256),
                nn.Dropout(0.35),
                nn.Linear(256, 64),
                nn.GELU(),
            )
            self.attn_v = nn.Linear(64, 32)
            self.attn_u = nn.Linear(64, 32)
            self.attn_w = nn.Linear(32, 1)
            self.out_head = nn.Sequential(
                nn.LayerNorm(64),
                nn.Dropout(0.35),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.out_head[-1].weight)
            nn.init.zeros_(self.out_head[-1].bias)
        elif arm in ("stage2_beat_euc_gate", "stage2_beat_riem_shuffle", "stage2_beat_riem_gate"):
            self.beat_proj = nn.Sequential(
                nn.LayerNorm(256),
                nn.Dropout(0.35),
                nn.Linear(256, 64),
                nn.GELU(),
            )
            self.geo_enc = nn.Sequential(
                nn.Linear(GEO_DIM, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Linear(32, 32),
                nn.GELU(),
            )
            # Zero-initialized multiplicative FiLM/MFID interaction (64-dim beat features modulated by 32-dim geometry)
            self.film = nn.Linear(32, 128)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

            # Gated attention over beats driven jointly by modulated waveform + geometry
            self.attn_v = nn.Linear(64 + 32, 32)
            self.attn_u = nn.Linear(64 + 32, 32)
            self.attn_w = nn.Linear(32, 1)

            self.out_head = nn.Sequential(
                nn.LayerNorm(64 + 32),
                nn.Dropout(0.35),
                nn.Linear(64 + 32, 1),
            )
            nn.init.zeros_(self.out_head[-1].weight)
            nn.init.zeros_(self.out_head[-1].bias)
        else:
            raise ValueError(arm)

    def forward(self, z_base, h_global, hb, beat_mask, beat_geo, rec_geo):
        if self.arm == "stage2_global_concat":
            delta = self.net(torch.cat([h_global, rec_geo], dim=1)).squeeze(1)
            return z_base + delta

        h = self.beat_proj(hb)  # (B, M, 64)
        if self.arm == "stage2_beat_wave":
            b_feat = h
        else:
            g = self.geo_enc(beat_geo)  # (B, M, 32)
            gamma, beta = self.film(g).chunk(2, dim=-1)
            h_mod = (1.0 + torch.tanh(gamma)) * h + beta
            b_feat = torch.cat([h_mod, g], dim=-1)  # (B, M, 96)

        a_logits = self.attn_w(torch.tanh(self.attn_v(b_feat)) * torch.sigmoid(self.attn_u(b_feat))).squeeze(-1)
        a_logits = a_logits.masked_fill(beat_mask < 0.5, -1e9)
        w = torch.softmax(a_logits, dim=1)
        bag = (w.unsqueeze(-1) * b_feat).sum(dim=1)
        delta = self.out_head(bag).squeeze(1)
        return z_base + delta


def fit_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fit single scalar temperature T > 0 on internal validation logits by minimizing NLL."""
    lv = torch.as_tensor(logits_val, dtype=torch.float64)
    yv = torch.as_tensor(y_val, dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=50)

    def closure():
        opt.zero_grad()
        t = torch.exp(log_t).clamp(0.1, 10.0)
        loss = F.binary_cross_entropy_with_logits(lv / t, yv)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.1, 10.0).item())


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def run_fold_for_seed(
    data: dict,
    beats: dict,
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

    # Waveform standardization strictly on non-target T
    w_fit = data["wave"][fit_idx]
    m_fit = data["valid_mask"][fit_idx, None, :]
    denom = float(m_fit.sum())
    w_mean = (w_fit * m_fit).sum(axis=(0, 2)) / denom
    w_std = np.sqrt(((w_fit - w_mean[None, :, None]) ** 2 * m_fit).sum(axis=(0, 2)) / denom)
    x_all = ((data["wave"] - w_mean[None, :, None]) / w_std[None, :, None]).astype(np.float32)

    x_t = torch.as_tensor(x_all, device=device)
    y_t = torch.as_tensor(data["y"].astype(np.float32), device=device)
    bpos_t = torch.as_tensor(beats["beat_pos"], device=device)
    bmask_t = torch.as_tensor(beats["beat_mask"], device=device)

    # ---------------- STAGE 1: Train pure waveform Inception1D once & freeze ----------------
    set_deterministic(seed)
    s1 = Stage1Inception().to(device)
    opt1 = torch.optim.AdamW(s1.parameters(), lr=3e-4, weight_decay=1e-4)
    rng1 = np.random.default_rng(seed)
    val_sources = np.unique(data["source"][val_idx])

    def eval_s1_logits(indices):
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
        v_logits = eval_s1_logits(val_idx)
        v_aps = [
            float(average_precision_score(data["y"][val_idx][data["source"][val_idx] == sn], v_logits[data["source"][val_idx] == sn]))
            for sn in val_sources
        ]
        m_ap = float(np.mean(v_aps))
        if m_ap > best_s1_ap:
            best_s1_ap, best_s1_ep = m_ap, ep
            best_s1_state = {k: v.detach().cpu().clone() for k, v in s1.state_dict().items()}
        if not smoke and ep >= min_ep1 and (ep - best_s1_ep) >= 10:
            break

    s1.load_state_dict(best_s1_state)
    s1.eval()
    for p in s1.parameters():
        p.requires_grad_(False)

    # Extract frozen Stage 1 representations for all needed rows once (shared identically across all 6 arms!)
    all_needed = np.sort(np.unique(np.concatenate([fit_idx, val_idx, tgt_idx])))
    z_base_all = torch.zeros(len(x_all), dtype=torch.float32, device=device)
    h_glob_all = torch.zeros((len(x_all), 256), dtype=torch.float32, device=device)
    hb_all = torch.zeros((len(x_all), beats["beat_pos"].shape[1], 256), dtype=torch.float32, device=device)
    with torch.inference_mode():
        for chunk in np.array_split(all_needed, max(1, math.ceil(len(all_needed) / 128))):
            zb, hg, hb = s1.extract_frozen(x_t[chunk], bpos_t[chunk])
            z_base_all[chunk] = zb
            h_glob_all[chunk] = hg
            hb_all[chunk] = hb

    # Standardize geometry features strictly on non-target T valid beats
    fit_bmask = beats["beat_mask"][fit_idx] > 0.5

    def norm_geo(raw_arr):
        rows_fit = raw_arr[fit_idx][fit_bmask]
        gm = rows_fit.mean(axis=0)
        gs = np.maximum(rows_fit.std(axis=0), 1e-6)
        return (((raw_arr - gm[None, None, :]) / gs[None, None, :]) * beats["beat_mask"][:, :, None]).astype(np.float32)

    geo_riem_t = torch.as_tensor(norm_geo(beats["beat_riem"]), device=device)
    geo_euc_t = torch.as_tensor(norm_geo(beats["beat_euc"]), device=device)
    geo_shuf_t = torch.as_tensor(
        norm_geo(make_deranged_beats(beats["beat_riem"], beats["beat_mask"], seed=seed * 1000 + 31)),
        device=device,
    )

    r_mean = beats["rec_riem_summary"][fit_idx].mean(axis=0)
    r_std = np.maximum(beats["rec_riem_summary"][fit_idx].std(axis=0), 1e-6)
    rec_geo_t = torch.as_tensor(
        ((beats["rec_riem_summary"] - r_mean[None, :]) / r_std[None, :]).astype(np.float32),
        device=device,
    )

    arm_outputs = {}

    # Arm 0: stage1_base (exact frozen baseline)
    v_z0 = z_base_all[val_idx].cpu().numpy()
    t_z0 = z_base_all[tgt_idx].cpu().numpy()
    temp0 = fit_temperature(v_z0, data["y"][val_idx])
    arm_outputs["stage1_base"] = dict(
        val_idx=val_idx,
        tgt_idx=tgt_idx,
        val_logits=v_z0,
        tgt_logits=t_z0,
        val_probs_raw=sigmoid_np(v_z0),
        tgt_probs_raw=sigmoid_np(t_z0),
        val_probs_cal=sigmoid_np(v_z0 / temp0),
        tgt_probs_cal=sigmoid_np(t_z0 / temp0),
        temperature=temp0,
        stage1_best_ep=best_s1_ep,
        stage2_best_ep=0,
        n_params_stage2=0,
        best_internal_val_ap=best_s1_ap,
    )
    print(
        f"[seed={seed} held={held_source} arm=stage1_base] s1_ep={best_s1_ep}/{ep} T={temp0:.3f} "
        f"intV_AP={best_s1_ap:.4f} tgt_AP={average_precision_score(data['y'][tgt_idx], sigmoid_np(t_z0)):.4f} "
        f"tgt_AUC={roc_auc_score(data['y'][tgt_idx], sigmoid_np(t_z0)):.4f}",
        flush=True,
    )

    # ---------------- STAGE 2: Train each lightweight residual head on identical frozen Stage 1 ----------------
    for arm in ARMS[1:]:
        bgeo = (
            geo_euc_t
            if arm == "stage2_beat_euc_gate"
            else (geo_shuf_t if arm == "stage2_beat_riem_shuffle" else geo_riem_t)
        )
        set_deterministic(seed + 30000)
        head = Stage2ResidualHead(arm).to(device)
        opt2 = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
        rng2 = np.random.default_rng(seed + 500)

        def eval_s2_logits(indices):
            head.eval()
            with torch.inference_mode():
                out = []
                for chunk in np.array_split(indices, max(1, math.ceil(len(indices) / 256))):
                    out.append(
                        head(
                            z_base_all[chunk],
                            h_glob_all[chunk],
                            hb_all[chunk],
                            bmask_t[chunk],
                            bgeo[chunk],
                            rec_geo_t[chunk],
                        )
                        .cpu()
                        .numpy()
                    )
            return np.concatenate(out)

        # Initialize best candidate with epoch 0 (= exact stage1_base because residual output layer is zero-init)
        best_ap = best_s1_ap
        best_ep = 0
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        max_ep2 = 3 if smoke else 60
        for ep2 in range(1, max_ep2 + 1):
            head.train()
            for batch in np.array_split(rng2.permutation(fit_idx), max(1, math.ceil(len(fit_idx) / 64))):
                opt2.zero_grad(set_to_none=True)
                logits = head(
                    z_base_all[batch],
                    h_glob_all[batch],
                    hb_all[batch],
                    bmask_t[batch],
                    bgeo[batch],
                    rec_geo_t[batch],
                )
                loss = F.binary_cross_entropy_with_logits(logits, y_t[batch])
                loss.backward()
                opt2.step()

            vl = eval_s2_logits(val_idx)
            v_aps = [
                float(average_precision_score(data["y"][val_idx][data["source"][val_idx] == sn], vl[data["source"][val_idx] == sn]))
                for sn in val_sources
            ]
            m_ap = float(np.mean(v_aps))
            if m_ap > best_ap:
                best_ap, best_ep = m_ap, ep2
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            if not smoke and ep2 >= 5 and (ep2 - best_ep) >= 10:
                break

        head.load_state_dict(best_state)
        v_z = eval_s2_logits(val_idx)
        t_z = eval_s2_logits(tgt_idx)
        temp = fit_temperature(v_z, data["y"][val_idx])
        n_p2 = sum(p.numel() for p in head.parameters() if p.requires_grad)

        arm_outputs[arm] = dict(
            val_idx=val_idx,
            tgt_idx=tgt_idx,
            val_logits=v_z,
            tgt_logits=t_z,
            val_probs_raw=sigmoid_np(v_z),
            tgt_probs_raw=sigmoid_np(t_z),
            val_probs_cal=sigmoid_np(v_z / temp),
            tgt_probs_cal=sigmoid_np(t_z / temp),
            temperature=temp,
            stage1_best_ep=best_s1_ep,
            stage2_best_ep=best_ep,
            n_params_stage2=int(n_p2),
            best_internal_val_ap=best_ap,
        )
        print(
            f"[seed={seed} held={held_source} arm={arm}] s2_ep={best_ep}/{ep2} T={temp:.3f} "
            f"intV_AP={best_ap:.4f} tgt_AP={average_precision_score(data['y'][tgt_idx], sigmoid_np(t_z)):.4f} "
            f"tgt_AUC={roc_auc_score(data['y'][tgt_idx], sigmoid_np(t_z)):.4f}",
            flush=True,
        )

    return arm_outputs


def run_seed_worker(project_root: Path, output_dir: Path, beat_cache_path: Path, seed: int, smoke: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_tv_data(project_root)
    z = np.load(beat_cache_path)
    beats = {k: z[k] for k in z.files}
    beats["fallback_count"] = int(beats["fallback_count"])

    held_sources = ["PTB-XL"] if smoke else ["PTB-XL", "Chapman-Ningbo", "CPSC"]
    out_seed = output_dir / f"seed{seed}"
    out_seed.mkdir(parents=True, exist_ok=True)
    receipts = []
    for held in held_sources:
        res_map = run_fold_for_seed(data, beats, held, seed, device, smoke=smoke)
        for arm, res in res_map.items():
            np.savez_compressed(
                out_seed / f"{held}__{arm}.npz",
                val_idx=res["val_idx"],
                tgt_idx=res["tgt_idx"],
                val_probs_raw=res["val_probs_raw"],
                tgt_probs_raw=res["tgt_probs_raw"],
                val_probs_cal=res["val_probs_cal"],
                tgt_probs_cal=res["tgt_probs_cal"],
            )
            tgt_y = data["y"][res["tgt_idx"]]
            receipts.append(
                dict(
                    held_source=held,
                    seed=seed,
                    arm=arm,
                    stage1_best_ep=res["stage1_best_ep"],
                    stage2_best_ep=res["stage2_best_ep"],
                    temperature=res["temperature"],
                    n_params_stage2=res["n_params_stage2"],
                    best_internal_val_ap=res["best_internal_val_ap"],
                    target_ap=float(average_precision_score(tgt_y, res["tgt_probs_cal"])),
                    target_auroc=float(roc_auc_score(tgt_y, res["tgt_probs_cal"])),
                    target_brier_raw=float(brier_score_loss(tgt_y, res["tgt_probs_raw"])),
                    target_brier_cal=float(brier_score_loss(tgt_y, res["tgt_probs_cal"])),
                )
            )
    (out_seed / "receipts.json").write_text(json.dumps(receipts, indent=2) + "\n")


def summarize(project_root: Path, output_dir: Path, seeds: list[int]):
    data = load_tv_data(project_root)
    cohorts = [
        ("ptb_xl", "PTB-XL", "ptb_xl"),
        ("chapman_ningbo", "Chapman-Ningbo", "chapman_ningbo"),
        ("cpsc_public", "CPSC", "cpsc_public"),
        ("cpsc_supplemental", "CPSC", "cpsc_supplemental"),
    ]
    preds, val_preds, preds_raw = {}, {}, {}
    for s in seeds:
        for held in ("PTB-XL", "Chapman-Ningbo", "CPSC"):
            for arm in ARMS:
                z = np.load(output_dir / f"seed{s}" / f"{held}__{arm}.npz")
                preds[(s, held, arm)] = (z["tgt_idx"], z["tgt_probs_cal"])
                preds_raw[(s, held, arm)] = (z["tgt_idx"], z["tgt_probs_raw"])
                val_preds[(s, held, arm)] = (z["val_idx"], z["val_probs_cal"])

    summary = {"seeds": seeds, "arms": list(ARMS), "cohorts": {}, "contrasts": {}}
    for cname, held, site_key in cohorts:
        val_idx0, _ = val_preds[(seeds[0], held, "stage1_base")]
        tgt_idx0, _ = preds[(seeds[0], held, "stage1_base")]
        sub = data["site"][tgt_idx0] == site_key
        y_c = data["y"][tgt_idx0][sub]
        g_c = data["groups"][tgt_idx0][sub]
        ids_c = data["rows"][tgt_idx0][sub]

        # Alarm budget K anchored on stage1_base at internal-V Sp95
        b_val_ens = np.mean([val_preds[(s, held, "stage1_base")][1] for s in seeds], axis=0)
        b_tgt_ens = np.mean([preds[(s, held, "stage1_base")][1][sub] for s in seeds], axis=0)
        thr_ens = threshold_at_sp95(data["y"][val_idx0], b_val_ens)
        k_ens = int(np.sum(b_tgt_ens >= thr_ens))
        k_per_seed = {}
        for s in seeds:
            thr_s = threshold_at_sp95(data["y"][val_idx0], val_preds[(s, held, "stage1_base")][1])
            k_per_seed[s] = int(np.sum(preds[(s, held, "stage1_base")][1][sub] >= thr_s))

        c_res = dict(
            n_records=int(len(y_c)),
            n_positive=int(y_c.sum()),
            n_groups=int(len(np.unique(g_c))),
            alarm_budget_K_ens=k_ens,
            alarm_budget_K_per_seed=k_per_seed,
            arms={},
        )
        ens_scores = {}
        per_seed_scores = {arm: {} for arm in ARMS}
        for arm in ARMS:
            s_aps, s_aucs, s_brier_cal, s_brier_raw, s_f1s, s_eqtp, arrs = [], [], [], [], [], [], []
            for s in seeds:
                t_idx, t_p = preds[(s, held, arm)]
                _, t_pr = preds_raw[(s, held, arm)]
                assert np.array_equal(t_idx, tgt_idx0)
                p_sub = t_p[sub]
                pr_sub = t_pr[sub]
                arrs.append(p_sub)
                per_seed_scores[arm][s] = p_sub
                s_aps.append(float(average_precision_score(y_c, p_sub)))
                s_aucs.append(float(roc_auc_score(y_c, p_sub)))
                s_brier_cal.append(float(brier_score_loss(y_c, p_sub)))
                s_brier_raw.append(float(brier_score_loss(y_c, pr_sub)))
                s_f1s.append(float(f1_score(y_c, p_sub >= 0.5, zero_division=0)))
                rank = np.lexsort((ids_c, -p_sub))
                s_eqtp.append(int(y_c[rank[: k_per_seed[s]]].sum()) if k_per_seed[s] > 0 else 0)
            ens_p = np.mean(arrs, axis=0)
            ens_scores[arm] = ens_p
            rank_e = np.lexsort((ids_c, -ens_p))
            eqtp_ens = int(y_c[rank_e[:k_ens]].sum()) if k_ens > 0 else 0
            c_res["arms"][arm] = dict(
                seed_ap=s_aps,
                mean_ap=float(np.mean(s_aps)),
                std_ap=float(np.std(s_aps, ddof=1)) if len(s_aps) > 1 else 0.0,
                ens_ap=float(average_precision_score(y_c, ens_p)),
                mean_auroc=float(np.mean(s_aucs)),
                ens_auroc=float(roc_auc_score(y_c, ens_p)),
                mean_brier_raw=float(np.mean(s_brier_raw)),
                mean_brier_cal=float(np.mean(s_brier_cal)),
                ens_brier_cal=float(brier_score_loss(y_c, ens_p)),
                mean_f1_05=float(np.mean(s_f1s)),
                mean_eq_tp=float(np.mean(s_eqtp)),
                seed_eq_tp=s_eqtp,
                ens_eq_tp=eqtp_ens,
            )
        summary["cohorts"][cname] = c_res

        _, g_inv = np.unique(g_c, return_inverse=True)
        n_g = int(g_inv.max() + 1)
        rng = np.random.default_rng(20261123)
        mult = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=5000)
        arm_draws = {arm: vectorized_ap_bootstrap(y_c, ens_scores[arm], g_inv, mult) for arm in ARMS}
        check_one = vectorized_ap_bootstrap(y_c, ens_scores["stage1_base"], g_inv, np.ones((1, n_g)))[0]
        assert np.allclose(check_one, c_res["arms"]["stage1_base"]["ens_ap"], rtol=0, atol=1e-12)

        pairs = [
            ("stage2_beat_riem_gate", "stage1_base"),
            ("stage2_beat_riem_gate", "stage2_beat_wave"),
            ("stage2_beat_riem_gate", "stage2_global_concat"),
            ("stage2_beat_riem_gate", "stage2_beat_riem_shuffle"),
            ("stage2_beat_riem_gate", "stage2_beat_euc_gate"),
            ("stage2_beat_euc_gate", "stage1_base"),
            ("stage2_beat_wave", "stage1_base"),
            ("stage2_global_concat", "stage1_base"),
        ]
        c_contrasts = {}
        for new_arm, ref_arm in pairs:
            diff = arm_draws[new_arm] - arm_draws[ref_arm]
            valid = np.isfinite(diff)
            dv = diff[valid]
            per_seed_d = [
                float(
                    average_precision_score(y_c, per_seed_scores[new_arm][s])
                    - average_precision_score(y_c, per_seed_scores[ref_arm][s])
                )
                for s in seeds
            ]
            c_contrasts[f"{new_arm}_minus_{ref_arm}"] = dict(
                delta_ap=float(c_res["arms"][new_arm]["ens_ap"] - c_res["arms"][ref_arm]["ens_ap"]),
                ci95=[float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))],
                valid_draws=int(valid.sum()),
                p_one_sided=float((np.sum(dv <= 0.0) + 1) / (len(dv) + 1)),
                per_seed_delta_ap=per_seed_d,
                mean_seed_delta_ap=float(np.mean(per_seed_d)),
                positive_seeds=int(sum(x > 0 for x in per_seed_d)),
                delta_ens_auroc=float(c_res["arms"][new_arm]["ens_auroc"] - c_res["arms"][ref_arm]["ens_auroc"]),
                delta_brier_cal=float(c_res["arms"][new_arm]["mean_brier_cal"] - c_res["arms"][ref_arm]["mean_brier_cal"]),
                delta_ens_eq_tp=int(c_res["arms"][new_arm]["ens_eq_tp"] - c_res["arms"][ref_arm]["ens_eq_tp"]),
                delta_mean_eq_tp=float(c_res["arms"][new_arm]["mean_eq_tp"] - c_res["arms"][ref_arm]["mean_eq_tp"]),
            )
        summary["contrasts"][cname] = c_contrasts

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARIZE_OK", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--beat-cache", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "train_seed", "summarize"), required=True)
    p.add_argument("--seed", type=int, default=97)
    p.add_argument("--seeds", type=int, nargs="+", default=[97, 98, 99])
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        run_seed_worker(args.project_root, args.output_dir, args.beat_cache, args.seed, smoke=True)
        data = load_tv_data(args.project_root)
        z = np.load(args.beat_cache)
        beats = {k: z[k] for k in z.files}
        beats["fallback_count"] = int(beats["fallback_count"])
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        r2 = run_fold_for_seed(data, beats, "PTB-XL", args.seed, dev, smoke=True)["stage2_beat_riem_gate"]["tgt_probs_cal"]
        r1 = np.load(args.output_dir / f"seed{args.seed}" / "PTB-XL__stage2_beat_riem_gate.npz")["tgt_probs_cal"]
        diff = float(np.max(np.abs(r1 - r2)))
        print(f"SMOKE_DETERMINISM_MAX_DIFF={diff:.3e}", flush=True)
        assert diff == 0.0, f"Non-deterministic output: {diff}"
    elif args.mode == "train_seed":
        run_seed_worker(args.project_root, args.output_dir, args.beat_cache, args.seed, smoke=False)
    elif args.mode == "summarize":
        summarize(args.project_root, args.output_dir, args.seeds)


if __name__ == "__main__":
    main()
