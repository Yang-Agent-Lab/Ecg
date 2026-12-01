"""Leave-one-source-out cross-cohort PVC validation of Dual-Stream Global + Beat-Aligned Riemannian Gated Fusion on Inception1D."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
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

import run_paired as frozen
from beat_riemann_gated_dl_20261123 import (
    GEO_DIM,
    InceptionBackbone,
    extract_beat_tensors,
    load_tv_data,
    make_deranged_beats,
    set_deterministic,
    threshold_at_sp95,
)


ARMS = (
    "global_base",
    "dual_wave",
    "dual_euc_gate",
    "dual_riem_shuffle",
    "dual_riem_gate",
)


class DualStreamPVCModel(nn.Module):
    """Dual-Stream architecture: preserves full Inception1D global stream + beat-aligned geometry-conditioned attention stream."""

    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.backbone = InceptionBackbone()

        # Global stream head (identical architecture to frozen Inception1D Head)
        self.global_head = nn.Sequential(
            nn.BatchNorm1d(256),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

        if arm != "global_base":
            self.beat_norm = nn.LayerNorm(256)
            if arm == "dual_wave":
                beat_in_dim = 256
            else:
                beat_in_dim = 256 + 64
                self.geo_enc = nn.Sequential(
                    nn.Linear(GEO_DIM, 64),
                    nn.LayerNorm(64),
                    nn.GELU(),
                    nn.Linear(64, 64),
                    nn.GELU(),
                )
                # Zero-initialized multiplicative FiLM/MFID modulation
                self.film = nn.Linear(64, 512)
                nn.init.zeros_(self.film.weight)
                nn.init.zeros_(self.film.bias)

            # Smooth gated attention pooling over beats (no brittle hard max-beat logit)
            self.attn_v = nn.Linear(beat_in_dim, 64)
            self.attn_u = nn.Linear(beat_in_dim, 64)
            self.attn_w = nn.Linear(64, 1)

            self.beat_proj = nn.Sequential(
                nn.LayerNorm(beat_in_dim),
                nn.Dropout(0.25),
                nn.Linear(beat_in_dim, 256),
                nn.GELU(),
            )
            # Auxiliary beat-stream classifier for deep supervision
            self.beat_aux_head = nn.Sequential(
                nn.LayerNorm(256),
                nn.Dropout(0.3),
                nn.Linear(256, 1),
            )
            # Zero-initialized gated fusion into global stream (MFID-inspired residual gate)
            self.fuse_gate = nn.Sequential(
                nn.LayerNorm(512),
                nn.Linear(512, 256),
                nn.Tanh(),
            )
            nn.init.zeros_(self.fuse_gate[1].weight)
            nn.init.zeros_(self.fuse_gate[1].bias)

            # Multiplicative + additive controlled fusion head
            self.fused_head = nn.Sequential(
                nn.BatchNorm1d(256),
                nn.Dropout(0.25),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.BatchNorm1d(128),
                nn.Dropout(0.5),
                nn.Linear(128, 1),
            )

        self.register_buffer("offsets", torch.arange(-10, 15, dtype=torch.long))

    def pool_beats(self, feat: torch.Tensor, beat_pos: torch.Tensor) -> torch.Tensor:
        b, c, t = feat.shape
        m = beat_pos.shape[1]
        idx = (beat_pos.unsqueeze(-1) + self.offsets.view(1, 1, -1)).clamp(0, t - 1)
        flat_idx = idx.reshape(b, m * 25).unsqueeze(1).expand(b, c, m * 25)
        gathered = torch.gather(feat, 2, flat_idx).reshape(b, c, m, 25)
        h_mean = gathered.mean(dim=-1).transpose(1, 2)
        h_max = gathered.amax(dim=-1).transpose(1, 2)
        return torch.cat([h_max, h_mean], dim=-1)

    def forward(self, x, beat_pos, beat_mask, beat_geo, return_aux: bool = False):
        feat = self.backbone(x)  # (B, 128, 1000)
        h_global = torch.cat([feat.amax(-1), feat.mean(-1)], dim=1)  # (B, 256)
        global_logit = self.global_head(h_global).squeeze(1)

        if self.arm == "global_base":
            return (global_logit, global_logit, global_logit) if return_aux else global_logit

        hb = self.beat_norm(self.pool_beats(feat, beat_pos))  # (B, M, 256)
        if self.arm == "dual_wave":
            b_feat = hb
        else:
            g_emb = self.geo_enc(beat_geo)  # (B, M, 64)
            gamma, beta = self.film(g_emb).chunk(2, dim=-1)
            hb_mod = (1.0 + torch.tanh(gamma)) * hb + beta
            b_feat = torch.cat([hb_mod, g_emb], dim=-1)  # (B, M, 320)

        # Ilse et al. gated attention MIL pooling
        a_logits = self.attn_w(torch.tanh(self.attn_v(b_feat)) * torch.sigmoid(self.attn_u(b_feat))).squeeze(-1)
        a_logits = a_logits.masked_fill(beat_mask < 0.5, -1e9)
        a_weights = torch.softmax(a_logits, dim=1)  # (B, M)
        h_beat_bag = (a_weights.unsqueeze(-1) * b_feat).sum(dim=1)  # (B, beat_in_dim)
        h_beat = self.beat_proj(h_beat_bag)  # (B, 256)

        beat_logit = self.beat_aux_head(h_beat).squeeze(1)
        gate = self.fuse_gate(torch.cat([h_global, h_beat], dim=1))  # (B, 256)
        h_fused = h_global + gate * h_beat
        fused_logit = self.fused_head(h_fused).squeeze(1)

        if return_aux:
            return fused_logit, global_logit, beat_logit
        return fused_logit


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
        pos = fit_idx[data["y"][fit_idx] == 1][:16]
        neg = fit_idx[data["y"][fit_idx] == 0][:112]
        fit_idx = np.sort(np.concatenate([pos, neg]))

    # Waveform standardization strictly on non-target T
    w_fit = data["wave"][fit_idx]
    m_fit = data["valid_mask"][fit_idx, None, :]
    denom = float(m_fit.sum())
    w_mean = (w_fit * m_fit).sum(axis=(0, 2)) / denom
    w_std = np.sqrt(((w_fit - w_mean[None, :, None]) ** 2 * m_fit).sum(axis=(0, 2)) / denom)
    assert np.isfinite(w_std).all() and (w_std > 0).all()
    x_all = ((data["wave"] - w_mean[None, :, None]) / w_std[None, :, None]).astype(np.float32)

    if arm == "dual_euc_gate":
        raw_beat_geo = beats["beat_euc"]
    elif arm == "dual_riem_shuffle":
        raw_beat_geo = make_deranged_beats(beats["beat_riem"], beats["beat_mask"], seed=seed * 1000 + 23)
    else:
        raw_beat_geo = beats["beat_riem"]

    fit_bmask = beats["beat_mask"][fit_idx] > 0.5
    fit_geo_rows = raw_beat_geo[fit_idx][fit_bmask]
    g_mean = fit_geo_rows.mean(axis=0)
    g_std = np.maximum(fit_geo_rows.std(axis=0), 1e-6)
    norm_beat_geo = ((raw_beat_geo - g_mean[None, None, :]) / g_std[None, None, :]) * beats["beat_mask"][:, :, None]
    norm_beat_geo = norm_beat_geo.astype(np.float32)

    # Identical backbone and global_head initialization across all 5 arms
    set_deterministic(seed)
    ref_base = DualStreamPVCModel("global_base")
    base_bb_state = {k: v.detach().clone() for k, v in ref_base.backbone.state_dict().items()}
    base_gh_state = {k: v.detach().clone() for k, v in ref_base.global_head.state_dict().items()}

    set_deterministic(seed + 20000)
    model = DualStreamPVCModel(arm).to(device)
    model.backbone.load_state_dict(base_bb_state)
    model.global_head.load_state_dict(base_gh_state)
    if arm != "global_base":
        model.fused_head.load_state_dict(base_gh_state)

    x_t = torch.as_tensor(x_all, device=device)
    y_t = torch.as_tensor(data["y"].astype(np.float32), device=device)
    bpos_t = torch.as_tensor(beats["beat_pos"], device=device)
    bmask_t = torch.as_tensor(beats["beat_mask"], device=device)
    bgeo_t = torch.as_tensor(norm_beat_geo, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    def predict_indices(indices: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        with torch.inference_mode():
            for chunk in np.array_split(indices, max(1, math.ceil(len(indices) / 128))):
                logits = model(x_t[chunk], bpos_t[chunk], bmask_t[chunk], bgeo_t[chunk], return_aux=False)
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
            fused_logit, global_logit, beat_logit = model(
                x_t[batch], bpos_t[batch], bmask_t[batch], bgeo_t[batch], return_aux=True
            )
            if arm == "global_base":
                loss = F.binary_cross_entropy_with_logits(fused_logit, y_t[batch])
            else:
                loss = (
                    F.binary_cross_entropy_with_logits(fused_logit, y_t[batch])
                    + 0.3 * F.binary_cross_entropy_with_logits(global_logit, y_t[batch])
                    + 0.3 * F.binary_cross_entropy_with_logits(beat_logit, y_t[batch])
                )
            loss.backward()
            opt.step()

        val_probs = predict_indices(val_idx)
        val_aps = [
            float(average_precision_score(data["y"][val_idx][data["source"][val_idx] == sname], val_probs[data["source"][val_idx] == sname]))
            for sname in val_sources
        ]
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


def vectorized_ap_bootstrap(y: np.ndarray, scores: np.ndarray, group_inv: np.ndarray, multiplicity: np.ndarray) -> np.ndarray:
    """Fast exact non-interpolated AP across B bootstrap group multiplicity draws."""
    order = np.argsort(-scores, kind="stable")
    change = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    oy = y[order]
    og = group_inv[order]
    out = []
    for batch in np.array_split(multiplicity, max(1, len(multiplicity) // 500)):
        w = batch[:, og]  # (B, N)
        pos = np.add.reduceat(w * oy, change, axis=1)
        seen = np.cumsum(np.add.reduceat(w, change, axis=1), axis=1)
        prec = np.divide(np.cumsum(pos, axis=1), seen, out=np.zeros_like(seen, dtype=np.float64), where=seen > 0)
        denom = pos.sum(axis=1)
        out.append(np.divide((prec * pos).sum(axis=1), denom, out=np.full(len(batch), np.nan), where=denom > 0))
    return np.concatenate(out)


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
        for arm in ARMS:
            res = train_and_eval_one(data, beats, held, seed, arm, device, smoke=smoke)
            np.savez_compressed(
                out_seed / f"{held}__{arm}.npz",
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
            )
            receipts.append(rec)
            print(
                f"[seed={seed} held={held} arm={arm}] best_ep={res['best_epoch']}/{res['actual_epochs']} "
                f"intV_AP={res['best_internal_val_ap']:.4f} tgt_AP={tgt_ap:.4f} tgt_AUC={tgt_auc:.4f}",
                flush=True,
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
    preds, val_preds = {}, {}
    for s in seeds:
        for held in ("PTB-XL", "Chapman-Ningbo", "CPSC"):
            for arm in ARMS:
                z = np.load(output_dir / f"seed{s}" / f"{held}__{arm}.npz")
                preds[(s, held, arm)] = (z["tgt_idx"], z["tgt_probs"])
                val_preds[(s, held, arm)] = (z["val_idx"], z["val_probs"])

    summary = {"seeds": seeds, "arms": list(ARMS), "cohorts": {}, "contrasts": {}}
    for cname, held, site_key in cohorts:
        val_idx0, _ = val_preds[(seeds[0], held, "global_base")]
        tgt_idx0, _ = preds[(seeds[0], held, "global_base")]
        sub = data["site"][tgt_idx0] == site_key
        y_c = data["y"][tgt_idx0][sub]
        g_c = data["groups"][tgt_idx0][sub]
        ids_c = data["rows"][tgt_idx0][sub]

        # Alarm budget K anchored on global_base at internal-V Sp95
        gb_val_ens = np.mean([val_preds[(s, held, "global_base")][1] for s in seeds], axis=0)
        gb_tgt_ens = np.mean([preds[(s, held, "global_base")][1][sub] for s in seeds], axis=0)
        thr_ens = threshold_at_sp95(data["y"][val_idx0], gb_val_ens)
        k_ens = int(np.sum(gb_tgt_ens >= thr_ens))
        k_per_seed = {}
        for s in seeds:
            thr_s = threshold_at_sp95(data["y"][val_idx0], val_preds[(s, held, "global_base")][1])
            k_per_seed[s] = int(np.sum(preds[(s, held, "global_base")][1][sub] >= thr_s))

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
            s_aps, s_aucs, s_briers, s_f1s, s_eqtp, arrs = [], [], [], [], [], []
            for s in seeds:
                t_idx, t_p = preds[(s, held, arm)]
                assert np.array_equal(t_idx, tgt_idx0)
                p_sub = t_p[sub]
                arrs.append(p_sub)
                per_seed_scores[arm][s] = p_sub
                s_aps.append(float(average_precision_score(y_c, p_sub)))
                s_aucs.append(float(roc_auc_score(y_c, p_sub)))
                s_briers.append(float(brier_score_loss(y_c, p_sub)))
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
                mean_brier=float(np.mean(s_briers)),
                mean_f1_05=float(np.mean(s_f1s)),
                mean_eq_tp=float(np.mean(s_eqtp)),
                seed_eq_tp=s_eqtp,
                ens_eq_tp=eqtp_ens,
            )
        summary["cohorts"][cname] = c_res

        # Vectorized 5,000 grouped bootstrap draws shared across all arms
        _, g_inv = np.unique(g_c, return_inverse=True)
        n_g = int(g_inv.max() + 1)
        rng = np.random.default_rng(20261123)
        mult = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=5000)
        arm_draws = {arm: vectorized_ap_bootstrap(y_c, ens_scores[arm], g_inv, mult) for arm in ARMS}
        # Exact reproduction sanity check
        check_one = vectorized_ap_bootstrap(y_c, ens_scores["global_base"], g_inv, np.ones((1, n_g)))[0]
        assert np.allclose(check_one, c_res["arms"]["global_base"]["ens_ap"], rtol=0, atol=1e-12)

        pairs = [
            ("dual_riem_gate", "global_base"),
            ("dual_riem_gate", "dual_wave"),
            ("dual_riem_gate", "dual_riem_shuffle"),
            ("dual_riem_gate", "dual_euc_gate"),
            ("dual_euc_gate", "global_base"),
            ("dual_wave", "global_base"),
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
    p.add_argument("--seed", type=int, default=94)
    p.add_argument("--seeds", type=int, nargs="+", default=[94, 95, 96])
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        run_seed_worker(args.project_root, args.output_dir, args.beat_cache, args.seed, smoke=True)
        data = load_tv_data(args.project_root)
        z = np.load(args.beat_cache)
        beats = {k: z[k] for k in z.files}
        beats["fallback_count"] = int(beats["fallback_count"])
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        r2 = train_and_eval_one(data, beats, "PTB-XL", args.seed, "dual_riem_gate", dev, smoke=True)
        r1 = np.load(args.output_dir / f"seed{args.seed}" / "PTB-XL__dual_riem_gate.npz")["tgt_probs"]
        diff = float(np.max(np.abs(r1 - r2["tgt_probs"])))
        print(f"SMOKE_DETERMINISM_MAX_DIFF={diff:.3e}", flush=True)
        assert diff == 0.0, f"Non-deterministic output: {diff}"
    elif args.mode == "train_seed":
        run_seed_worker(args.project_root, args.output_dir, args.beat_cache, args.seed, smoke=False)
    elif args.mode == "summarize":
        summarize(args.project_root, args.output_dir, args.seeds)


if __name__ == "__main__":
    main()
