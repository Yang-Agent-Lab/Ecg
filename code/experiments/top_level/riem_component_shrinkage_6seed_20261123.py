"""6-seed component & Riemannian shrinkage ablation on frozen Inception1D with single-MLP residual head and single-parameter temperature calibration."""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from scipy import stats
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
from riem_v2_dualpath_upgrade_20261123 import (
    cluster_snr_10d,
    delong_pvalue,
    energy_summary_4d,
    paired_brier_group_p,
    paired_f1_group_p,
    stt_summary_4d,
)


ARMS = (
    "stage1_base",
    "stage2_global_only",
    "riem_qrs22_s05",
    "riem_qrs32_s05",
    "riem_qrs_stt_s05",
    "riem_qrs_stt_s20",
    "riem_full40_s20",
    "euc_full40_s20",
)


def extract_shrinkage_cache(waves: np.ndarray, valid_masks: np.ndarray):
    """Extract 100% unsupervised within-record feature blocks under weak (0.05) and strong (QRS 0.15 / ST-T 0.25) shrinkage."""
    n = len(waves)
    beat_pos = np.zeros((n, MAX_BEATS), dtype=np.int64)
    qrs22_r_s05 = np.zeros((n, 22), dtype=np.float32)
    c10_r_s05 = np.zeros((n, 10), dtype=np.float32)
    stt4_r_s05 = np.zeros((n, 4), dtype=np.float32)

    qrs22_r_s15 = np.zeros((n, 22), dtype=np.float32)
    c10_r_s15 = np.zeros((n, 10), dtype=np.float32)
    stt4_r_s25 = np.zeros((n, 4), dtype=np.float32)

    qrs22_e_s15 = np.zeros((n, 22), dtype=np.float32)
    c10_e_s15 = np.zeros((n, 10), dtype=np.float32)
    stt4_e_s25 = np.zeros((n, 4), dtype=np.float32)

    energy4 = np.zeros((n, 4), dtype=np.float32)
    fb_qrs = fb_stt = 0

    eye8 = np.eye(8)
    for i in range(n):
        vl = max(min(int(valid_masks[i].sum()), 1000), 30)
        xf = highpass(waves[i], vl)[SELECT]
        peaks = detect_r(xf, vl)
        peaks = peaks[(peaks >= 10) & (peaks <= vl - 15)]

        vp = vq = vraw_corr = None
        if len(peaks) >= 3:
            sn = xf[:, peaks[:, None] + np.arange(-10, 15)].transpose(1, 0, 2)
            cc = sn - sn.mean(axis=2, keepdims=True)
            nm = np.linalg.norm(cc, axis=2, keepdims=True)
            good = (nm > 0).all(axis=(1, 2)) & np.isfinite(nm).all(axis=(1, 2))
            if good.sum() >= 3:
                vp = peaks[good]
                vq = cc[good]
                un = vq / nm[good]
                vraw_corr = un @ un.transpose(0, 2, 1)

        if vp is not None and len(vp) >= 3:
            if len(vp) > MAX_BEATS:
                take = np.linspace(0, len(vp) - 1, MAX_BEATS).round().astype(int)
                vp, vq, vraw_corr = vp[take], vq[take], vraw_corr[take]
            beat_pos[i, : len(vp)] = vp

            # Weak shrinkage 0.05 (baseline)
            c05 = 0.95 * vraw_corr + 0.05 * eye8
            l05 = riemann.logm(c05)
            f05 = within_record_11d_features(l05)
            qrs22_r_s05[i] = np.concatenate([f05.mean(axis=0), f05.max(axis=0)])
            c10_r_s05[i] = cluster_snr_10d(l05, f05)

            # Stronger shrinkage 0.15 for QRS (controls log-eigenvalue cliff)
            c15 = 0.85 * vraw_corr + 0.15 * eye8
            l15 = riemann.logm(c15)
            fr15 = within_record_11d_features(l15)
            fe15 = within_record_11d_features(c15)
            qrs22_r_s15[i] = np.concatenate([fr15.mean(axis=0), fr15.max(axis=0)])
            c10_r_s15[i] = cluster_snr_10d(l15, fr15)
            qrs22_e_s15[i] = np.concatenate([fe15.mean(axis=0), fe15.max(axis=0)])
            c10_e_s15[i] = cluster_snr_10d(c15, fe15)

            # ST-T repolarization [+150ms, +450ms]
            sp = vp[vp <= vl - 45]
            if len(sp) >= 3:
                ssn = xf[:, sp[:, None] + np.arange(15, 45)].transpose(1, 0, 2)
                scc = ssn - ssn.mean(axis=2, keepdims=True)
                snm = np.linalg.norm(scc, axis=2, keepdims=True)
                sg = (snm > 0).all(axis=(1, 2)) & np.isfinite(snm).all(axis=(1, 2))
                if sg.sum() >= 3:
                    sun = scc[sg] / snm[sg]
                    sraw = sun @ sun.transpose(0, 2, 1)
                    sc05 = 0.95 * sraw + 0.05 * eye8
                    sc25 = 0.75 * sraw + 0.25 * eye8
                    stt4_r_s05[i] = stt_summary_4d(riemann.logm(sc05))
                    stt4_r_s25[i] = stt_summary_4d(riemann.logm(sc25))
                    stt4_e_s25[i] = stt_summary_4d(sc25)
                else:
                    fb_stt += 1
            else:
                fb_stt += 1

            energy4[i] = energy_summary_4d(vq)
        else:
            fb_qrs += 1
            fb_stt += 1
            beat_pos[i, :5] = np.linspace(15, max(vl - 20, 20), 5).round().astype(int)

    out = dict(
        beat_pos=beat_pos,
        riem_qrs22_s05=qrs22_r_s05,
        riem_qrs32_s05=np.concatenate([qrs22_r_s05, c10_r_s05], axis=1),
        riem_qrs_stt_s05=np.concatenate([qrs22_r_s05, c10_r_s05, stt4_r_s05], axis=1),
        riem_qrs_stt_s20=np.concatenate([qrs22_r_s15, c10_r_s15, stt4_r_s25], axis=1),
        riem_full40_s20=np.concatenate([qrs22_r_s15, c10_r_s15, stt4_r_s25, energy4], axis=1),
        euc_full40_s20=np.concatenate([qrs22_e_s15, c10_e_s15, stt4_e_s25, energy4], axis=1),
    )
    for k, v in out.items():
        assert np.isfinite(v).all(), f"Non-finite in {k}"
    return out, fb_qrs, fb_stt


class SingleConcatHead(nn.Module):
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
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_base, x_in):
        return z_base + self.net(x_in).squeeze(1)


def run_fold_for_seed(
    data: dict,
    feats: dict,
    held_source: str,
    seed: int,
    device: torch.device,
    frozen_dir: Path | None = None,
    smoke: bool = False,
):
    fit_idx = np.flatnonzero((data["source"] != held_source) & (data["role"] == "T"))
    val_idx = np.flatnonzero((data["source"] != held_source) & (data["role"] == "V"))
    tgt_idx = np.flatnonzero((data["source"] == held_source) & (data["role"] == "V"))
    if smoke:
        fit_idx = np.sort(np.concatenate([fit_idx[data["y"][fit_idx] == 1][:16], fit_idx[data["y"][fit_idx] == 0][:112]]))

    w_fit = data["wave"][fit_idx]
    m_fit = data["valid_mask"][fit_idx, None, :]
    denom = float(m_fit.sum())
    w_mean = (w_fit * m_fit).sum(axis=(0, 2)) / denom
    w_std = np.sqrt(((w_fit - w_mean[None, :, None]) ** 2 * m_fit).sum(axis=(0, 2)) / denom)
    x_all = ((data["wave"] - w_mean[None, :, None]) / w_std[None, :, None]).astype(np.float32)

    x_t = torch.as_tensor(x_all, device=device)
    y_t = torch.as_tensor(data["y"].astype(np.float32), device=device)
    bpos_t = torch.as_tensor(feats["beat_pos"], device=device)
    val_sources = np.unique(data["source"][val_idx])

    # Stage 1: train and freeze Inception1D (or load cached frozen features if present)
    cache_s1 = (frozen_dir / f"s1_seed{seed}_{held_source}.npz") if (frozen_dir is not None and not smoke) else None
    if cache_s1 is not None and cache_s1.exists():
        z1 = np.load(cache_s1)
        z_base_all = torch.as_tensor(z1["z_base_all"], device=device)
        h_glob_all = torch.as_tensor(z1["h_glob_all"], device=device)
        best_s1_ap = float(z1["best_s1_ap"])
        best_s1_ep = int(z1["best_s1_ep"])
    else:
        set_deterministic(seed)
        s1 = Stage1Inception().to(device)
        opt1 = torch.optim.AdamW(s1.parameters(), lr=3e-4, weight_decay=1e-4)
        rng1 = np.random.default_rng(seed)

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
        all_needed = np.sort(np.unique(np.concatenate([fit_idx, val_idx, tgt_idx])))
        z_base_all = torch.zeros(len(x_all), dtype=torch.float32, device=device)
        h_glob_all = torch.zeros((len(x_all), 256), dtype=torch.float32, device=device)
        with torch.inference_mode():
            for chunk in np.array_split(all_needed, max(1, math.ceil(len(all_needed) / 128))):
                zb, hg, _ = s1.extract_frozen(x_t[chunk], bpos_t[chunk])
                z_base_all[chunk] = zb
                h_glob_all[chunk] = hg
        if cache_s1 is not None:
            cache_s1.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_s1,
                z_base_all=z_base_all.cpu().numpy(),
                h_glob_all=h_glob_all.cpu().numpy(),
                best_s1_ap=np.float32(best_s1_ap),
                best_s1_ep=np.int32(best_s1_ep),
            )

    def std_block(arr):
        m = arr[fit_idx].mean(axis=0)
        s = np.maximum(arr[fit_idx].std(axis=0), 1e-6)
        return torch.as_tensor(((arr - m[None, :]) / s[None, :]).astype(np.float32), device=device)

    arm_outputs = {}
    v_z0 = z_base_all[val_idx].cpu().numpy()
    t_z0 = z_base_all[tgt_idx].cpu().numpy()
    temp0 = fit_temperature(v_z0, data["y"][val_idx])
    arm_outputs["stage1_base"] = dict(
        val_idx=val_idx,
        tgt_idx=tgt_idx,
        val_probs_cal=sigmoid_np(v_z0 / temp0),
        tgt_probs_cal=sigmoid_np(t_z0 / temp0),
        temperature=temp0,
        stage1_best_ep=best_s1_ep,
        stage2_best_ep=0,
    )

    for arm in ARMS[1:]:
        if arm == "stage2_global_only":
            x_in_all = h_glob_all
        else:
            x_in_all = torch.cat([h_glob_all, std_block(feats[arm])], dim=1)

        set_deterministic(seed + 40000)
        head = SingleConcatHead(int(x_in_all.shape[1])).to(device)
        opt2 = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
        rng2 = np.random.default_rng(seed + 700)

        def eval_s2(indices):
            head.eval()
            with torch.inference_mode():
                return head(z_base_all[indices], x_in_all[indices]).cpu().numpy()

        best_ap = best_s1_ap
        best_ep = 0
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        max_ep2 = 3 if smoke else 60
        for ep2 in range(1, max_ep2 + 1):
            head.train()
            for batch in np.array_split(rng2.permutation(fit_idx), max(1, math.ceil(len(fit_idx) / 64))):
                opt2.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(head(z_base_all[batch], x_in_all[batch]), y_t[batch])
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
        arm_outputs[arm] = dict(
            val_idx=val_idx,
            tgt_idx=tgt_idx,
            val_probs_cal=sigmoid_np(v_z / temp),
            tgt_probs_cal=sigmoid_np(t_z / temp),
            temperature=temp,
            stage1_best_ep=best_s1_ep,
            stage2_best_ep=best_ep,
        )
    print(f"[seed={seed} held={held_source}] done s1_ep={best_s1_ep} base_AP={average_precision_score(data['y'][tgt_idx], arm_outputs['stage1_base']['tgt_probs_cal']):.4f} full40_AP={average_precision_score(data['y'][tgt_idx], arm_outputs['riem_full40_s20']['tgt_probs_cal']):.4f} euc40_AP={average_precision_score(data['y'][tgt_idx], arm_outputs['euc_full40_s20']['tgt_probs_cal']):.4f}", flush=True)
    return arm_outputs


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
                preds[(s, held, arm)] = (z["tgt_idx"], z["tgt_probs_cal"])
                val_preds[(s, held, arm)] = (z["val_idx"], z["val_probs_cal"])

    summary = {"seeds": seeds, "arms": list(ARMS), "cohorts": {}, "contrasts": {}}

    # Collect pooled 3-main-cohort arrays too (PTB-XL + Chapman-Ningbo + CPSC-Public)
    pool_y, pool_g, pool_ids = [], [], []
    pool_ens = {arm: [] for arm in ARMS}
    pool_seed = {arm: {s: [] for s in seeds} for arm in ARMS}
    pool_k_eq = 0

    pairs = [
        ("riem_full40_s20", "stage1_base"),
        ("riem_full40_s20", "stage2_global_only"),
        ("riem_full40_s20", "riem_qrs22_s05"),
        ("riem_full40_s20", "euc_full40_s20"),
        ("riem_qrs32_s05", "riem_qrs22_s05"),
        ("riem_qrs_stt_s20", "riem_qrs_stt_s05"),
        ("riem_qrs_stt_s20", "riem_qrs32_s05"),
        ("riem_full40_s20", "riem_qrs_stt_s20"),
        ("riem_qrs22_s05", "stage2_global_only"),
        ("riem_qrs22_s05", "stage1_base"),
        ("euc_full40_s20", "stage2_global_only"),
    ]

    def eval_block(cname, y_c, g_c, ids_c, k_ens, ens_map, per_seed_map):
        c_res = dict(
            n_records=int(len(y_c)),
            n_positive=int(y_c.sum()),
            n_groups=int(len(np.unique(g_c))),
            alarm_budget_K_ens=int(k_ens),
            arms={},
        )
        for arm in ARMS:
            ep = ens_map[arm]
            p05 = (ep >= 0.5).astype(int)
            rank_e = np.lexsort((ids_c, -ep))
            eqtp_ens = int(y_c[rank_e[:k_ens]].sum()) if k_ens > 0 else 0
            s_aps = [float(average_precision_score(y_c, per_seed_map[arm][s])) for s in seeds]
            c_res["arms"][arm] = dict(
                mean_ap=float(np.mean(s_aps)),
                std_ap=float(np.std(s_aps, ddof=1)),
                ens_ap=float(average_precision_score(y_c, ep)),
                ens_auroc=float(roc_auc_score(y_c, ep)),
                ens_brier=float(brier_score_loss(y_c, ep)),
                ens_f1_05=float(f1_score(y_c, p05, zero_division=0)),
                ens_prec_05=float(precision_score(y_c, p05, zero_division=0)),
                ens_rec_05=float(recall_score(y_c, p05, zero_division=0)),
                ens_eq_tp=eqtp_ens,
            )
        summary["cohorts"][cname] = c_res

        _, g_inv = np.unique(g_c, return_inverse=True)
        n_g = int(g_inv.max() + 1)
        rng = np.random.default_rng(20261123)
        mult = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=10000)
        arm_draws = {arm: vectorized_ap_bootstrap(y_c, ens_map[arm], g_inv, mult) for arm in ARMS}
        assert np.allclose(
            vectorized_ap_bootstrap(y_c, ens_map["stage1_base"], g_inv, np.ones((1, n_g)))[0],
            c_res["arms"]["stage1_base"]["ens_ap"],
            rtol=0,
            atol=1e-12,
        )

        c_contrasts = {}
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
            d_f1 = float(f1_score(y_c, pn, zero_division=0) - f1_score(y_c, pr, zero_division=0))
            p_f1 = paired_f1_group_p(y_c, pn, pr, g_inv, mult)
            c_contrasts[f"{new_arm}_minus_{ref_arm}"] = dict(
                delta_ap=float(c_res["arms"][new_arm]["ens_ap"] - c_res["arms"][ref_arm]["ens_ap"]),
                ci95=[float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))],
                p_ap_two_sided=p_ap,
                mean_seed_delta_ap=float(np.mean(per_seed_d)),
                positive_seeds=int(sum(x > 0 for x in per_seed_d)),
                n_seeds=len(seeds),
                delta_auroc=float(c_res["arms"][new_arm]["ens_auroc"] - c_res["arms"][ref_arm]["ens_auroc"]),
                p_auroc_delong=p_auc,
                delta_brier=d_br,
                p_brier_perm=p_br,
                delta_f1_05=d_f1,
                p_f1_05=p_f1,
                delta_eq_tp=int(c_res["arms"][new_arm]["ens_eq_tp"] - c_res["arms"][ref_arm]["ens_eq_tp"]),
            )
        summary["contrasts"][cname] = c_contrasts

    for cname, held, site_key in cohorts:
        val_idx0, _ = val_preds[(seeds[0], held, "stage1_base")]
        tgt_idx0, _ = preds[(seeds[0], held, "stage1_base")]
        sub = data["site"][tgt_idx0] == site_key
        y_c = data["y"][tgt_idx0][sub]
        g_c = np.array([f"{cname}::{x}" for x in data["groups"][tgt_idx0][sub]])
        ids_c = data["rows"][tgt_idx0][sub]
        y_val = data["y"][val_idx0]

        b_val_ens = np.mean([val_preds[(s, held, "stage1_base")][1] for s in seeds], axis=0)
        b_tgt_ens = np.mean([preds[(s, held, "stage1_base")][1][sub] for s in seeds], axis=0)
        thr_sp95 = threshold_at_sp95(y_val, b_val_ens)
        k_ens = int(np.sum(b_tgt_ens >= thr_sp95))

        ens_map = {}
        per_seed_map = {arm: {} for arm in ARMS}
        for arm in ARMS:
            arr = []
            for s in seeds:
                p_sub = preds[(s, held, arm)][1][sub]
                per_seed_map[arm][s] = p_sub
                arr.append(p_sub)
            ens_map[arm] = np.mean(arr, axis=0)

        eval_block(cname, y_c, g_c, ids_c, k_ens, ens_map, per_seed_map)
        if cname != "cpsc_supplemental":
            pool_y.append(y_c)
            pool_g.append(g_c)
            pool_ids.append(ids_c)
            pool_k_eq += k_ens
            for arm in ARMS:
                pool_ens[arm].append(ens_map[arm])
                for s in seeds:
                    pool_seed[arm][s].append(per_seed_map[arm][s])

    eval_block(
        "pooled_3main",
        np.concatenate(pool_y),
        np.concatenate(pool_g),
        np.concatenate(pool_ids),
        pool_k_eq,
        {arm: np.concatenate(pool_ens[arm]) for arm in ARMS},
        {arm: {s: np.concatenate(pool_seed[arm][s]) for s in seeds} for arm in ARMS},
    )

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARIZE_OK", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--feat-cache", type=Path, required=True)
    p.add_argument("--mode", choices=("build_cache", "smoke", "train_seed", "summarize"), required=True)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105, 106])
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "build_cache":
        data = load_tv_data(args.project_root)
        feats, fb_qrs, fb_stt = extract_shrinkage_cache(data["wave"], data["valid_mask"])
        args.feat_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.feat_cache, **feats)
        print(f"CACHE_OK N={len(data['y'])} fb_qrs={fb_qrs} fb_stt={fb_stt}", flush=True)
        return

    if args.mode == "summarize":
        summarize(args.project_root, args.output_dir, args.seeds)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_tv_data(args.project_root)
    z = np.load(args.feat_cache)
    feats = {k: z[k] for k in z.files}

    if args.mode == "smoke":
        r1 = run_fold_for_seed(data, feats, "PTB-XL", args.seed, device, smoke=True)["riem_full40_s20"]["tgt_probs_cal"]
        r2 = run_fold_for_seed(data, feats, "PTB-XL", args.seed, device, smoke=True)["riem_full40_s20"]["tgt_probs_cal"]
        diff = float(np.max(np.abs(r1 - r2)))
        print(f"SMOKE_DETERMINISM_MAX_DIFF={diff:.3e}", flush=True)
        assert diff == 0.0
        return

    if args.mode == "train_seed":
        out_seed = args.output_dir / f"seed{args.seed}"
        out_seed.mkdir(parents=True, exist_ok=True)
        frozen_dir = args.output_dir / "frozen_s1"
        for held in ("PTB-XL", "Chapman-Ningbo", "CPSC"):
            res_map = run_fold_for_seed(data, feats, held, args.seed, device, frozen_dir=frozen_dir, smoke=False)
            for arm, res in res_map.items():
                np.savez_compressed(
                    out_seed / f"{held}__{arm}.npz",
                    val_idx=res["val_idx"],
                    tgt_idx=res["tgt_idx"],
                    val_probs_cal=res["val_probs_cal"],
                    tgt_probs_cal=res["tgt_probs_cal"],
                )


if __name__ == "__main__":
    main()
