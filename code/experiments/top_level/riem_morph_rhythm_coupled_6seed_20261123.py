"""6-seed ablation of within-record Riemannian spatial morphology (40d), relative RR rhythm (12d), and beat-synchronized morphology-rhythm coupling (8d) on cached frozen Stage 1 Inception1D."""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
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
from riem_component_shrinkage_6seed_20261123 import SingleConcatHead


ARMS = (
    "stage1_base",
    "stage2_global_only",
    "rr_rhythm12_only",
    "riem_morph40_only",
    "riem_morph40_rr12",
    "riem_full60_coupled",
    "euc_full60_coupled",
)


def compute_beat_rr_intervals(all_peaks: np.ndarray, valid_peaks: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """For each valid_peak in valid_peaks, find its preceding and following RR interval (in seconds, 100Hz) from all_peaks."""
    m = len(valid_peaks)
    if len(all_peaks) >= 2:
        all_rr = np.diff(all_peaks) / 100.0
        med_rr = float(np.median(all_rr))
    else:
        all_rr = np.array([0.8], dtype=np.float64)
        med_rr = 0.8
    med_rr = max(med_rr, 0.25)

    rr_pre = np.full(m, med_rr, dtype=np.float64)
    rr_post = np.full(m, med_rr, dtype=np.float64)
    # Map each valid_peak to its index in all_peaks
    pos_map = {int(p): idx for idx, p in enumerate(all_peaks)}
    for k, p in enumerate(valid_peaks):
        idx = pos_map.get(int(p), -1)
        if idx > 0:
            rr_pre[k] = (all_peaks[idx] - all_peaks[idx - 1]) / 100.0
        elif idx == 0 and len(all_peaks) > 1:
            rr_pre[k] = (all_peaks[1] - all_peaks[0]) / 100.0
        if 0 <= idx < len(all_peaks) - 1:
            rr_post[k] = (all_peaks[idx + 1] - all_peaks[idx]) / 100.0
        elif idx == len(all_peaks) - 1 and len(all_peaks) > 1:
            rr_post[k] = (all_peaks[-1] - all_peaks[-2]) / 100.0
    return rr_pre, rr_post, med_rr


def rr_rhythm_12d(all_peaks: np.ndarray, rr_pre: np.ndarray, rr_post: np.ndarray, med_rr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """12-dim unsupervised within-record relative RR rhythm features + per-beat prematurity/pause/score vectors."""
    rr_pre_rel = rr_pre / med_rr
    rr_post_rel = rr_post / med_rr
    prematurity = np.maximum(0.0, 1.0 - rr_pre_rel)
    pause_bonus = np.maximum(0.0, rr_post_rel - 1.0)
    rhythm_score = prematurity + 0.5 * pause_bonus

    if len(all_peaks) >= 2:
        all_rr_rel = (np.diff(all_peaks) / 100.0) / med_rr
    else:
        all_rr_rel = np.ones(1, dtype=np.float64)

    if len(all_rr_rel) >= 2:
        succ_diff = np.abs(np.diff(all_rr_rel))
        max_succ = float(np.max(succ_diff))
        med_succ = float(np.median(succ_diff))
    else:
        max_succ = 0.0
        med_succ = 0.0

    q25, q75 = np.percentile(all_rr_rel, [25, 75])
    feats12 = np.asarray(
        [
            float(np.min(rr_pre_rel)),
            float(np.max(prematurity)),
            float(np.max(rr_post_rel)),
            float(np.max(rhythm_score)),
            float(np.mean(rhythm_score)),
            float(np.std(all_rr_rel)),
            float(q75 - q25),
            float(np.mean(rr_pre_rel < 0.85)),
            float(np.mean(rr_post_rel > 1.15)),
            float(math.log(med_rr)),
            math.log1p(max_succ),
            math.log1p(med_succ),
        ],
        dtype=np.float32,
    )
    return feats12, prematurity, pause_bonus, rhythm_score


def morph_rhythm_coupling_8d(beat_11d: np.ndarray, prematurity: np.ndarray, pause_bonus: np.ndarray, rhythm_score: np.ndarray) -> np.ndarray:
    """8-dim beat-synchronized morphology-rhythm coupling features on the exact same R-peaks."""
    f0 = beat_11d[:, 0].astype(np.float64)
    f2 = np.maximum(0.0, beat_11d[:, 2].astype(np.float64))

    prod_f0_prem = f0 * prematurity
    prod_f2_rhy = f2 * rhythm_score
    prod_f0_rhy = f0 * rhythm_score

    idx_max_f0 = int(np.argmax(f0))
    idx_max_prem = int(np.argmax(prematurity))

    # Within-record cosine/correlation alignment between morphology deviation f2 and rhythm_score
    f2_c = f2 - f2.mean()
    rh_c = rhythm_score - rhythm_score.mean()
    denom = float(np.linalg.norm(f2_c) * np.linalg.norm(rh_c))
    corr_f2_rhy = float(np.dot(f2_c, rh_c) / denom) if denom > 1e-8 else 0.0

    return np.asarray(
        [
            math.log1p(float(np.max(prod_f0_prem))),
            math.log1p(float(np.max(prod_f2_rhy))),
            math.log1p(float(np.mean(prod_f0_rhy))),
            float(prematurity[idx_max_f0]),
            float(pause_bonus[idx_max_f0]),
            float(f0[idx_max_prem]),
            float(f2[idx_max_prem]),
            corr_f2_rhy,
        ],
        dtype=np.float32,
    )


def extract_morph_rhythm_cache(waves: np.ndarray, valid_masks: np.ndarray):
    n = len(waves)
    rr12 = np.zeros((n, 12), dtype=np.float32)
    riem40 = np.zeros((n, 40), dtype=np.float32)
    euc40 = np.zeros((n, 40), dtype=np.float32)
    coup8_riem = np.zeros((n, 8), dtype=np.float32)
    coup8_euc = np.zeros((n, 8), dtype=np.float32)
    fb_qrs = fb_stt = 0
    eye8 = np.eye(8)

    for i in range(n):
        vl = max(min(int(valid_masks[i].sum()), 1000), 30)
        xf = highpass(waves[i], vl)[SELECT]
        all_peaks = detect_r(xf, vl)
        peaks = all_peaks[(all_peaks >= 10) & (all_peaks <= vl - 15)]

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

            # Strong shrinkage 0.15 for QRS
            c15 = 0.85 * vraw_corr + 0.15 * eye8
            l15 = riemann.logm(c15)
            fr15 = within_record_11d_features(l15)
            fe15 = within_record_11d_features(c15)
            qrs22_r = np.concatenate([fr15.mean(axis=0), fr15.max(axis=0)])
            c10_r = cluster_snr_10d(l15, fr15)
            qrs22_e = np.concatenate([fe15.mean(axis=0), fe15.max(axis=0)])
            c10_e = cluster_snr_10d(c15, fe15)

            # ST-T repolarization [+150ms, +450ms] with 0.25 shrinkage
            sp = vp[vp <= vl - 45]
            stt4_r = np.zeros(4, dtype=np.float32)
            stt4_e = np.zeros(4, dtype=np.float32)
            if len(sp) >= 3:
                ssn = xf[:, sp[:, None] + np.arange(15, 45)].transpose(1, 0, 2)
                scc = ssn - ssn.mean(axis=2, keepdims=True)
                snm = np.linalg.norm(scc, axis=2, keepdims=True)
                sg = (snm > 0).all(axis=(1, 2)) & np.isfinite(snm).all(axis=(1, 2))
                if sg.sum() >= 3:
                    sun = scc[sg] / snm[sg]
                    sraw = sun @ sun.transpose(0, 2, 1)
                    sc25 = 0.75 * sraw + 0.25 * eye8
                    stt4_r = stt_summary_4d(riemann.logm(sc25))
                    stt4_e = stt_summary_4d(sc25)
                else:
                    fb_stt += 1
            else:
                fb_stt += 1

            e4 = energy_summary_4d(vq)
            riem40[i] = np.concatenate([qrs22_r, c10_r, stt4_r, e4])
            euc40[i] = np.concatenate([qrs22_e, c10_e, stt4_e, e4])

            # Relative RR rhythm (12d) + beat-synchronized morph-rhythm coupling (8d)
            rr_pre, rr_post, med_rr = compute_beat_rr_intervals(all_peaks, vp)
            f_rr12, prem, pause, rscore = rr_rhythm_12d(all_peaks, rr_pre, rr_post, med_rr)
            rr12[i] = f_rr12
            coup8_riem[i] = morph_rhythm_coupling_8d(fr15, prem, pause, rscore)
            coup8_euc[i] = morph_rhythm_coupling_8d(fe15, prem, pause, rscore)
        else:
            fb_qrs += 1
            fb_stt += 1

    out = dict(
        rr_rhythm12_only=rr12,
        riem_morph40_only=riem40,
        riem_morph40_rr12=np.concatenate([riem40, rr12], axis=1),
        riem_full60_coupled=np.concatenate([riem40, rr12, coup8_riem], axis=1),
        euc_full60_coupled=np.concatenate([euc40, rr12, coup8_euc], axis=1),
    )
    for k, v in out.items():
        assert np.isfinite(v).all(), f"Non-finite in {k}"
    return out, fb_qrs, fb_stt


def run_fold_for_seed(
    data: dict,
    feats: dict,
    held_source: str,
    seed: int,
    device: torch.device,
    frozen_dir: Path,
    smoke: bool = False,
):
    fit_idx = np.flatnonzero((data["source"] != held_source) & (data["role"] == "T"))
    val_idx = np.flatnonzero((data["source"] != held_source) & (data["role"] == "V"))
    tgt_idx = np.flatnonzero((data["source"] == held_source) & (data["role"] == "V"))
    if smoke:
        fit_idx = np.sort(np.concatenate([fit_idx[data["y"][fit_idx] == 1][:16], fit_idx[data["y"][fit_idx] == 0][:112]]))

    y_t = torch.as_tensor(data["y"].astype(np.float32), device=device)
    val_sources = np.unique(data["source"][val_idx])

    cache_s1 = frozen_dir / f"s1_seed{seed}_{held_source}.npz"
    assert cache_s1.exists(), f"Missing frozen Stage 1 cache: {cache_s1}"
    z1 = np.load(cache_s1)
    z_base_all = torch.as_tensor(z1["z_base_all"], device=device)
    h_glob_all = torch.as_tensor(z1["h_glob_all"], device=device)
    best_s1_ap = float(z1["best_s1_ap"])
    best_s1_ep = int(z1["best_s1_ep"])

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

    print(
        f"[seed={seed} held={held_source}] base={average_precision_score(data['y'][tgt_idx], arm_outputs['stage1_base']['tgt_probs_cal']):.4f} "
        f"rr12={average_precision_score(data['y'][tgt_idx], arm_outputs['rr_rhythm12_only']['tgt_probs_cal']):.4f} "
        f"morph40={average_precision_score(data['y'][tgt_idx], arm_outputs['riem_morph40_only']['tgt_probs_cal']):.4f} "
        f"full60={average_precision_score(data['y'][tgt_idx], arm_outputs['riem_full60_coupled']['tgt_probs_cal']):.4f}",
        flush=True,
    )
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
    pool_y, pool_g, pool_ids = [], [], []
    pool_ens = {arm: [] for arm in ARMS}
    pool_seed = {arm: {s: [] for s in seeds} for arm in ARMS}
    pool_k_eq = 0

    pairs = [
        ("riem_full60_coupled", "stage1_base"),
        ("riem_full60_coupled", "stage2_global_only"),
        ("riem_full60_coupled", "rr_rhythm12_only"),
        ("riem_full60_coupled", "riem_morph40_only"),
        ("riem_full60_coupled", "riem_morph40_rr12"),
        ("riem_full60_coupled", "euc_full60_coupled"),
        ("riem_morph40_rr12", "riem_morph40_only"),
        ("riem_morph40_rr12", "rr_rhythm12_only"),
        ("riem_morph40_only", "rr_rhythm12_only"),
        ("rr_rhythm12_only", "stage2_global_only"),
        ("riem_morph40_only", "stage2_global_only"),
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
    p.add_argument("--frozen-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("build_cache", "smoke", "train_all", "summarize"), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105, 106])
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "build_cache":
        data = load_tv_data(args.project_root)
        feats, fb_qrs, fb_stt = extract_morph_rhythm_cache(data["wave"], data["valid_mask"])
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
        r1 = run_fold_for_seed(data, feats, "PTB-XL", args.seeds[0], device, args.frozen_dir, smoke=True)["riem_full60_coupled"]["tgt_probs_cal"]
        r2 = run_fold_for_seed(data, feats, "PTB-XL", args.seeds[0], device, args.frozen_dir, smoke=True)["riem_full60_coupled"]["tgt_probs_cal"]
        diff = float(np.max(np.abs(r1 - r2)))
        print(f"SMOKE_DETERMINISM_MAX_DIFF={diff:.3e}", flush=True)
        assert diff == 0.0
        return

    if args.mode == "train_all":
        for s in args.seeds:
            out_seed = args.output_dir / f"seed{s}"
            out_seed.mkdir(parents=True, exist_ok=True)
            for held in ("PTB-XL", "Chapman-Ningbo", "CPSC"):
                res_map = run_fold_for_seed(data, feats, held, s, device, args.frozen_dir, smoke=False)
                for arm, res in res_map.items():
                    np.savez_compressed(
                        out_seed / f"{held}__{arm}.npz",
                        val_idx=res["val_idx"],
                        tgt_idx=res["tgt_idx"],
                        val_probs_cal=res["val_probs_cal"],
                        tgt_probs_cal=res["tgt_probs_cal"],
                    )
            print(f"SEED{s}_DONE", flush=True)
        summarize(args.project_root, args.output_dir, args.seeds)


if __name__ == "__main__":
    main()
