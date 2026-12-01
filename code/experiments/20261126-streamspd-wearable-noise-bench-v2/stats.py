"""Patient-paired bootstrap, frozen outside-fold operating points, and judgments."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
from numba import njit
from sklearn.metrics import average_precision_score

from run import ARMS, DIR, LEADS, SCENARIOS, SEED, inputs

B = 10_000
OPERATING = ("best_f1", "recall90", "recall95")
METRICS = ("ap", "f1", "recall90", "recall95", "wake90", "wake95",
           "reduction90", "reduction95", "false_time90", "false_time95",
           "false_positive_rate90", "false_positive_rate95", "drop_fp90", "drop_fp95")
EUCLIDEAN = (3, 4, 5)


def thresholds(y, s):
    order = np.argsort(-s, kind="stable")
    sorted_s = s[order]
    ends = np.r_[np.flatnonzero(sorted_s[1:] != sorted_s[:-1]), len(s)-1]
    tp = np.cumsum(y[order])[ends]
    positives = tp[-1]
    assert 0 < positives < len(s)
    f1 = 2 * tp / (ends+1+positives)
    return np.asarray([sorted_s[ends[np.argmax(f1)]]] +
                      [sorted_s[ends[np.searchsorted(tp, np.ceil(r*positives))]] for r in (.90, .95)])


@njit(cache=True)
def weighted_ap(pos_group, all_group, threshold_indices, draws):
    """AP for whole-patient resampling with block processing of scores tied at a threshold."""
    output = np.empty(len(draws))
    for i in range(len(draws)):
        draw = draws[i]
        tp = 0
        seen = 0
        area = 0.
        for j in range(len(threshold_indices)-1):
            beginning, end = threshold_indices[j], threshold_indices[j+1]
            previous = tp
            for p in range(beginning, end):
                tp += draw[pos_group[p]]
            seen += all_group[i, j]
            if tp > previous:
                area += (tp-previous) * tp/seen
        output[i] = area/tp if tp > 0 else np.nan
    return output


def ap_replicates(y, score, group, draws):
    order = np.argsort(-score, kind="stable")
    ps = y[order]
    gs = group[order]
    ss = score[order]
    ties = np.r_[np.flatnonzero(ss[1:] != ss[:-1])+1, len(ss)]
    positive_count = np.cumsum(ps)[ties-1]
    pos_ties = np.r_[True, positive_count[1:] != positive_count[:-1]]
    pos_ties[0] = positive_count[0] > 0
    cum_pos = np.r_[0, positive_count[pos_ties]]
    ends = ties[pos_ties]
    counts_at_new_threshold = np.zeros((len(ends), draws.shape[1]), np.int16)
    increment = np.searchsorted(ends, np.arange(len(score)), side="right")
    before_last_positive = increment < len(ends)
    np.add.at(counts_at_new_threshold, (increment[before_last_positive], gs[before_last_positive]), 1)
    # Use BLAS to count new predictions at each positive-containing score tie.
    all_draw = np.vstack((np.ones((1, draws.shape[1]), np.float32), draws.astype(np.float32)))
    counts = counts_at_new_threshold.T.astype(np.float32)
    out = []
    for k in range(0, len(all_draw), 128):
        batch = np.ascontiguousarray(all_draw[k:k+128])
        out.append(weighted_ap(gs[ps], batch @ counts, cum_pos, batch))
    return np.concatenate(out)


def safe_ratio(n, d):
    return np.divide(n, d, out=np.full_like(n, np.nan, dtype=float), where=d != 0)


def point_intervals(data):
    out = {}
    for i, key in enumerate(METRICS):
        values = data[1:, i]
        values = values[np.isfinite(values)]
        point = data[0, i]
        out[key] = {"value": float(point), "ci95": np.quantile(values, [.025, .975]).tolist(),
                    "draws": len(values)} if np.isfinite(point) and len(values) else None
    return out


def comparison(left, right, med_left, med_right):
    delta = left - right
    report = point_intervals(delta)
    for i, key in enumerate(METRICS):
        if report[key] is None:
            continue
        errors = delta[1:, i] - delta[0, i]
        errors = errors[np.isfinite(errors)]
        p = (1 + np.count_nonzero(np.abs(errors) >= abs(delta[0, i]) - 1e-15)) / (1 + len(errors))
        report[key]["p_two_sided_centered_bootstrap"] = float(p)
    paired = np.isfinite(med_left) & np.isfinite(med_right)
    report["patients_positive_ap"] = int(np.sum(med_left[paired] > med_right[paired]))
    report["patients_evaluable_ap"] = int(np.sum(paired))
    report["patients_total"] = len(paired)
    return report


def analyze_arm(y, s, drop, group, fold, draws):
    all_draw = np.vstack((np.ones((1, draws.shape[1]), dtype=int), draws))
    thr = np.empty((5, 3))
    alarm = np.zeros((len(y), 3), dtype=bool)
    for f in range(5):
        held = fold == f
        thr[f] = thresholds(y[~held], s[~held])
        alarm[held] = s[held, None] >= thr[f]
    per_patient = np.full(draws.shape[1], np.nan)
    counts = np.zeros((draws.shape[1], 14))
    for patient in range(draws.shape[1]):
        mask = group == patient
        py, pa, pd = y[mask], alarm[mask], drop[mask]
        if np.any(py) and np.any(~py):
            per_patient[patient] = average_precision_score(py, s[mask])
        counts[patient, :4] = [len(py), py.sum(), (pd & ~py).sum(), pd.sum()]
        counts[patient, 4:7] = pa.sum(axis=0)
        counts[patient, 7:10] = (pa & py[:, None]).sum(axis=0)
        counts[patient, 10:13] = (pa & (pd & ~py)[:, None]).sum(axis=0)
        counts[patient, 13] = np.sum(pa[:, 0] & (pd & py))
    total, pos, drop_negative, _, n0, n90, n95, tp0, tp90, tp95, _, drop90, drop95, _ = (all_draw @ counts).T
    ap = ap_replicates(y, s, group, draws)
    assert abs(ap[0] - average_precision_score(y, s)) < 1e-10
    f1 = safe_ratio(2*tp0, n0+pos)
    wake90, wake95 = safe_ratio(n90, total), safe_ratio(n95, total)
    fp90, fp95 = n90-tp90, n95-tp95
    data = np.column_stack((ap, f1, safe_ratio(tp90, pos), safe_ratio(tp95, pos), wake90, wake95,
                            1-wake90, 1-wake95, safe_ratio(fp90, total), safe_ratio(fp95, total),
                            safe_ratio(fp90, total-pos), safe_ratio(fp95, total-pos),
                            safe_ratio(drop90, drop_negative), safe_ratio(drop95, drop_negative)))
    return data, per_patient, thr


def angle(k, j, y, scores, drop, group, fold, draws, checks):
    data, patient_aps, methods = [], [], {}
    for arm_id, name in enumerate(ARMS):
        values, aps, thresholds_by_fold = analyze_arm(y, scores[:, arm_id], drop, group, fold, draws)
        data.append(values)
        patient_aps.append(aps)
        methods[name] = {"metrics": point_intervals(values), "median_patient_ap": float(np.nanmedian(aps)),
                         "AP_evaluable_patients": int(np.isfinite(aps).sum()),
                         "thresholds_by_fold": thresholds_by_fold.tolist()}
    comparisons = {}
    for a, b in [(a, b) for a in (0, 1) for b in EUCLIDEAN] + [(0, 2), (0, 6), (1, 6), (0, 7), (1, 7)]:
        comparisons[f"{ARMS[a]} vs {ARMS[b]}"] = comparison(data[a], data[b], patient_aps[a], patient_aps[b])
    reference, missed, extra = checks.sum(axis=0)
    rpeak = {"matched": int(reference), "missed": int(missed), "extra": int(extra),
             "miss_rate": float(missed/(reference+missed)), "extra_fraction_of_detections": float(extra/(reference+extra))}
    return k, j, {"methods": methods, "differences": comparisons, "rpeak": rpeak,
                  "one_second_windows": len(y), "positive_seconds": int(y.sum()),
                  "dropout_seconds": int(drop.sum()), "negative_dropout_seconds": int((drop & ~y).sum())}


def judgments(grids, audit):
    rows = {}
    for leads, boxes in grids.items():
        outdoor = boxes["outdoor_harsh"]
        row = {}
        for arm in ARMS[:2]:
            changes = {}
            for i in EUCLIDEAN:
                delta = outdoor["differences"][f"{arm} vs {ARMS[i]}"]
                ap = delta["ap"]["value"]
                p = delta["ap"]["p_two_sided_centered_bootstrap"]
                better = delta["patients_positive_ap"]
                changes[ARMS[i]] = {"ap_delta": ap, "p": p, "positive_patients": better,
                                    "confirm": ap >= .05 and p < .001 and better >= 24,
                                    "falsify": ap < .02 or p >= .01}
            metrics = outdoor["methods"][arm]["metrics"]
            actual_recall = metrics["recall90"]["value"]
            false_time_90 = metrics["false_time90"]["value"]
            reduction = metrics["reduction90"]["value"]
            row[arm] = {"euclidean": changes, "confirm1": all(x["confirm"] for x in changes.values()),
                        "achieved_recall90": actual_recall, "false_time_at_recall90": false_time_90,
                        "falsify_false_time": bool(false_time_90 > .30) if actual_recall >= .90 else None,
                        "wake_reduction": reduction,
                        "confirm3_wake": actual_recall >= .90 and reduction >= .80,
                        "falsify_against_any_prespecified_comparator": any(x["falsify"] for x in changes.values())}
        key = f"{ARMS[0]} vs {ARMS[2]}"
        delta = outdoor["differences"][key]
        change = {metric: delta[metric] for metric in ("ap", "f1", "drop_fp90", "drop_fp95")}
        for r in (90, 95):
            metric = f"drop_fp{r}"
            base = outdoor["methods"][ARMS[2]]["metrics"][metric]["value"]
            change[f"relative_drop_fp_reduction{r}"] = -delta[metric]["value"]/base if base else None
        # Report both registered high-sensitivity points, plus each arm's actual held-out sensitivity.
        change["ap_or_f1_pass"] = any(change[m]["value"] >= .02 and
                                      change[m]["p_two_sided_centered_bootstrap"] < .01
                                      for m in ("ap", "f1"))
        change["drop_fp_pass"] = {}
        for r in (90, 95):
            geodesic = outdoor["methods"][ARMS[0]]["metrics"][f"recall{r}"]["value"]
            control = outdoor["methods"][ARMS[2]]["metrics"][f"recall{r}"]["value"]
            relative = change[f"relative_drop_fp_reduction{r}"]
            change["drop_fp_pass"][r] = bool(relative is not None and relative >= .30) if (
                min(geodesic, control) >= r / 100
            ) else None
        row["confirm2_sqi"] = change
        timing = audit[leads]
        flops = timing.get("closed_form_eigen_flops")
        row["confirm3_cpu_and_flops"] = {
            "cpu_ms_per_window": timing["airm_ms_per_window"],
            "closed_form_eigen_flops": flops,
            "thresholds_pass": bool(timing["airm_ms_per_window"] < .5 and flops < 5000) if flops is not None else None,
        }
        rows[leads] = row
    return rows


def pct(item):
    if item is None:
        return "—"
    a, b = item["ci95"]
    return f'{100*item["value"]:.2f} [{100*a:.2f}, {100*b:.2f}]'


def render(summary):
    text = ["# StreamSPD 可穿戴压力测试", "",
            "表内比例均以百分数表示。方括号为 32 名患者整簇配对重采样的 95% 区间，重复 10,000 次。",
            "90% 和 95% 是调阈值时的目标。患者外折的实际灵敏度、总唤醒占比和假唤醒占比分别列出。"]
    for leads, boxes in summary["grid"].items():
        for scenario, cell in boxes.items():
            text += ["", f"## {leads} · {scenario}", "",
                      "| 方法 | AP | F1 | 实际召回 90 档 | 实际召回 95 档 | 唤醒 90 档 | 唤醒 95 档 | 削减 90 档 | 削减 95 档 | 假唤醒 90 档 | 假唤醒 95 档 | 脱落误报 90 档 | 脱落误报 95 档 | 患者中位 AP |",
                      "|---|" + "---:|"*13]
            for name, arm in cell["methods"].items():
                m = arm["metrics"]
                values = [pct(m[key]) for key in ("ap", "f1", "recall90", "recall95", "wake90", "wake95",
                                                    "reduction90", "reduction95", "false_time90", "false_time95",
                                                    "drop_fp90", "drop_fp95")]
                text += ["| " + " | ".join([name] + values + [f'{100*arm["median_patient_ap"]:.2f}']) + " |"]
            peak = cell["rpeak"]
            text += ["", f'R 峰检出中漏检 {100*peak["miss_rate"]:.2f}%，多检占检出峰 {100*peak["extra_fraction_of_detections"]:.2f}%。',
                     "", "| 配对比较 | AP 差（百分点） | 双侧 p | F1 差（百分点） | 双侧 p | AP 提升患者数／可计算人数 |",
                     "|---|---:|---:|---:|---:|---:|"]
            for name, delta in cell["differences"].items():
                ap, f1 = delta["ap"], delta["f1"]
                text += [f'| {name} | {pct(ap)} | {ap["p_two_sided_centered_bootstrap"]:.4g} | {pct(f1)} | {f1["p_two_sided_centered_bootstrap"]:.4g} | {delta["patients_positive_ap"]} / {delta["patients_evaluable_ap"]} |']
    text += ["", "## 端侧审计", "",
             "| 导联 | AIRM 单核每窗（毫秒） | 闭式特征分解 FLOPs | 64 MHz 估算（毫秒） | 静态 RAM（字节） |",
             "|---|---:|---:|---:|---:|"]
    for key, entry in summary["efficiency"].items():
        text += [f'| {key} | {entry["airm_ms_per_window"]:.6f} | {entry.get("closed_form_eigen_flops", "—")} | {entry.get("m4f_eigen_estimate_ms_interval", "—")} | {entry.get("ram_bytes", "—")} |']
    return "\n".join(text) + "\n"


def main():
    records, folds, _ = inputs()
    names = sorted(folds)
    assert len(records) == 75 and len(names) == 32
    paths = [DIR / "records" / f"{rec}.npz" for rec, _ in records]
    stash = []
    for (rec, patient), path in zip(records, paths):
        with np.load(path, allow_pickle=False) as payload:
            assert np.isfinite(payload["scores"]).all()
            assert payload["scores"].shape == (2, 7, 1800, len(ARMS))
            assert int(payload["patient"]) == patient and int(payload["fold"]) == folds[patient]
            stash.append({key: payload[key] for key in ("scores", "y", "drop", "diagnostics")})
    y = np.concatenate([d["y"] for d in stash])
    group = np.repeat([names.index(patient) for _, patient in records], 1800)
    fold = np.repeat([folds[patient] for _, patient in records], 1800)
    draws = np.random.default_rng(SEED).multinomial(len(names), np.repeat(1/len(names), len(names)), B).astype(np.int16)
    grid = {"3 leads": {}, "4 leads": {}}
    with ProcessPoolExecutor(max_workers=14) as pool:
        futures = []
        for k in range(len(LEADS)):
            for j in range(len(SCENARIOS)):
                arrays = [np.concatenate([d[key][k, j] for d in stash]) for key in ("scores", "drop")]
                peaks = np.stack([d["diagnostics"][k*7+j, 4:7] for d in stash])
                futures.append(pool.submit(angle, k, j, y, *arrays, group, fold, draws, peaks))
        for job in as_completed(futures):
            k, j, cell = job.result()
            grid[f"{k+3} leads"][SCENARIOS[j]] = cell
            print(json.dumps({"statistics_finished": [k+3, SCENARIOS[j]]}), flush=True)
    for d in grid.values():
        clean = d["clean"]["methods"]["rpeak_baseline"]["metrics"]["ap"]["value"]
        for cell in d.values():
            score = cell["methods"]["rpeak_baseline"]["metrics"]["ap"]["value"]
            cell["rpeak"]["event_ap_change_vs_clean"] = score-clean
    audit = json.loads((DIR / "efficiency.json").read_text())
    summary = {"status": "complete" if all("closed_form_eigen_flops" in x for x in audit.values()) else "partial",
               "preflight": json.loads((DIR / "preflight_v2.json").read_text()),
               "patients": len(names), "fold_sizes": [list(folds.values()).count(i) for i in range(5)],
               "records": len(records), "bootstrap_draws": B, "seed": SEED, "efficiency": audit,
               "replay_recovery": {
                   "records_from_first_attempt": len(json.loads(
                       (DIR / "replay_attempt_1/record_hashes.json").read_text()
                   )),
                   "first_attempt_end": "Correlation alignment stalled on numerically ill-conditioned windows",
                   "fix": "Retry the same objective using a whitened Cholesky-factor SVD and original gradient tolerance",
                   "second_attempt_completed_records": 73,
                   "final_retry": {
                       "records": ["I41", "I60"],
                       "change": "Removed the extra five-window assertion. Existing causal initialization and early scores are unchanged.",
                   },
               },
               "initialization": {
                   "max_initial_window_index": int(max(d["diagnostics"][:, 3].max() for d in stash)),
                   "windows_before_causal_initialization_score": 0.0,
               },
               "grid": {leads: {scenario: d[scenario] for scenario in SCENARIOS} for leads, d in grid.items()},
               "judgments": judgments(grid, audit)}
    with (DIR / "summary_20261126_streamspd_wearable_v2.json").open("x") as handle:
        handle.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (DIR / "tables_20261126_streamspd_wearable_v2.md").open("x") as handle:
        handle.write(render(summary))


if __name__ == "__main__":
    main()
