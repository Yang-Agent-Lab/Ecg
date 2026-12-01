"""Paired, patient-grouped evaluation of the frozen clean development predictions."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from inputs import HELD, OUT, SEEDS, TASKS, fold, identity, load_data, write_json
from model import ARMS, AVG, FM, GATE, RIEM, SHAM, SPEC, UNIFIED
from dual_stream_beat_riemann_dl_20261123 import vectorized_ap_bootstrap
from riem_tta_3axis_4disease_6seed_20261125 import val_threshold

DRAWS = 10_000
SUMMARY = "summary_20261126_dual_engine_4disease_v2.json"
TABLES = "tables_20261126_dual_engine_4disease_v2.md"


def sp95_threshold(y, p):
    negative = np.sort(p[y == 0])
    ix = len(negative) - int(.05 * len(negative)) - 1
    return float(np.nextafter(negative[ix], np.inf))


def divide(a, b):
    return np.divide(a, b, out=np.full(np.shape(b), np.nan, dtype=float), where=b != 0)


def ready_predictions(data):
    vrows = np.flatnonzero(data["role"] == "V")
    pos = {row: i for i, row in enumerate(vrows)}
    shape = (len(SEEDS), len(vrows), 4)
    scores = {a: np.full(shape, np.nan) for a in ARMS}
    weights = {a: np.full(shape, np.nan) for a in ARMS}
    f1 = {a: np.empty((7, len(vrows), 4), dtype=bool) for a in ARMS}
    alarms = {a: np.empty((7, len(vrows)), dtype=bool) for a in ARMS}
    meta = {}
    for held in HELD:
        _, val, target = fold(data, held)
        y = data["y4"][val]
        ix = [pos[row] for row in target]
        val_probs = {arm: [] for arm in ARMS}
        receipt = {}
        for i, seed in enumerate(SEEDS):
            stem = OUT / f"formal_{seed}_{held}"
            receipt[str(seed)] = json.loads(stem.with_suffix(".json").read_text())
            with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
                identity(z["val_rows"], data["rows"][val], "formal V identity")
                identity(z["target_rows"], data["rows"][target], "formal target identity")
                for arm in ARMS:
                    val_probs[arm].append(z[f"{arm}__0"])
                    scores[arm][i, ix] = z[f"{arm}__1"]
                    weights[arm][i, ix] = z[f"{arm}__w1"]
        meta[held] = {"non_target_V_records": len(val), "target_V_records": len(target),
                      "seed_parameters": receipt, "thresholds": {}}
        for arm in ARMS:
            ps = np.stack(val_probs[arm])
            target_p = scores[arm][:, ix]
            thresholds = []
            for i, (vp, tp) in enumerate(zip([*ps, ps.mean(0)], [*target_p, target_p.mean(0)])):
                tau = [val_threshold(y[:, j], vp[:, j]) for j in range(4)]
                tau_sp = sp95_threshold(y[:, 0], vp[:, 0])
                f1[arm][i, ix] = tp >= tau
                alarms[arm][i, ix] = tp[:, 0] >= tau_sp
                thresholds.append({"tau_F1": dict(zip(TASKS, tau)), "tau_PVC_Sp95": tau_sp})
            meta[held]["thresholds"][arm] = dict(zip([*map(str, SEEDS), "ensemble"], thresholds))
    if any(not np.isfinite(v).all() for table in (scores, weights) for v in table.values()):
        raise RuntimeError("Formal target predictions or weights incomplete")
    return vrows, scores, weights, f1, alarms, meta


def point_metrics(y, p, alert, pvc_alarm, budget, rows):
    out = {}
    for j, name in enumerate(TASKS):
        label, score, pred = y[:, j], p[:, j], alert[:, j]
        npos = int(label.sum())
        tp = int(label[pred].sum())
        reported = {"AP": float(average_precision_score(label, score)) if npos else None,
                    "AUROC": float(roc_auc_score(label, score)) if 0 < npos < len(y) else None,
                    "Brier": float(np.mean((label - score) ** 2)),
                    "F1": 2 * tp / (npos + int(pred.sum())) if npos + int(pred.sum()) else None,
                    "Prec": tp / int(pred.sum()) if pred.any() else None,
                    "Rec": tp / npos if npos else None}
        out.update({f"{name}.{k}": v for k, v in reported.items()})
    ap = [out[f"{name}.AP"] for name in TASKS]
    out["macro_AP"] = float(np.mean(ap)) if all(x is not None for x in ap) else None
    num_pvc = int(y[:, 0].sum())
    negatives = len(y) - num_pvc
    out["PVC.Rec_at_Sp95"] = float(y[pvc_alarm, 0].sum() / num_pvc) if num_pvc else None
    out["PVC.observed_Sp_at_Sp95"] = float((~pvc_alarm & (y[:, 0] == 0)).sum() / negatives) if negatives else None
    top = np.lexsort((rows, -p[:, 0]))[:budget]
    out["PVC.EqTP"] = int(y[top, 0].sum())
    return out


def auc_resamples(label, scores, inv, draws):
    order = np.argsort(scores, kind="stable")
    changes = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    y, g = label[order], inv[order]
    result = []
    for chunk in np.array_split(draws, 25):
        w = chunk[:, g]
        pos = np.add.reduceat(w * y, changes, axis=1)
        neg = np.add.reduceat(w * (1 - y), changes, axis=1)
        wins = (pos * (np.cumsum(neg, axis=1) - .5 * neg)).sum(1)
        result.append(divide(wins, pos.sum(1) * neg.sum(1)))
    return np.concatenate(result)


def eqtp_resamples(label, scores, inv, draws, budget, rows):
    order = np.lexsort((rows, -scores))
    result = []
    for start in range(0, len(draws), 400):
        w = draws[start:start + 400, inv[order]]
        remaining = budget[start:start + len(w), None] - (np.cumsum(w, axis=1) - w)
        result.append((np.clip(remaining, 0, w) * label[order]).sum(1))
    return np.concatenate(result)


def boot_metrics(y, p, alert, pvc_alarm, budget, rows, inv, draws, observed):
    ng = draws.shape[1]

    def counts(values):
        return draws @ np.bincount(inv, weights=values, minlength=ng)

    result = {}
    n = draws @ np.bincount(inv, minlength=ng)
    for j, name in enumerate(TASKS):
        label, score, pred = y[:, j], p[:, j], alert[:, j]
        has_pos = bool(label.sum())
        true = counts(label)
        flagged = counts(pred)
        tp = counts(label * pred)
        values = {
            "AP": vectorized_ap_bootstrap(label, score, inv, draws) if has_pos else None,
            "AUROC": (auc_resamples(label, score, inv, draws)
                      if observed[f"{name}.AUROC"] is not None else None),
            "Brier": divide(counts((label - score) ** 2), n),
            "F1": divide(2 * tp, true + flagged),
            "Prec": divide(tp, flagged),
            "Rec": divide(tp, true),
        }
        result.update({f"{name}.{key}": val for key, val in values.items()})
    ap = [result[f"{name}.AP"] for name in TASKS]
    result["macro_AP"] = np.mean(ap, axis=0) if all(x is not None for x in ap) else None
    result["PVC.Rec_at_Sp95"] = divide(counts(y[:, 0] * pvc_alarm), counts(y[:, 0]))
    result["PVC.observed_Sp_at_Sp95"] = divide(counts((1-y[:, 0]) * ~pvc_alarm), counts(1-y[:, 0]))
    result["PVC.EqTP"] = eqtp_resamples(y[:, 0], p[:, 0], inv, draws, budget, rows)
    return result


def contrast(value_a, value_b, boot_a, boot_b, seed_a, seed_b, lower_better):
    if value_a is None or value_b is None:
        return None
    paired = (boot_a - boot_b) if boot_a is not None and boot_b is not None else np.empty(0)
    valid = paired[np.isfinite(paired)]
    by_seed = [a - b if a is not None and b is not None else None for a, b in zip(seed_a, seed_b)]
    delta = value_a - value_b
    tail = min(int((valid <= 0).sum()), int((valid >= 0).sum()))
    return {"delta": float(delta), "relative_pct": float(100 * delta / value_b) if value_b else None,
            "ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
            "p_two_sided": min(1., 2 * (tail + 1) / (len(valid) + 1)) if len(valid) else None,
            "positive_seeds": sum(d is not None and d > 0 for d in by_seed),
            "improving_seeds": sum(d is not None and (d < 0 if lower_better else d > 0) for d in by_seed),
            "valid_seeds": sum(d is not None for d in by_seed), "seed_deltas": by_seed,
            "valid_bootstrap_draws": len(valid)}


def cohort_job(task):
    cohort, subset = task
    data, ix, pmap, wmap, f1, alarms = CONTEXT
    target = ix[subset]
    y, rows = data["y4"][target].astype(np.int8), data["rows"][target]
    groups = np.char.add(np.char.add(data["source"][target], "::"), data["groups"][target])
    _, inv = np.unique(groups, return_inverse=True)
    ng = len(np.unique(inv))
    draws = np.random.default_rng(488001).multinomial(ng, np.full(ng, 1 / ng), size=DRAWS).astype(np.int16)
    ref_alarms = alarms[FM][:, subset]
    ref_group_count = np.bincount(inv, weights=ref_alarms[-1], minlength=ng).astype(int)
    budgets = ref_alarms.sum(1)
    boot_budget = draws @ ref_group_count
    outputs, boot = {}, {}
    for arm in ARMS:
        ps = pmap[arm][:, subset]
        weights = wmap[arm][:, subset]
        per_seed = [point_metrics(y, p, a, s, int(budget), rows) for p, a, s, budget in zip(
            [*ps, ps.mean(0)], f1[arm][:, subset], alarms[arm][:, subset], budgets)]
        main = per_seed[-1]
        outputs[arm] = {"metrics": main, "by_seed": dict(zip(map(str, SEEDS), per_seed[:-1])),
                        "mean_bigru_weights": dict(zip(TASKS, weights.mean((0, 1)).tolist()))}
        boot[arm] = boot_metrics(y, ps.mean(0), f1[arm][-1, subset], alarms[arm][-1, subset],
                                 boot_budget, rows, inv, draws, main)

    comparisons = {}
    for b, a in combinations(ARMS, 2):
        out_a, out_b = outputs[a], outputs[b]
        comparisons[f"{a}_minus_{b}"] = {
            k: contrast(out_a["metrics"][k], out_b["metrics"][k], boot[a][k], boot[b][k],
                        [v[k] for v in out_a["by_seed"].values()],
                        [v[k] for v in out_b["by_seed"].values()], k.endswith(".Brier"))
            for k in out_a["metrics"]}
    print(f"COHORT_READY {cohort} records={len(y)} groups={ng} pairs={len(comparisons)}", flush=True)
    return cohort, {"records": len(y), "groups": ng, "positives": dict(zip(TASKS, y.sum(0).tolist())),
                    "EqTP_reference_alarm_budget": int(budgets[-1]), "arms": outputs, "contrasts": comparisons}


def decisions(main):
    result = {}
    for arm in (SPEC, UNIFIED, GATE):
        metrics = main["arms"][arm]["metrics"]
        fm = main["contrasts"][f"{arm}_minus_{FM}"]["macro_AP"]
        riem = main["contrasts"][f"{arm}_minus_{RIEM}"]["macro_AP"]
        sham = main["contrasts"][f"{arm}_minus_{SHAM}"]
        sham_endpoints = [sham[k] for k in ("macro_AP", "PVC.AP")]
        confirm = {
            "1_macro_and_both_baselines": (metrics["macro_AP"] >= .730 and fm["delta"] >= .015
                and fm["p_two_sided"] < .05 and fm["positive_seeds"] >= 5
                and riem["p_two_sided"] < .01 and riem["positive_seeds"] == 6),
            "2_pvc_and_operating_point": (metrics["PVC.AP"] >= .800
                and (metrics["PVC.F1"] >= .785 or metrics["PVC.Rec_at_Sp95"] >= .92)),
            "3_net_geometry_gain": any(p["delta"] >= .01 and p["p_two_sided"] < .05
                                       and p["positive_seeds"] >= 5 for p in sham_endpoints),
        }
        falsify = {"low_macro_gain_or_p": fm["delta"] < .01 or fm["p_two_sided"] >= .05,
                   "pvc_below_floor": metrics["PVC.AP"] < .790,
                   "both_sham_gains_below_floor": max(p["delta"] for p in sham_endpoints) < .005}
        result[arm] = {"confirm_if": confirm, "confirmed": all(confirm.values()),
                       "falsify_if": falsify, "falsified": any(falsify.values())}
    outcome = ("confirmed" if any(d["confirmed"] for d in result.values())
               else "falsified" if all(d["falsified"] for d in result.values()) else "inconclusive")
    return {"candidate_decisions": result, "overall": outcome,
            "mechanism_failure_count_increment": int(outcome == "falsified"),
            "sham_falsification_rule": "Both macro AP and PVC AP gains below +0.5 percentage points."}


def main():
    global CONTEXT
    data = load_data()
    ix, pmap, wmap, f1, alarms, meta = ready_predictions(data)
    CONTEXT = data, ix, pmap, wmap, f1, alarms
    sites = data["site"][ix]
    tasks = {"pooled_3main": sites != "cpsc_supplemental",
             **{name: sites == name for name in np.unique(sites)}}
    with ProcessPoolExecutor(max_workers=5) as pool:
        tables = dict(pool.map(cohort_job, tasks.items()))
    primary = tables["pooled_3main"]
    identity((primary["records"], primary["groups"]), (1556, 1484), "pooled cohort")
    summary = {
        "status": "complete", "batch": OUT.name, "seeds": SEEDS, "folds": list(HELD),
        "arms": ARMS, "fitted_seed_fold_combinations": len(SEEDS) * len(HELD),
        "diseases": TASKS, "data_scope": "clean frozen development T/V; E and Georgia sealed",
        "perturbed_dual_engine": {"status": "N/A", "reason": "No frozen perturbed BiGRU waveform scores"},
        "historical_audit": json.loads((OUT / "historical_audit.json").read_text()),
        "determinism": json.loads((OUT / "determinism.json").read_text()),
        "methods": {
            "pooling": "mean of six seed probabilities within each held source; pooled across target V",
            "thresholds": "non-target V only; ensemble scores and each single seed calibrated separately",
            "bootstrap": "shared patient-group multiplicity per paired comparison, 10,000 draws per cohort; "
                         "percentile CI and two-sided empirical sign p with plus-one correction; no refitting",
            "EqTP": "held-out true positives among top K, with K set by FM-only applying its non-target-V "
                    "Sp95 threshold; K recomputed per patient-group resample; ties broken by frozen row ID",
            "stage2": "historical residual SingleConcatHead trained per disease on non-target T and selected "
                      "on non-target V; geometry standardized on non-target T with no domain recentering",
            "stack": "per disease convex blend of calibrated engine logits, plus scalar temperature, chosen "
                     "jointly by non-target V log loss; w is BiGRU-side weight",
            "gate": "zero-initialized additive adjustment to stack weights projected to [0,1]; fixed 70/30 "
                    "patient-grouped split of non-target V for gradient updates and macro-AP early stop; "
                    "the historical specialized PVC logits exist only on V",
            "missing": "undefined metrics and contrasts are null",
        },
        "cohorts": tables, "fold_parameters": meta, "criteria": decisions(primary),
    }
    write_json(OUT / SUMMARY, summary)
    print(f"SUMMARY_READY {OUT / SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
