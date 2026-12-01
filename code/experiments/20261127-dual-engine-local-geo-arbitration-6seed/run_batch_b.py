"""Batch B: historical baseline audit. Further stages are not yet implemented."""
import argparse
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
from scipy.special import expit

HISTORICAL = Path(".scratch/20261126-dual-engine-4disease-fusion-6seed-v2")
sys.path.insert(0, str(HISTORICAL.resolve()))
import inputs
import evaluate

OUT = Path(__file__).resolve().parent

ARMS = ("dual_no_riem_sham", "dual_riem_avg50", "dual_riem_task_stack_spec")


def audit():
    data = inputs.load_data()
    rows, scores, *_ = evaluate.ready_predictions(data)
    selection = data["site"][rows] != "cpsc_supplemental"
    labels = data["y4"][rows][selection]
    reference = json.loads((HISTORICAL / evaluate.SUMMARY).read_text())["cohorts"]["pooled_3main"]["arms"]
    result = {}
    for name in ARMS:
        values = [float(average_precision_score(labels[:, j], scores[name][:, selection, j].mean(axis=0)))
                  for j in range(4)]
        expected = [reference[name]["metrics"][task + ".AP"] for task in inputs.TASKS]
        errors = np.abs(np.asarray(values) - np.asarray(expected))
        result[name] = {"recomputed_ap": dict(zip(inputs.TASKS, values)),
                        "reference_ap": dict(zip(inputs.TASKS, expected)),
                        "max_absolute_error": float(errors.max())}
    report = {"status": "partial", "records": len(labels), "baseline_audit": result,
              "baseline_audit_passed": all(v["max_absolute_error"] < 1e-6 for v in result.values()),
              "not_implemented": ["disagreement_audit", "local_events", "smoke", "full"]}
    output = Path(__file__).resolve().parent / "baseline_audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=False))
    if not report["baseline_audit_passed"]:
        raise RuntimeError("Historical baseline audit failed")


def disagreement(data):
    """Audit only non-target validation predictions, separately by held source."""
    output = {"scope": "non-target V; six-seed mean; each held source reported separately",
              "decision_cutoff": 0.5, "low_confidence_range": [0.4, 0.6], "folds": {}}
    for held in inputs.HELD:
        _, val, _ = inputs.fold(data, held)
        predictions = [inputs.read_fold(data, seed, held) for seed in inputs.SEEDS]
        fm = np.mean([p["fm"][0] for p in predictions], axis=0)
        gru = np.mean([p["bigru"][0] for p in predictions], axis=0)
        labels = data["y4"][val]
        result = {}
        for j, task in enumerate(inputs.TASKS):
            diff = np.abs(fm[:, j] - gru[:, j])
            uncertain = (0.5 * (fm[:, j] + gru[:, j]) >= .4) & (0.5 * (fm[:, j] + gru[:, j]) <= .6)
            disagree = (fm[:, j] >= .5) != (gru[:, j] >= .5)
            wrong_fm = (fm[:, j] >= .5) != labels[:, j]
            wrong_gru = (gru[:, j] >= .5) != labels[:, j]
            def counts(mask):
                return {"records": int(mask.sum()), "positive": int(labels[mask, j].sum()),
                        "fm_wrong": int((wrong_fm & mask).sum()), "bigru_wrong": int((wrong_gru & mask).sum()),
                        "both_wrong": int((wrong_fm & wrong_gru & mask).sum()),
                        "negative_with_other_label": {inputs.TASKS[k]: int((mask & (labels[:, j] == 0) & (labels[:, k] == 1)).sum())
                                                      for k in range(4) if k != j}}
            result[task] = {"absolute_difference_quantiles": np.quantile(diff, [0,.25,.5,.75,.9,1]).tolist(),
                            "decision_disagreement": counts(disagree), "low_confidence": counts(uncertain),
                            "disagreement_and_low_confidence": counts(disagree & uncertain)}
        output["folds"][held] = result
    inputs.write_json(OUT / "disagreement_audit.json", output)


def beat_features(task):
    """Paired QRS/ST-T events; same summary formula for each metric and shuffle."""
    from features import detect_r, highpass
    from beat_riemann_gated_dl_20261123 import SELECT
    from phcm_and_dipole_crosscov_6seed_20261124 import prepare_windows, corr_mats

    row, raw, valid_mask = task
    valid = int(np.count_nonzero(valid_mask))
    wave = highpass(raw, valid)[SELECT]
    peaks = detect_r(wave, valid) if valid > 30 else np.empty(0, dtype=int)
    q, st, pair, qidx = prepare_windows(wave, peaks, valid)
    q = q[pair]
    times = peaks[qidx[pair]]
    count = len(q)
    # The fallback is explicit in the cache and cannot impersonate observed beats.
    if count < 3:
        return row, np.zeros((3, 25)), count
    qmat = .95 * corr_mats(q) + .05 * np.eye(8)
    smat = .95 * corr_mats(st) + .05 * np.eye(8)
    power = np.mean(q * q, axis=(1, 2))
    perm = np.random.default_rng(20261127 + int(row)).permutation(count)
    if np.array_equal(perm, np.arange(count)):
        perm = np.roll(perm, 1)
    eps = 1e-8
    def distance(mats, riem):
        if riem:
            eig, vec = np.linalg.eigh(mats)
            mats = (vec * np.log(np.maximum(eig, eps))[:, None, :]) @ vec.transpose(0, 2, 1)
        leave_one = (mats.sum(axis=0)[None] - mats) / (count - 1)
        return np.linalg.norm((mats - leave_one).reshape(count, -1), axis=1)
    def summarize(qm, sm, energy, riem):
        d, sd = distance(qm, riem), distance(sm, riem)
        order = np.argsort(-d, kind="stable")
        median = np.median(d)
        mad = np.median(np.abs(d - median))
        ratio = np.zeros(count)
        ratio[1:-1] = d[1:-1] / (.5 * (d[:-2] + d[2:]) + eps)
        rr = np.diff(times).astype(float)
        typical = max(float(np.median(rr)), eps)
        timing = []
        for k in order[:2]:
            before = rr[k - 1] / typical if k > 0 else 1.
            after = rr[k] / typical if k < len(rr) else 1.
            timing.extend([before, after, before * after, sd[k], energy[k] / (np.median(energy) + eps)])
        early = np.r_[False, rr < .8 * typical]
        values = [d[order[0]], d[order[1]], (d[order[0]] - median) / (1.4826 * mad + eps),
                  d[order[0]] / (median + eps), d[order[0]] / (d[order[1]] + eps),
                  ratio[order[0]], ratio.max(), *timing,
                  np.mean(d > median + 2 * 1.4826 * mad),
                  np.mean(early & (d <= median)), np.std(rr) / typical,
                  np.std(d) / (median + eps), np.median(d), np.mean(d), count,
                  float(order[0] in (0, count - 1))]
        return np.asarray(values, dtype=np.float64)
    return row, np.stack((summarize(qmat, smat, power, True),
                          summarize(qmat, smat, power, False),
                          summarize(qmat[perm], smat[perm], power[perm], True))), count


def extract(data):
    records = list(zip(data["rows"], data["wave"], data["valid_mask"]))
    with ProcessPoolExecutor(max_workers=12) as pool:
        result = list(pool.map(beat_features, records, chunksize=12))
    rows = np.asarray([r[0] for r in result])
    inputs.identity(rows, data["rows"], "local event row order")
    values = np.stack([r[1] for r in result])
    if values.shape != (7112, 3, 25) or not np.isfinite(values).all():
        raise ValueError(f"Invalid event feature array {values.shape}")
    np.savez_compressed(OUT / "local_events_cache.npz", rows=rows,
                        e_riem=values[:, 0], e_euc=values[:, 1], e_shuf=values[:, 2],
                        beat_counts=np.asarray([r[2] for r in result]))
    print("Extracted", values.shape, "fallback records", int(sum(r[2] < 3 for r in result)), flush=True)


def bounded_logits(z0, gate, features, beta, bound):
    return z0 + gate * bound * np.tanh((features @ beta) / bound)


def fit_component(x, features, y, regularization, bound):
    """Fit base and adjustment using the supplied training subset only."""
    base = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, random_state=0).fit(x, y)
    scaler = StandardScaler().fit(features)
    f = scaler.transform(features)
    z0 = base.decision_function(x)
    gate_x = np.column_stack((np.ones(len(x)), np.abs(expit(x[:, 0]) - expit(x[:, 1])),
                              4 * expit(z0) * (1 - expit(z0))))
    n = f.shape[1]
    def objective(theta):
        beta, gamma = theta[:n], theta[n:]
        gate = expit(gate_x @ gamma)
        raw = f @ beta
        tangent = np.tanh(raw / bound)
        clipped = bound * tangent
        z = z0 + gate * clipped
        residual = (expit(z) - y) / len(y)
        grad_beta = f.T @ (residual * gate * (1 - tangent**2)) + regularization * beta
        grad_gamma = gate_x.T @ (residual * clipped * gate * (1 - gate)) + .01 * gamma
        loss = np.mean(np.logaddexp(0., z) - y*z) + regularization * np.dot(beta, beta) / 2 + .01 * np.dot(gamma, gamma) / 2
        return float(loss), np.r_[grad_beta, grad_gamma]
    theta = np.zeros(n + 3)
    theta[n] = -1.
    fit = minimize(objective, theta, jac=True, method="L-BFGS-B",
                   options={"maxiter": 1000, "maxls": 50, "ftol": 1e-8})
    if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
        raise RuntimeError("Nonfinite gate fitting result")
    if not fit.success:
        raise RuntimeError(f"Gate fitting did not converge: {fit.message}; iterations={fit.nit}")
    return base, scaler, fit.x[:n], fit.x[n:], bound, bool(fit.success)


def predict_component(model, x, features, zero_beta=False):
    base, scaler, beta, gamma, bound, _ = model
    z0 = base.decision_function(x)
    gate_x = np.column_stack((np.ones(len(x)), np.abs(expit(x[:, 0]) - expit(x[:, 1])),
                              4 * expit(z0) * (1 - expit(z0))))
    gate = expit(gate_x @ gamma)
    beta = np.zeros_like(beta) if zero_beta else beta
    return z0, bounded_logits(z0, gate, scaler.transform(features), beta, bound)


def grouped_splits(y, group, seed, count):
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    pairs = list(splitter.split(np.zeros(len(y)), y, group))
    for train, test in pairs:
        if np.intersect1d(group[train], group[test]).size or np.unique(y[train]).size < 2:
            raise RuntimeError("Invalid patient-group split or missing training class")
    return pairs


def choose_hyper(x, feat, y, group, seed):
    candidates = [(a, b) for a in (.01, .1) for b in (.5, 1.)]
    folds = grouped_splits(y, group, seed, 2)
    losses = []
    for reg, bound in candidates:
        probs = np.empty(len(y))
        for tr, va in folds:
            fitted = fit_component(x[tr], feat[tr], y[tr], reg, bound)
            probs[va] = expit(predict_component(fitted, x[va], feat[va])[1])
        losses.append(float(np.mean(-y * np.log(np.maximum(probs, 1e-15)) -
                                    (1-y) * np.log(np.maximum(1-probs, 1e-15)))))
    return candidates[int(np.argmin(losses))]


def nested_predict(x, feat, y, group, target_x, target_feat, seed):
    """Nested patient OOF predictions determine hyperparameters, temperature and F1 threshold."""
    oof = np.empty(len(y))
    warnings = 0
    for fold_number, (tr, va) in enumerate(grouped_splits(y, group, seed, 3)):
        reg, bound = choose_hyper(x[tr], feat[tr], y[tr], group[tr], seed + fold_number + 1)
        model = fit_component(x[tr], feat[tr], y[tr], reg, bound)
        warnings += int(not model[-1])
        oof[va] = predict_component(model, x[va], feat[va])[1]
    temperature = inputs.axis.temperature(oof, y)
    reg, bound = choose_hyper(x, feat, y, group, seed + 99)
    model = fit_component(x, feat, y, reg, bound)
    warnings += int(not model[-1])
    z0, zero = predict_component(model, target_x, target_feat, zero_beta=True)
    zero_error = float(np.max(np.abs(zero - z0)))
    p_oof = expit(oof / temperature)
    p_target = expit(predict_component(model, target_x, target_feat)[1] / temperature)
    return p_oof, p_target, {"temperature": temperature, "regularization": reg, "bound": bound,
                              "zero_beta_max_error": zero_error, "optimizer_nonconvergence": warnings}


NEW_ARMS = ("arb_wave_disagree_only", "arb_euc_local", "arb_riem_local_shuffled",
            "arb_riem_local", "arb_riem_local_plus_3axis")


def load_features(data):
    from model import clean_geometry, RIEM
    with np.load(OUT / "local_events_cache.npz", allow_pickle=False) as z:
        inputs.identity(z["rows"], data["rows"], "local event cache row order")
        local = {name: z[key].copy() for name, key in ((NEW_ARMS[1], "e_euc"),
                 (NEW_ARMS[2], "e_shuf"), (NEW_ARMS[3], "e_riem"))}
    shape = local[NEW_ARMS[3]].shape
    if shape != (7112, 25) or any(v.shape != shape or not np.isfinite(v).all() for v in local.values()):
        raise ValueError("Invalid local feature cache")
    if np.array_equal(local[NEW_ARMS[2]], local[NEW_ARMS[3]]):
        raise ValueError("Shuffled features are identical")
    local[NEW_ARMS[4]] = np.column_stack((local[NEW_ARMS[3]], clean_geometry(data["rows"])[RIEM]))
    return local


def wave_features(fm, gru):
    diff = fm - gru
    return np.column_stack((fm, gru, diff, np.abs(diff), fm*gru, np.abs(expit(fm)-expit(gru)),
                            np.mean(np.abs(diff), axis=1)))


def one_fold(data, features, seed, held):
    _, val, target = inputs.fold(data, held)
    frozen = inputs.read_fold(data, seed, held)
    with np.load(inputs.cache_paths(seed, held)["fm_logits"], allow_pickle=False) as z:
        inputs.identity(z["rows"], data["rows"], "FM logit rows")
        fm = z["z_all"].astype(float)
    gru = frozen["bigru_z"].astype(float)
    labels = data["y4"][val].astype(int)
    group = np.char.add(np.char.add(data["source"][val], "::"), data["groups"][val])
    wave = wave_features(fm, gru)
    all_features = {**features, NEW_ARMS[0]: wave}
    prediction, oofs, info = {}, {}, {}
    for arm in NEW_ARMS:
        pred = np.empty((len(target), 4))
        oof = np.empty((len(val), 4))
        info[arm] = []
        for j in range(4):
            x = np.column_stack((fm[:, j], gru[:, j]))
            oof[:, j], pred[:, j], item = nested_predict(x[val], all_features[arm][val], labels[:, j],
                group, x[target], all_features[arm][target], seed * 100 + j * 10)
            info[arm].append(item)
        prediction[arm], oofs[arm] = pred, oof
    return val, target, prediction, oofs, info


def smoke(data, features):
    baseline = json.loads((OUT / "baseline_audit.json").read_text())
    if not baseline.get("baseline_audit_passed"):
        raise RuntimeError("Historical baseline audit missing or failed")
    replay_errors, zero_errors, warnings = {}, [], 0
    for held in inputs.HELD:
        first = one_fold(data, features, 101, held)
        second = one_fold(data, features, 101, held)
        errors = [float(np.max(np.abs(first[2][a] - second[2][a]))) for a in NEW_ARMS]
        errors += [float(np.max(np.abs(first[3][a] - second[3][a]))) for a in NEW_ARMS]
        replay_errors[held] = max(errors)
        for arm in NEW_ARMS:
            zero_errors.extend(v["zero_beta_max_error"] for v in first[4][arm])
            warnings += sum(v["optimizer_nonconvergence"] for v in first[4][arm])
        print("SMOKE_FOLD", held, "replay_error", replay_errors[held], flush=True)
    receipt = {"baseline_audit_passed": True, "feature_shape": [7112, 25],
               "feature_finite": True, "shuffle_distinct": True,
               "bounded_correction": "B*tanh(raw/B)", "preregistration_deviation": "smooth bound replaces registered hard clipping",
               "beta_zero_max_error": max(zero_errors), "replay_max_abs_error_by_fold": replay_errors,
               "optimizer_nonconvergence": warnings}
    receipt["passed"] = max(zero_errors) == 0. and max(replay_errors.values()) == 0. and warnings == 0
    inputs.write_json(OUT / "smoke_receipt.json", receipt)
    if not receipt["passed"]:
        raise RuntimeError("Smoke failed: " + json.dumps(receipt))


_FOLD_CONTEXT = None


def fold_worker(task):
    seed, held = task
    data, features = _FOLD_CONTEXT
    val, target, pred, oof, info = one_fold(data, features, seed, held)
    return seed, held, val, target, pred, oof, info


def full(data, features):
    receipt_path = OUT / "smoke_receipt.json"
    if not receipt_path.is_file() or not json.loads(receipt_path.read_text()).get("passed"):
        raise RuntimeError("Smoke has not passed; full evaluation refused")
    vrows, old_scores, _, old_f1, _, _ = evaluate.ready_predictions(data)
    n = len(vrows)
    position = {int(row): i for i, row in enumerate(vrows)}
    scores = {a: old_scores[a].copy() for a in ARMS}
    alerts = {a: old_f1[a].copy() for a in ARMS}
    sp_alerts = {a: np.zeros((7,n,4), dtype=bool) for a in ARMS + NEW_ARMS}
    for a in NEW_ARMS:
        scores[a] = np.full((6,n,4), np.nan)
        alerts[a] = np.zeros((7,n,4), dtype=bool)
    metadata = {}
    global _FOLD_CONTEXT
    _FOLD_CONTEXT = data, features
    tasks = [(seed, held) for held in inputs.HELD for seed in inputs.SEEDS]
    with ProcessPoolExecutor(max_workers=12) as pool:
        results = {(held, seed): (val, target, pred, oof, info)
                   for seed, held, val, target, pred, oof, info in pool.map(fold_worker, tasks, chunksize=1)}
    for held in inputs.HELD:
        _, val, target = inputs.fold(data, held)
        ix = np.asarray([position[int(i)] for i in target])
        collected_oof = {a: [] for a in NEW_ARMS}
        historical_val = {a: [] for a in ARMS}
        metadata[held] = {}
        for i, seed in enumerate(inputs.SEEDS):
            _, _, pred, oof, info = results[(held, seed)]
            metadata[held][str(seed)] = info
            for arm in NEW_ARMS:
                scores[arm][i, ix] = pred[arm]
                collected_oof[arm].append(oof[arm])
            with np.load(HISTORICAL / f"formal_{seed}_{held}.npz", allow_pickle=False) as z:
                for arm in ARMS:
                    historical_val[arm].append(z[f"{arm}__0"])
            print("FULL_FOLD", held, seed, flush=True)
        for arm in ARMS + NEW_ARMS:
            val_pred = np.stack((historical_val if arm in ARMS else collected_oof)[arm])
            target_pred = scores[arm][:, ix]
            for i, (pv, pt) in enumerate(zip([*val_pred, val_pred.mean(0)],
                                              [*target_pred, target_pred.mean(0)])):
                for j in range(4):
                    if arm in NEW_ARMS:
                        alerts[arm][i, ix, j] = pt[:, j] >= inputs.axis.val_threshold(data["y4"][val,j], pv[:,j])
                    threshold = evaluate.sp95_threshold(data["y4"][val,j], pv[:,j])
                    sp_alerts[arm][i, ix, j] = pt[:,j] >= threshold
    if any(not np.isfinite(v).all() for v in scores.values()):
        raise RuntimeError("Incomplete full predictions")
    select = data["site"][vrows] != "cpsc_supplemental"
    selected_rows = vrows[select]
    y = data["y4"][selected_rows].astype(int)
    groups = np.char.add(np.char.add(data["source"][selected_rows], "::"), data["groups"][selected_rows])
    _, inv = np.unique(groups, return_inverse=True)
    ng = inv.max() + 1
    draws = np.random.default_rng(488001).multinomial(ng, np.full(ng, 1/ng), size=10000).astype(np.int16)
    arms, boots = {}, {}
    for arm in ARMS + NEW_ARMS:
        pred = scores[arm][:,select]
        labels = alerts[arm][:,select]
        specific = sp_alerts[arm][:,select]
        per_seed = []
        for idx, p in enumerate([*pred, pred.mean(0)]):
            metrics = {}
            for j, name in enumerate(inputs.TASKS):
                yy = y[:,j]
                flags = labels[idx,:,j]
                tp = int((yy * flags).sum())
                metrics[name] = {"AP": float(average_precision_score(yy,p[:,j])),
                    "Brier": float(np.mean((yy-p[:,j])**2)),
                    "F1_at_tau_V": float(2*tp / max(1, yy.sum()+flags.sum())),
                    "Rec_at_Sp95": float((yy*specific[idx,:,j]).sum() / max(1,yy.sum()))}
            metrics["macro_AP"] = float(np.mean([metrics[t]["AP"] for t in inputs.TASKS]))
            per_seed.append(metrics)
        arms[arm] = {"metrics": per_seed[-1], "by_seed": dict(zip(map(str, inputs.SEEDS),per_seed[:-1]))}
        boots[arm] = {name: evaluate.vectorized_ap_bootstrap(y[:,j], pred.mean(0)[:,j], inv, draws)
                      for j,name in enumerate(inputs.TASKS)}
        boots[arm]["macro_AP"] = np.mean([boots[arm][t] for t in inputs.TASKS], axis=0)
    contrasts = {}
    for a in (NEW_ARMS[3], NEW_ARMS[4]):
        for b in (ARMS[0], NEW_ARMS[0], NEW_ARMS[1], NEW_ARMS[2]):
            for endpoint in (*inputs.TASKS, "macro_AP"):
                get = lambda block: block[endpoint] if endpoint == "macro_AP" else block[endpoint]["AP"]
                aa, bb = arms[a], arms[b]
                contrasts[f"{a}_minus_{b}:{endpoint}"] = evaluate.contrast(
                    get(aa["metrics"]), get(bb["metrics"]), boots[a][endpoint], boots[b][endpoint],
                    [get(v) for v in aa["by_seed"].values()], [get(v) for v in bb["by_seed"].values()], False)
    top_cases = {}
    for arm in (NEW_ARMS[3], NEW_ARMS[4]):
        delta = scores[arm][:,select,0].mean(0) - scores[ARMS[0]][:,select,0].mean(0)
        order = np.argsort(-np.where(y[:,0] == 1, delta, -delta))[:20]
        top_cases[arm] = [{"frozen_row": int(data["rows"][selected_rows[k]]), "label": int(y[k,0]),
                           "probability_delta": float(delta[k])} for k in order]
    decisions = {}
    for a in (NEW_ARMS[3], NEW_ARMS[4]):
        pvc, macro = arms[a]["metrics"]["PVC"]["AP"], arms[a]["metrics"]["macro_AP"]
        sham = contrasts[f"{a}_minus_{ARMS[0]}:PVC"]
        wave = contrasts[f"{a}_minus_{NEW_ARMS[0]}:PVC"]
        shuffled = contrasts[f"{a}_minus_{NEW_ARMS[2]}:PVC"]
        checks = {"pvc_above_08008": pvc > .8008, "macro_above_07314": macro > .7314,
                  "sham_p_below_005_and_5_positive": sham["p_two_sided"] < .05 and sham["positive_seeds"] >= 5,
                  "wave_p_below_005_and_5_positive": wave["p_two_sided"] < .05 and wave["positive_seeds"] >= 5,
                  "real_above_shuffled": shuffled["delta"] > 0}
        false = {"wave_difference_below_half_point_or_p_not_significant": wave["delta"] < .005 or wave["p_two_sided"] >= .05,
                 "shuffled_retains_equal_gain": None,
                 "same_prediction_fails_both_thresholds": not (pvc > .8008 and macro > .7314)}
        decisions[a] = {"confirm_if": checks, "confirmed": all(checks.values()),
                        "falsify_if": false, "falsified": any(v is True for v in false.values()),
                        "shuffled_equivalence": "unknown: nonsignificance is not evidence of equivalence"}
    output = {"status": "exploratory_preregistration_deviation", "deviation": "smooth tanh bound replaces registered hard clip",
              "records": len(y), "patient_groups": int(ng), "bootstrap_draws": 10000,
              "arms": arms, "contrasts": contrasts, "top_correction_candidates": top_cases,
              "decisions": decisions, "fit_metadata": metadata}
    inputs.write_json(OUT / "summary_20261127_dual_engine_local_arb.json", output)
    lines = ["# Batch B results", "", "| Arm | PVC AP | PAC AP | AF AP | RBBB AP | Macro AP |", "|---|---:|---:|---:|---:|---:|"]
    for arm, val in arms.items():
        m = val["metrics"]
        lines.append("| " + arm + " | " + " | ".join(f"{m[t]['AP']:.6f}" for t in inputs.TASKS) + f" | {m['macro_AP']:.6f} |")
    lines += ["", "## Per disease operating points", "", "| Arm | Disease | Rec@Sp95 | F1@tau V | Brier |", "|---|---|---:|---:|---:|"]
    for arm, val in arms.items():
        for task in inputs.TASKS:
            m = val["metrics"][task]
            lines.append(f"| {arm} | {task} | {m['Rec_at_Sp95']:.6f} | {m['F1_at_tau_V']:.6f} | {m['Brier']:.6f} |")
    lines += ["", "## Paired AP contrasts", "", "| Comparison | Delta | 95% CI | p | Positive seeds |", "|---|---:|---|---:|---:|"]
    for key, val in contrasts.items():
        lines.append(f"| {key} | {val['delta']:.6f} | {val['ci95']} | {val['p_two_sided']:.6f} | {val['positive_seeds']}/6 |")
    lines += ["", "## Preregistered decisions", "", "```json", json.dumps(decisions, ensure_ascii=False, indent=2), "```",
              "", "## Largest correction candidates", "", "```json", json.dumps(top_cases, ensure_ascii=False, indent=2), "```"]
    (OUT / "tables_20261127_dual_engine_local_arb.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not (args.audit or args.extract or args.smoke or args.full):
        parser.error("Choose --audit, --extract, --smoke, or --full")
    if args.audit:
        audit()
    if args.extract:
        dataset = inputs.axis.frozen_inputs()
        disagreement(dataset)
        extract(dataset)
    if args.smoke:
        dataset = inputs.load_data()
        smoke(dataset, load_features(dataset))
    if args.full:
        dataset = inputs.load_data()
        full(dataset, load_features(dataset))
