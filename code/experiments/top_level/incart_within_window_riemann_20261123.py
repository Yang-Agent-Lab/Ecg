"""INCART patient-grouped evaluation of unsupervised within-window relative Riemannian deviation vs Euclidean correlation and population tangent space."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import riemann
from dprobe_incart import official_mapping
from dprobe_mechanism import align_annotations
from features import highpass


LEADS = "I II III AVR AVL AVF V1 V2 V3 V4 V5 V6".split()
SELECT = [0, 1, 6, 7, 8, 9, 10, 11]
TRI = np.triu_indices(8, 1)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def within_window_deviation_features(mats):
    """Compute 3-dim unsupervised leave-one-out relative deviation features within one 10s window.

    mats: shape (M, 8, 8), either shrinkage correlation matrices C_k or their matrix logs L_k.
    Returns shape (M, 3):
      0: log1p(median_{j != k} ||M_k - M_j||_F)
      1: log1p(||M_k - mean_{j != k} M_j||_F)
      2: feat0 - median_i(feat0_i)
    """
    m = len(mats)
    flat = mats.reshape(m, -1)
    # Pairwise Frobenius distances (M, M)
    diff = flat[:, None, :] - flat[None, :, :]
    pdist = np.linalg.norm(diff, axis=2)
    mask = ~np.eye(m, dtype=bool)
    off_diag = pdist[mask].reshape(m, m - 1)
    med_dist = np.median(off_diag, axis=1)

    total = flat.sum(axis=0, keepdims=True)
    loo_mean = (total - flat) / (m - 1)
    mean_dist = np.linalg.norm(flat - loo_mean, axis=1)

    f0 = np.log1p(med_dist)
    f1 = np.log1p(mean_dist)
    f2 = f0 - np.median(f0)
    return np.column_stack((f0, f1, f2))


def extract_record(path, ann, width, support, flip_labels_for_leak_test=False):
    for start in range(0, path.sig_len - 2569, 2570):
        block = resample_poly(path.p_signal[start:start + 2570, width].T, 100, 257, axis=1)
        selected = (ann.sample >= start) & (ann.sample < start + 2570)
        centers = np.rint((ann.sample[selected] - start) * 100 / 257).astype(int)
        raw_symbols = np.asarray(ann.symbol)[selected]
        if flip_labels_for_leak_test:
            # Flip N <-> V solely to prove unsupervised features do not depend on labels
            raw_symbols = np.where(raw_symbols == "N", "V", np.where(raw_symbols == "V", "N", raw_symbols))
        peaks, labels = align_annotations(block, centers, raw_symbols, refine=True)
        if np.any(np.diff(peaks) <= 0):
            raise ValueError("Non-monotone refined peaks")
        for code in ("N", "V"):
            support[f"available_{code}"] += int(np.sum(labels == code))

        # Unsupervised candidate pool: ALL beats in this 10s window with complete [-10, +15) neighborhood
        # Never filter this pool by beat label!
        in_bounds = np.flatnonzero((peaks >= 10) & (peaks <= block.shape[1] - 15))
        if len(in_bounds) < 3:
            support["excluded_small_window_N"] += int(np.sum(labels == "N"))
            support["excluded_small_window_V"] += int(np.sum(labels == "V"))
            continue

        wave = highpass(block, block.shape[1])[SELECT]
        snippets = wave[:, peaks[in_bounds, None] + np.arange(-10, 15)].transpose(1, 0, 2)
        centered = snippets - snippets.mean(axis=2, keepdims=True)
        norm = np.linalg.norm(centered, axis=2, keepdims=True)
        good_mask = (norm > 0).all(axis=(1, 2)) & np.isfinite(norm).all(axis=(1, 2))
        good_peak_idx = in_bounds[good_mask]
        if len(good_peak_idx) < 3:
            support["excluded_small_valid_window_N"] += int(np.sum(labels == "N"))
            support["excluded_small_valid_window_V"] += int(np.sum(labels == "V"))
            continue

        normalized = centered[good_mask] / norm[good_mask]
        correlations = 0.95 * (normalized @ normalized.transpose(0, 2, 1)) + 0.05 * np.eye(8)
        log_corr = riemann.logm(correlations)

        # Compute 100% unsupervised within-window relative features across ALL valid beats in the window
        win_euc_all = within_window_deviation_features(correlations)
        win_riem_all = within_window_deviation_features(log_corr)

        # Unsupervised window median RR across ALL consecutive peaks in this window
        all_rr = np.diff(peaks) / 100.0
        med_rr_win = float(np.median(all_rr)) if len(all_rr) > 0 else np.nan
        if not np.isfinite(med_rr_win) or med_rr_win <= 0:
            continue

        # Now restrict to evaluable N/V beats that also have previous & following peaks
        eval_local = np.flatnonzero(
            np.isin(labels[good_peak_idx], ("N", "V"))
            & (good_peak_idx > 0)
            & (good_peak_idx < len(peaks) - 1)
        )
        if not len(eval_local):
            continue

        idx = good_peak_idx[eval_local]
        previous = (peaks[idx] - peaks[idx - 1]) / 100.0
        following = (peaks[idx + 1] - peaks[idx]) / 100.0
        rr = np.column_stack((previous, following))
        rr_rel = np.column_stack((
            previous,
            following,
            previous / med_rr_win,
            following / med_rr_win,
            previous / np.maximum(following, 1e-3),
        ))
        y = (labels[idx] == "V").astype(int)
        yield rr, rr_rel, correlations[eval_local], log_corr[eval_local], win_euc_all[eval_local], win_riem_all[eval_local], y


def extract(root, legacy, smoke, flip_labels_for_leak_test=False):
    raw = root / "raw"
    manifest = root / "files.jsonl"
    if sha(manifest) != legacy["source_manifest_sha256"]:
        raise ValueError("INCART source manifest differs from the verified r6 cohort")
    checks = {
        row["name"]: row["sha256"]
        for row in map(json.loads, manifest.read_text().splitlines())
        if row["status"] == "ok"
    }
    map_path = raw / "files-patients-diagnoses.txt"
    if sha(map_path) != checks[map_path.name]:
        raise ValueError("INCART patient mapping differs from r6")
    mapping = official_mapping(map_path)
    if (len(mapping), len(set(mapping.values()))) != (75, 32):
        raise ValueError("Unexpected INCART patient or record count")

    parts, support = [], Counter()
    leads = [name.upper() for name in LEADS]
    records = sorted(mapping)[:2] if smoke else sorted(mapping)
    for order, record in enumerate(records, start=1):
        for ext in (".hea", ".dat", ".atr"):
            file = raw / (record + ext)
            if sha(file) != checks[file.name]:
                raise ValueError("Raw INCART identity check failed")
        name = str(raw / record)
        path = wfdb.rdrecord(name)
        ann = wfdb.rdann(name, "atr")
        if path.fs != 257 or path.n_sig != 12 or any(unit.lower() != "mv" for unit in path.units):
            raise ValueError("Unexpected physical sampling metadata")
        positions = [list(map(str.upper, path.sig_name)).index(lead) for lead in leads]
        for rr, rr_rel, geom, log_geom, win_euc, win_riem, y in extract_record(
            path, ann, positions, support, flip_labels_for_leak_test=flip_labels_for_leak_test
        ):
            parts.append((rr, rr_rel, geom, log_geom, win_euc, win_riem, y, np.repeat(mapping[record], len(y))))
        if not flip_labels_for_leak_test:
            print(f"verified and extracted {order}/{len(records)} records", flush=True)
    return tuple(np.concatenate(col) for col in zip(*parts)), support


ARM_NAMES = (
    "RR",
    "RR_rel",
    "RR_plus_pop_corr",
    "RR_plus_pop_riem",
    "RR_plus_win_euc",
    "RR_plus_win_riem",
    "RR_rel_plus_win_euc",
    "RR_rel_plus_win_riem",
    "win_riem_only",
)


def predict(rr, rr_rel, matrices, log_matrices, win_euc, win_riem, y, groups):
    pr = np.full((len(y), len(ARM_NAMES)), np.nan)
    folds = np.full(len(y), -1)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds_count = []
    x_raw = matrices[:, TRI[0], TRI[1]]

    for fold, (fit, test) in enumerate(split.split(rr, y, groups)):
        if set(groups[fit]) & set(groups[test]) or set(y[fit]) != {0, 1} or set(y[test]) != {0, 1}:
            raise ValueError("Invalid patient fold or missing N/V outcome in a fold")
        _, patient_index, count = np.unique(groups[fit], return_inverse=True, return_counts=True)
        weight = 1.0 / count[patient_index]
        weight /= weight.mean()

        reference = riemann.expm_sym(np.average(log_matrices[fit], axis=0, weights=weight))
        whitening = riemann.invsqrtm(reference)
        tangent = riemann.logm(whitening @ matrices @ whitening)[:, TRI[0], TRI[1]]

        feature_sets = (
            rr,
            rr_rel,
            np.c_[rr, x_raw],
            np.c_[rr, tangent],
            np.c_[rr, win_euc],
            np.c_[rr, win_riem],
            np.c_[rr_rel, win_euc],
            np.c_[rr_rel, win_riem],
            win_riem,
        )
        for arm, x in enumerate(feature_sets):
            scale = StandardScaler().fit(x[fit], sample_weight=weight)
            lr = LogisticRegression(C=1.0, max_iter=1500).fit(
                scale.transform(x[fit]), y[fit], sample_weight=weight
            )
            if lr.n_iter_[0] >= lr.max_iter:
                raise ValueError(f"Classifier did not converge for arm {ARM_NAMES[arm]} fold {fold}")
            pr[test, arm] = lr.predict_proba(scale.transform(x[test]))[:, 1]
        if np.any(folds[test] != -1):
            raise ValueError("Repeated fold prediction")
        folds[test] = fold
        folds_count.append(len(np.unique(groups[test])))
        print(f"completed fold {fold + 1}/5 (test patients={folds_count[-1]})", flush=True)

    if not np.isfinite(pr).all():
        raise ValueError("Incomplete out-of-fold scores")
    return pr, folds, folds_count


def ap_bootstrap(y, scores, group_indices, patient_sizes, draws):
    order = np.argsort(-scores, kind="stable")
    change = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    ordered_y = y[order]
    ordered_groups = group_indices[order]
    weights = 1.0 / patient_sizes[ordered_groups]
    values = []
    for batch in np.array_split(draws, min(250, len(draws))):
        measures = batch[:, ordered_groups] * weights
        positive = np.add.reduceat(measures * ordered_y, change, axis=1)
        seen = np.cumsum(np.add.reduceat(measures, change, axis=1), axis=1)
        precision = np.divide(np.cumsum(positive, axis=1), seen, out=np.zeros_like(seen), where=seen > 0)
        denominators = positive.sum(axis=1)
        values.extend(
            np.divide(
                (precision * positive).sum(axis=1),
                denominators,
                out=np.full(len(batch), np.nan),
                where=denominators > 0,
            )
        )
    return np.asarray(values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw_root", type=Path)
    p.add_argument("legacy_json", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)

    legacy = json.loads(a.legacy_json.read_text())
    (rr, rr_rel, matrices, log_matrices, win_euc, win_riem, y, groups), support = extract(
        a.raw_root, legacy, a.smoke
    )

    if not (
        np.isfinite(rr).all()
        and np.isfinite(rr_rel).all()
        and np.isfinite(win_euc).all()
        and np.isfinite(win_riem).all()
    ):
        raise ValueError("Non-finite extracted features detected")

    summary = {
        "status": "smoke" if a.smoke else "exploratory",
        "patients": int(len(np.unique(groups))),
        "beats_N": int(np.sum(y == 0)),
        "beats_V": int(y.sum()),
        "geometry_shape": list(matrices.shape),
        "support": dict(support),
        "source_sha256": sha(Path(__file__)),
        "arms": list(ARM_NAMES),
    }

    if a.smoke:
        # Strict label-leakage invariance test on the same 2 real records
        (rr2, rr_rel2, _, _, win_euc2, win_riem2, y2, _), _ = extract(
            a.raw_root, legacy, smoke=True, flip_labels_for_leak_test=True
        )
        max_diff_rr_rel = float(np.max(np.abs(rr_rel - rr_rel2)))
        max_diff_euc = float(np.max(np.abs(win_euc - win_euc2)))
        max_diff_riem = float(np.max(np.abs(win_riem - win_riem2)))
        if max_diff_rr_rel > 0.0 or max_diff_euc > 0.0 or max_diff_riem > 0.0:
            raise ValueError(
                f"Label leakage detected! diffs: rr_rel={max_diff_rr_rel}, euc={max_diff_euc}, riem={max_diff_riem}"
            )
        if not np.array_equal(y, 1 - y2):
            raise ValueError("Label flip sanity check failed")
        summary["label_invariance_check"] = {
            "passed": True,
            "max_diff_rr_rel": max_diff_rr_rel,
            "max_diff_win_euc": max_diff_euc,
            "max_diff_win_riem": max_diff_riem,
        }
    else:
        probabilities, folds, fold_counts = predict(rr, rr_rel, matrices, log_matrices, win_euc, win_riem, y, groups)
        _, indices, sizes = np.unique(groups, return_inverse=True, return_counts=True)
        weights = 1.0 / sizes[indices]
        rng = np.random.default_rng(42)
        multiplicity = rng.multinomial(len(sizes), np.full(len(sizes), 1.0 / len(sizes)), size=5000)

        ap = np.asarray([average_precision_score(y, arm, sample_weight=weights) for arm in probabilities.T])
        auroc = np.asarray([roc_auc_score(y, arm, sample_weight=weights) for arm in probabilities.T])
        draws = np.stack([ap_bootstrap(y, arm, indices, sizes, multiplicity) for arm in probabilities.T])

        full_draws = ap_bootstrap(y, probabilities[:, 0], indices, sizes, np.ones((1, len(sizes))))
        if not np.allclose(full_draws[0], ap[0], rtol=0, atol=1e-12):
            raise ValueError("Bootstrap AP does not reproduce sklearn AP")
        valid = np.isfinite(draws).all(axis=0)
        if np.sum(valid) < 4500:
            raise ValueError("Insufficient evaluable patient bootstrap draws")

        # Also compute per-patient AP for interpretability (number of patients improved)
        unique_patients = np.unique(groups)
        per_patient_ap = {name: [] for name in ARM_NAMES}
        evaluable_patients = 0
        for p_id in unique_patients:
            pm = groups == p_id
            if len(np.unique(y[pm])) < 2:
                continue
            evaluable_patients += 1
            for arm_idx, name in enumerate(ARM_NAMES):
                per_patient_ap[name].append(float(average_precision_score(y[pm], probabilities[pm, arm_idx])))

        summary["patient_groups_per_fold"] = fold_counts
        summary["evaluable_dual_class_patients"] = evaluable_patients
        summary["metrics"] = {
            name: {
                "AP": float(ap[i]),
                "AUROC": float(auroc[i]),
                "patient_median_AP": float(np.median(per_patient_ap[name])),
            }
            for i, name in enumerate(ARM_NAMES)
        }
        summary["valid_bootstrap"] = int(np.sum(valid))

        contrast_pairs = (
            ("RR_plus_win_riem", "RR"),
            ("RR_plus_win_euc", "RR"),
            ("RR_plus_win_riem", "RR_plus_win_euc"),
            ("RR_plus_win_riem", "RR_plus_pop_riem"),
            ("RR_plus_win_riem", "RR_plus_pop_corr"),
            ("RR_rel_plus_win_riem", "RR_rel"),
            ("RR_rel_plus_win_euc", "RR_rel"),
            ("RR_rel_plus_win_riem", "RR_rel_plus_win_euc"),
            ("RR_rel_plus_win_riem", "RR"),
            ("win_riem_only", "RR"),
        )
        name_to_idx = {n: i for i, n in enumerate(ARM_NAMES)}
        contrasts = {}
        for a_name, b_name in contrast_pairs:
            ai, bi = name_to_idx[a_name], name_to_idx[b_name]
            diff_draws = (draws[ai] - draws[bi])[valid]
            pa = np.asarray(per_patient_ap[a_name])
            pb = np.asarray(per_patient_ap[b_name])
            contrasts[f"{a_name}_minus_{b_name}"] = {
                "delta_ap": float(ap[ai] - ap[bi]),
                "ci95": np.percentile(diff_draws, [2.5, 97.5]).tolist(),
                "delta_auroc": float(auroc[ai] - auroc[bi]),
                "patients_improved": int(np.sum(pa > pb)),
                "patients_total": int(len(pa)),
            }
        summary["contrasts"] = contrasts

    a.output.mkdir(parents=True, mode=0o700)
    if not a.smoke:
        np.savez_compressed(a.output / "predictions.npz", y=y, groups=indices, folds=folds, scores=probabilities)
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
