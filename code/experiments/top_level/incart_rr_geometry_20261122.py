"""INCART grouped, paired RR-only exploratory diagnostic."""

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


def extract_record(path, ann, width, support):
    for start in range(0, path.sig_len - 2569, 2570):
        block = resample_poly(path.p_signal[start:start+2570, width].T, 100, 257, axis=1)
        selected = (ann.sample >= start) & (ann.sample < start + 2570)
        centers = np.rint((ann.sample[selected] - start) * 100 / 257).astype(int)
        peaks, labels = align_annotations(block, centers, np.asarray(ann.symbol)[selected], refine=True)
        if np.any(np.diff(peaks) <= 0):
            raise ValueError("Non-monotone refined peaks")
        for code in ("N", "V"):
            support[f"available_{code}"] += int(np.sum(labels == code))
        eligible = np.flatnonzero(np.isin(labels, ("N", "V")))
        eligible = eligible[(eligible > 0) & (eligible < len(peaks) - 1)]
        if not len(eligible):
            continue
        wave = highpass(block, block.shape[1])[SELECT]
        snippets = wave[:, peaks[eligible, None] + np.arange(-10, 15)].transpose(1, 0, 2)
        centered = snippets - snippets.mean(axis=2, keepdims=True)
        norm = np.linalg.norm(centered, axis=2, keepdims=True)
        good = (norm > 0).all(axis=(1, 2)) & np.isfinite(norm).all(axis=(1, 2))
        index = eligible[good]
        if not len(index):
            continue
        normalized = centered[good] / norm[good]
        correlations = .95 * (normalized @ normalized.transpose(0, 2, 1)) + .05 * np.eye(8)
        previous = peaks[index] - peaks[index - 1]
        following = peaks[index + 1] - peaks[index]
        yield np.column_stack((previous, following)) / 100, correlations, (labels[index] == "V").astype(int)


def extract(root, legacy, smoke):
    raw = root / "raw"
    manifest = root / "files.jsonl"
    if sha(manifest) != legacy["source_manifest_sha256"]:
        raise ValueError("INCART source manifest differs from the verified r6 cohort")
    checks = {row["name"]: row["sha256"] for row in map(json.loads, manifest.read_text().splitlines())
              if row["status"] == "ok"}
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
        for rr, geom, y in extract_record(path, ann, positions, support):
            parts.append((rr, geom, y, np.repeat(mapping[record], len(y))))
        print(f"verified and extracted {order}/{len(records)} records", flush=True)
    return tuple(np.concatenate(col) for col in zip(*parts)), support


def predict(rr, matrices, y, groups):
    pr = np.full((len(y), 3), np.nan)
    folds = np.full(len(y), -1)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds_count = []
    log_matrices = riemann.logm(matrices)
    x_raw = matrices[:, TRI[0], TRI[1]]
    for fold, (fit, test) in enumerate(split.split(rr, y, groups)):
        if set(groups[fit]) & set(groups[test]) or set(y[fit]) != {0, 1} or set(y[test]) != {0, 1}:
            raise ValueError("Invalid patient fold or missing N/V outcome in a fold")
        _, patient_index, count = np.unique(groups[fit], return_inverse=True, return_counts=True)
        weight = 1 / count[patient_index]
        weight /= weight.mean()
        reference = riemann.expm_sym(np.average(log_matrices[fit], axis=0, weights=weight))
        whitening = riemann.invsqrtm(reference)
        tangent = riemann.logm(whitening @ matrices @ whitening)[:, TRI[0], TRI[1]]
        for arm, x in enumerate((rr, np.c_[rr, x_raw], np.c_[rr, tangent])):
            scale = StandardScaler().fit(x[fit], sample_weight=weight)
            lr = LogisticRegression(C=1, max_iter=1500).fit(scale.transform(x[fit]), y[fit], sample_weight=weight)
            if lr.n_iter_[0] >= lr.max_iter:
                raise ValueError("Classifier did not converge")
            pr[test, arm] = lr.predict_proba(scale.transform(x[test]))[:, 1]
        if np.any(folds[test] != -1):
            raise ValueError("Repeated fold prediction")
        folds[test] = fold
        folds_count.append(len(np.unique(groups[test])))
    if not np.isfinite(pr).all():
        raise ValueError("Incomplete out-of-fold scores")
    return pr, folds, folds_count


def ap_bootstrap(y, scores, group_indices, patient_sizes, draws):
    order = np.argsort(-scores, kind="stable")
    change = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    ordered_y = y[order]
    ordered_groups = group_indices[order]
    weights = 1 / patient_sizes[ordered_groups]
    values = []
    for batch in np.array_split(draws, min(250, len(draws))):
        measures = batch[:, ordered_groups] * weights
        positive = np.add.reduceat(measures * ordered_y, change, axis=1)
        seen = np.cumsum(np.add.reduceat(measures, change, axis=1), axis=1)
        precision = np.divide(np.cumsum(positive, axis=1), seen, out=np.zeros_like(seen), where=seen > 0)
        denominators = positive.sum(axis=1)
        values.extend(np.divide((precision * positive).sum(axis=1), denominators,
                                out=np.full(len(batch), np.nan), where=denominators > 0))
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
    (rr, matrices, y, groups), support = extract(a.raw_root, json.loads(a.legacy_json.read_text()), a.smoke)
    names = ("RR", "RR_plus_correlation", "RR_plus_Riemannian")
    summary = {"status": "smoke" if a.smoke else "exploratory", "patients": len(np.unique(groups)),
               "beats_N": int(np.sum(y == 0)), "beats_V": int(y.sum()), "geometry_shape": list(matrices.shape),
               "support": support, "source_sha256": sha(Path(__file__)), "includes_qrs_width": False}
    if not a.smoke:
        probabilities, folds, fold_counts = predict(rr, matrices, y, groups)
        _, indices, sizes = np.unique(groups, return_inverse=True, return_counts=True)
        weights = 1 / sizes[indices]
        rng = np.random.default_rng(42)
        multiplicity = rng.multinomial(len(sizes), np.full(len(sizes), 1 / len(sizes)), size=5000)
        ap = np.asarray([average_precision_score(y, arm, sample_weight=weights) for arm in probabilities.T])
        draws = np.stack([ap_bootstrap(y, arm, indices, sizes, multiplicity) for arm in probabilities.T])
        full_draws = ap_bootstrap(y, probabilities[:, 0], indices, sizes, np.ones((1, len(sizes))))
        if not np.allclose(full_draws[0], ap[0], rtol=0, atol=1e-12):
            raise ValueError("Bootstrap AP does not reproduce sklearn AP")
        valid = np.isfinite(draws).all(axis=0)
        if np.sum(valid) < 4500:
            raise ValueError("Insufficient evaluable patient bootstrap draws")
        summary["patient_groups_per_fold"] = fold_counts
        summary["metrics"] = {
            name: {"AP": ap[arm], "AUROC": roc_auc_score(y, probabilities[:, arm], sample_weight=weights)}
            for arm, name in enumerate(names)
        }
        summary["valid_bootstrap"] = int(np.sum(valid))
        summary["contrasts"] = {
            f"{names[added]}_minus_{names[base]}": {"delta_ap": ap[added]-ap[base],
                "ci95": np.percentile((draws[added]-draws[base])[valid], [2.5, 97.5]).tolist()}
            for added, base in ((1, 0), (2, 0), (2, 1))
        }
    a.output.mkdir(parents=True, mode=0o700)
    if not a.smoke:
        np.savez_compressed(a.output / "predictions.npz", y=y, groups=indices, folds=folds, scores=probabilities)
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
