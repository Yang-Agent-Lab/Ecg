"""Summarize paired V/N geometry using frozen INCART r6 reference windows."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import dprobe_incart as incart
import dprobe_mechanism as mechanism
import riemann
from dprobe_features import robust_mean


MODE = "local_refined_50ms"


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def window_key(window):
    return window["record"], int(window["window_start"])


def frozen_windows(splits):
    index = {}
    for patient, split in splits.items():
        for part in ("reference_windows", "evaluation_windows"):
            for window in split[part]:
                key = window_key(window)
                if key in index:
                    raise ValueError("Non-unique reference or evaluation window")
                index[key] = patient, part
    return index


def collect_windows(root, mapping, index):
    observed = {}
    for record in sorted({record for record, _ in index}):
        for window in mechanism.iter_record_windows(root, record):
            key = record, window["window_start_original_samples"]
            if key not in index:
                continue
            patient, _ = index[key]
            if key in observed or str(mapping[record]) != patient or window["status"] != "ok":
                raise ValueError("Frozen window identity or status differs from r6")
            observed[key] = window["modes"][MODE]
    if set(observed) != set(index):
        raise ValueError("Some frozen r6 windows are missing")
    return observed


def patient_differences(observed, splits):
    rows = []
    for patient, split in sorted(splits.items()):
        reference = [observed[window_key(window)] for window in split["reference_windows"]]
        normals = np.concatenate([
            entry["covariances"][entry["labels"] == "N"]
            for entry in reference if np.any(entry["labels"] == "N")
        ])
        if len(normals) != splits[patient]["reference_N_beats"]:
            raise ValueError("Number of normal reference beats differs from r6")
        center, diagnostic = robust_mean(normals)
        if diagnostic["status"] != "converged":
            raise ValueError("Previously converged r6 reference no longer converges")
        evaluated = defaultdict(list)
        for window in split["evaluation_windows"]:
            entry = observed[window_key(window)]
            distances = riemann.distance_riemann(center, entry["covariances"]) ** 2
            if not np.all(np.isfinite(distances)):
                raise ValueError("Non-finite distance for frozen evaluation window")
            for label in ("N", "V"):
                evaluated[label].extend(distances[entry["labels"] == label])
        row = {"normal_beats": len(evaluated["N"]), "pvc_beats": len(evaluated["V"])}
        delta = None
        if row["normal_beats"] and row["pvc_beats"]:
            delta = float(np.median(evaluated["V"]) - np.median(evaluated["N"]))
        rows.append({**row, "delta_squared_distance": delta})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--legacy-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    legacy = json.loads(args.legacy_summary.read_text())
    root = args.recovery_root / "raw"
    if (legacy["mapping_records"], legacy["mapping_patients"]) != (75, 32):
        raise ValueError("Expected the r6 cohort of 75 records and 32 patients")
    manifest = args.recovery_root / "files.jsonl"
    if file_sha(manifest) != legacy["source_manifest_sha256"]:
        raise ValueError("Recovery manifest differs from r6")
    sources = {"mechanism": mechanism.__file__, "incart": incart.__file__,
               "robust_mean": __import__("dprobe_features").__file__}
    for name, location in sources.items():
        if file_sha(location) != legacy["source_sha256"][name]:
            raise ValueError(f"Source {name} differs from r6")
    checksums = {item["name"]: item["sha256"] for item in map(json.loads, manifest.read_text().splitlines())
                 if item["status"] == "ok"}
    mapping_path = root / "files-patients-diagnoses.txt"
    if file_sha(mapping_path) != checksums[mapping_path.name]:
        raise ValueError("INCART patient mapping differs from r6")
    mapping = incart.official_mapping(mapping_path)
    if (len(mapping), len(set(mapping.values()))) != (75, 32):
        raise ValueError("INCART patient mapping does not contain the original cohort")
    splits = legacy["cross_window_normal_reference"]["splits"][MODE]
    if args.smoke:
        first = min(splits)
        splits = {first: splits[first]}
    index = frozen_windows(splits)
    for record in sorted({record for record, _ in index}):
        for extension in (".hea", ".dat", ".atr"):
            path = root / (record + extension)
            if file_sha(path) != checksums[path.name]:
                raise ValueError("An INCART waveform or annotation differs from r6")
    print(f"verified records, source digests and {len(index)} frozen windows", flush=True)
    data = collect_windows(root, mapping, index)
    rows = patient_differences(data, splits)
    effects = np.asarray([row["delta_squared_distance"] for row in rows
                          if row["delta_squared_distance"] is not None])
    result = {"mode": MODE, "old_summary_sha256": file_sha(args.legacy_summary),
              "script_sha256": file_sha(__file__), "smoke": args.smoke,
              "patients_in_cohort": len(set(mapping.values())),
              "patients_with_frozen_windows": len(rows),
              "patients_with_both_classes": len(effects), "patients_positive": int(np.sum(effects > 0)),
              "frozen_windows_verified": len(index), "seed": 42}
    if not args.smoke and len(effects) >= 2:
        draws = np.random.default_rng(42).choice(effects, (5000, len(effects)), replace=True)
        low, high = np.percentile(np.median(draws, axis=1), [2.5, 97.5])
        result.update(median_delta=float(np.median(effects)), ci95=[float(low), float(high)],
                      bootstrap_repetitions=5000, reached_development_criterion=bool(low > 0))
    elif not args.smoke:
        result["status"] = "not_evaluable"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump({**result, "paired_patient_summary": rows}, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
