"""Read existing result CSVs without fitting models or changing their contents.

Usage: python3 audit_results.py --results /path/to/results
Only reported coverage can be checked; equal patient IDs, preprocessing and
checkpoint provenance still require the original run records and data metadata.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


SOURCES = ("PTB-XL", "Chapman-Ningbo", "Georgia", "CPSC")
SEEDS = (42, 52, 62)
METRICS = ("auroc", "f1", "precision", "recall")
CANONICAL = {"loso_per_class.csv", "minirocket_per_class.csv",
             "ablation_per_class.csv", "controls_per_class.csv"}


def finite_number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite metric")
    if not 0 <= value <= 1:
        raise ValueError("metric outside [0, 1]")
    return value


def classify(path, row, summary, rocket_lib):
    name = path.name
    protocol = "strict_dg"
    implementation = "reported"
    if name == "loso_per_class.csv":
        variant = row["variant"]
        if variant not in {"none", "train_rc"}:
            protocol = "test_time_adaptation" if variant in {"test_rc", "test_rc_stretch"} else "unknown"
        model = f"riemann/{variant}/{row['featset']}"
    elif name == "minirocket_per_class.csv":
        model = "minirocket"
        implementation = rocket_lib.get((row["test_source"], int(row["seed"])), "unknown")
    elif name == "ablation_per_class.csv":
        model = f"ablation/{row['ablation']}"
    elif name == "controls_per_class.csv":
        model = f"control/{row['control']}"
    else:
        model = row["variant"].removeprefix("deep_")
        if model == "fuse":
            # The per-class CSV omits the alignment variant. Prefer its summary;
            # a filename is a label, and is not proof of the executed configuration.
            variant = summary.get("variant", "unknown")
            model = f"fuse/{variant}/{row['featset']}"
            protocol = ("strict_dg" if variant in {"none", "train_rc"} else
                        "test_time_adaptation" if variant in {"test_rc", "test_rc_stretch"} else "unknown")
    return model, protocol, implementation


def load_rows(root):
    rows, files, errors = [], [], []
    for path in sorted(root.rglob("*_per_class.csv")):
        if path.name not in CANONICAL and not path.name.startswith(("cnn_", "cnn_aug_", "coral_", "fuse_")):
            continue
        files.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        summary, rocket_lib = {}, {}
        try:
            if path.name == "minirocket_per_class.csv":
                p = path.with_name("minirocket_summary.csv")
                if p.exists():
                    with p.open(encoding="utf-8-sig", newline="") as f:
                        for record in csv.DictReader(f):
                            key = (record["test_source"], int(record["seed"]))
                            if key in rocket_lib:
                                raise ValueError("duplicate MiniRocket summary key")
                            rocket_lib[key] = record.get("lib", "unknown")
                    files.append({"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
            elif path.name not in CANONICAL:
                p = path.with_name(path.name.replace("_per_class.csv", "_summary.json"))
                if p.exists():
                    summary = json.loads(p.read_text(encoding="utf-8"))
                    files.append({"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
            with path.open(encoding="utf-8-sig", newline="") as f:
                for line, raw in enumerate(csv.DictReader(f), 2):
                    try:
                        model, protocol, implementation = classify(path, raw, summary, rocket_lib)
                        row = {"model": model, "source": raw["test_source"], "seed": int(raw["seed"]),
                               "cls": raw["cls"], "protocol": protocol, "implementation": implementation,
                               "file": str(path), "line": line}
                        if not row["cls"]:
                            raise ValueError("empty class")
                        for metric in METRICS:
                            row[metric] = finite_number(raw[metric])
                        row["n"] = int(raw["n"])
                        row["n_pos"] = int(raw["n_pos"])
                        if not 0 < row["n_pos"] < row["n"]:
                            raise ValueError("invalid class denominator")
                        rows.append(row)
                    except (KeyError, ValueError, TypeError) as exc:
                        errors.append({"file": str(path), "line": line, "error": str(exc)})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({"file": str(path), "error": str(exc)})
    return rows, files, errors


def analyze(rows, sources=SOURCES, seeds=SEEDS):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["source"], row["seed"]].append(row)
    folds, support = {}, defaultdict(dict)
    for (model, source, seed), records in sorted(groups.items()):
        labels = [r["cls"] for r in records]
        unique = len(set(labels)) == len(labels)
        fold = {"model": model, "source": source, "seed": seed, "classes": sorted(set(labels)),
                "duplicate_classes": sorted({c for c in labels if labels.count(c) > 1}),
                "metrics": {m: statistics.mean(r[m] for r in records) if unique else None for m in METRICS}}
        folds[model, source, seed] = fold
        support[source, seed][model] = sorted({(r["cls"], r["n"], r["n_pos"]) for r in records})
    mismatches = []
    for (source, seed), models in sorted(support.items()):
        # Different reporting subsets can explain a mismatch; this is a warning
        # against direct averaging, not proof that any model has a wrong score.
        if len({tuple(v) for v in models.values()}) > 1:
            mismatches.append({"source": source, "seed": seed, "reported_support": models})
    expected = {(s, k) for s in sources for k in seeds}
    models = []
    for model in sorted({r["model"] for r in rows}):
        present = {(s, k) for m, s, k in groups if m == model}
        missing = sorted(expected - present)
        unexpected = sorted(present - expected)
        duplicates = any(f["duplicate_classes"] for key, f in folds.items() if key[0] == model)
        impl = sorted({r["implementation"] for r in rows if r["model"] == model})
        protocols = sorted({r["protocol"] for r in rows if r["model"] == model})
        complete = not missing and not unexpected and not duplicates
        per_seed = []
        for seed in seeds:
            if all((model, source, seed) in folds and not folds[model, source, seed]["duplicate_classes"] for source in sources):
                per_seed.append({"seed": seed, **{m: statistics.mean(folds[model, s, seed]["metrics"][m] for s in sources) for m in METRICS}})
        aggregate = {m: {"mean": statistics.mean(x[m] for x in per_seed) if complete else None,
                         "seed_sd": statistics.stdev(x[m] for x in per_seed) if complete and len(per_seed) > 1 else None}
                     for m in METRICS}
        mismatch = any(model in item["reported_support"] for item in mismatches)
        reasons = []
        if not complete:
            reasons.append("incomplete_or_duplicate_reported_coverage")
        if mismatch:
            reasons.append("different_reported_class_support")
        if protocols != ["strict_dg"]:
            reasons.append("protocol_not_verified_strict_dg")
        if any(v in {"fake", "unknown", ""} for v in impl):
            reasons.append("implementation_fake_or_unverified")
        models.append({"model": model, "reported_fold_count": len(present), "expected_fold_count": len(expected),
                       "missing": [{"source": s, "seed": k} for s, k in missing],
                       "unexpected": [{"source": s, "seed": k} for s, k in unexpected],
                       "protocols": protocols, "implementations": impl,
                       "complete_reported_coverage": complete, "comparison_warnings": reasons,
                       "equal_source_aggregate": aggregate})
    return {"expected_sources": list(sources), "expected_seeds": list(seeds),
            "models": models, "folds": list(folds.values()), "support_mismatches": mismatches,
            "limits": ["Reported rows do not prove identical patient IDs, preprocessing, or checkpoint provenance.",
                       "Matching class counts do not verify label availability against the original data.",
                       "No paired significance or scientific gain is inferred from this report."]}


def self_test():
    def row(model="cnn", source="A", seed=42, cls="AF", implementation="reported"):
        return dict(model=model, source=source, seed=seed, cls=cls, protocol="strict_dg",
                    implementation=implementation, n=10, n_pos=4, **{m: 0.7 for m in METRICS})
    one = analyze([row()], sources=("A", "B"), seeds=(42,))
    assert not one["models"][0]["complete_reported_coverage"]
    assert one["models"][0]["equal_source_aggregate"]["auroc"]["mean"] is None
    mismatch = analyze([row(), row(model="lr", cls="PVC")], sources=("A",), seeds=(42,))
    assert len(mismatch["support_mismatches"]) == 1
    duplicate = analyze([row(), row()], sources=("A",), seeds=(42,))
    assert duplicate["folds"][0]["metrics"]["auroc"] is None
    single = analyze([row()], sources=("A",), seeds=(42,))
    assert single["models"][0]["equal_source_aggregate"]["auroc"]["seed_sd"] is None
    fake = analyze([row(model="minirocket", implementation="fake")], sources=("A",), seeds=(42,))
    assert "implementation_fake_or_unverified" in fake["models"][0]["comparison_warnings"]
    return {"status": "passed", "checks": 5, "kind": "audit_logic_only_no_model_training"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False, indent=2))
        return
    if args.results is None:
        parser.error("--results is required unless --self-test is used")
    root = args.results.expanduser().resolve()
    if not root.is_dir():
        print(json.dumps({"status": "missing_input", "results_dir": str(root)}, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    rows, files, errors = load_rows(root)
    report = analyze(rows, seeds=tuple(args.seeds))
    report.update(status="input_errors" if errors else "reported_rows_audited" if rows else "no_result_rows",
                  results_dir=str(root), files=files, input_errors=errors)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    if errors or not rows:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
