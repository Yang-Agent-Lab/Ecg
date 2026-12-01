"""CPU orchestration. Formal fitting is gated on both frozen checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
import platform

import numpy as np
import scipy
import sklearn
import torch

from inputs import HELD, OUT, SEEDS, cache_paths, digest, fold, load_data, write_json
from model import ARMS, clean_geometry, run_fold


def work(task):
    seed, held, phase = task
    arrays, metadata = run_fold(DATA, GEOMETRY, seed, held)
    _, val, target = fold(DATA, held)
    arrays.update(val_rows=DATA["rows"][val], target_rows=DATA["rows"][target])
    stem = OUT / f"{phase}_{seed}_{held}"
    path = stem.with_suffix(".npz")
    temp = stem.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)
    write_json(stem.with_suffix(".json"), metadata)
    print(f"FOLD_READY {phase} seed={seed} held={held} arms={len(ARMS)}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("replay", "formal"))
    parser.add_argument("--workers", type=int, choices=range(4, 9), default=6)
    args = parser.parse_args()
    global DATA, GEOMETRY
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Expected CPU-only environment")
    audit = json.loads((OUT / "historical_audit.json").read_text())
    if not audit["passed"]:
        raise RuntimeError("Historical anchors must pass first")
    if args.phase == "formal":
        replay = json.loads((OUT / "determinism.json").read_text())
        if not replay["passed"] or replay["max_abs_error"] != 0.:
            raise RuntimeError("Determinism must pass first")
        for name, expected in replay["source_sha256"].items():
            if digest(OUT / name) != expected:
                raise RuntimeError(f"Implementation changed after determinism: {name}")
    DATA = load_data()
    GEOMETRY = clean_geometry(DATA["rows"])
    if args.phase == "replay":
        tasks = [(SEEDS[0], held, phase) for phase in ("replay_a", "replay_b") for held in HELD]
    else:
        tasks = [(seed, held, "formal") for seed in SEEDS for held in HELD]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        for _ in pool.map(work, tasks):
            pass
    if args.phase == "replay":
        errors = {}
        metadata_exact = True
        for held in HELD:
            a, b = (OUT / f"replay_{phase}_{SEEDS[0]}_{held}.npz" for phase in ("a", "b"))
            with np.load(a, allow_pickle=False) as left, np.load(b, allow_pickle=False) as right:
                if left.files != right.files:
                    raise RuntimeError("Determinism arrays differ in coverage")
                errors[held] = {name: float(np.max(np.abs(left[name] - right[name]))) for name in left.files}
            metadata_exact &= (a.with_suffix(".json").read_bytes() == b.with_suffix(".json").read_bytes())
        checks = max(max(fold_errors.values()) for fold_errors in errors.values())
        result = {"passed": checks == 0. and metadata_exact, "max_abs_error": checks,
                  "all_metadata_identical": metadata_exact, "errors": errors, "seed": SEEDS[0],
                  "scope": "two independent complete fits for every LOSO fold at one representative seed",
                  "source_sha256": {name: digest(OUT / name) for name in ("inputs.py", "model.py", "run.py")},
                  "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                  "numpy": np.__version__, "scipy": scipy.__version__,
                                  "sklearn": sklearn.__version__, "device": "cpu", "workers": args.workers}}
        write_json(OUT / "determinism.json", result)
        print(f"DETERMINISM passed={result['passed']} max_abs_error={checks:.3e}", flush=True)
        if not result["passed"]:
            raise RuntimeError("Independent deterministic replay failed")
    else:
        print(f"FORMAL_PREDICTIONS_READY folds={len(tasks)} arms={len(ARMS)}", flush=True)


if __name__ == "__main__":
    main()
