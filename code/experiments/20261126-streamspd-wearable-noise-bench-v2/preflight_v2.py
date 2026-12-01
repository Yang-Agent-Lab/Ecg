"""Synthetic audit of the revised preregistration. Time-varying results are diagnostic."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh


def airm(cov, baseline):
    return float(np.linalg.norm(np.log(eigvalsh(cov, baseline))))


def covariance(window):
    centered = window - window.mean(axis=0)
    return centered.T @ centered / (len(window) - 1)


def transform(matrix, mixing):
    return mixing @ matrix @ mixing.T


def regularized(cov, reference):
    return 0.999 * cov + 0.001 * reference


def baseline_update(baseline, current):
    values, vectors = np.linalg.eigh(baseline)
    root = (vectors * np.sqrt(values)) @ vectors.T
    inverse_root = (vectors / np.sqrt(values)) @ vectors.T
    values, vectors = np.linalg.eigh(transform(current, inverse_root))
    return transform((vectors * values**0.01) @ vectors.T, root)


def simulate(dimension, perturbation):
    rng = np.random.default_rng(20261126 + dimension)
    clean_window = rng.normal(size=(77, dimension))
    cov = covariance(clean_window)
    reference = covariance(rng.normal(size=(77, dimension)))
    rng_basis, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    next_window = clean_window.copy()
    next_window[:, 0] *= 1.1
    next_cov = covariance(next_window)

    def mixing_at(fraction):
        if perturbation == "gain":
            gain = np.linspace(0.3, 3.0, dimension)
            return np.diag(gain**fraction)
        theta = np.pi * fraction / 3
        rotation = np.eye(dimension)
        rotation[:2, :2] = [[np.cos(theta), -np.sin(theta)],
                            [np.sin(theta), np.cos(theta)]]
        return transform(rotation, rng_basis)

    # Gain ramps over 30 s at 0.10 s per window. Posture has slow drift
    # plus a step at 180 s. Rotations have condition number one.
    if perturbation == "gain":
        fractions = np.linspace(0, 1, 301)
    else:
        fractions = np.concatenate((np.linspace(0, 0.2, 1800), [0.8]))
    baseline_clean = regularized(cov, reference)
    baseline_observed = baseline_clean.copy()
    previous = np.eye(dimension)
    previous_coordinate_errors = []
    common_coordinate_errors = []
    stream_errors = []
    replay_trace = []
    for fraction in fractions:
        mixing = mixing_at(fraction)
        current_clean = regularized(next_cov, reference)
        current_observed = regularized(transform(next_cov, mixing), transform(reference, mixing))
        current_in_previous_coordinates = transform(current_clean, previous)
        common_baseline = transform(baseline_clean, mixing)
        clean_score = airm(current_clean, baseline_clean)
        common_coordinate_errors.append(abs(airm(current_observed, common_baseline) - clean_score))
        previous_coordinate_errors.append(
            abs(airm(current_observed, transform(baseline_clean, previous)) -
                airm(current_in_previous_coordinates, transform(baseline_clean, previous)))
        )
        stream_errors.append(abs(airm(current_observed, baseline_observed) - clean_score))
        baseline_clean = baseline_update(baseline_clean, current_clean)
        baseline_observed = baseline_update(baseline_observed, current_observed)
        replay_trace.append(np.concatenate((
            [clean_score, common_coordinate_errors[-1],
             previous_coordinate_errors[-1], stream_errors[-1]],
            current_observed.ravel(), baseline_clean.ravel(), baseline_observed.ravel(),
        )))
        previous = mixing

    within_window = np.stack([mixing_at(fraction) for fraction in np.linspace(0.495, 0.505, len(clean_window))])
    observed_window = np.einsum("tij,tj->ti", within_window, clean_window)
    # If the same fixed transform applied to every sample, these matrices would agree.
    midpoint = mixing_at(0.5)
    within_window_error = airm(covariance(observed_window), transform(cov, midpoint))
    return np.asarray([max(common_coordinate_errors), max(previous_coordinate_errors),
                       max(stream_errors), within_window_error]), np.stack(replay_trace)


def inspect_folds():
    previous = Path(".scratch/20261123-incart-within-window-riemann/results/predictions.npz")
    with np.load(previous, allow_pickle=False) as data:
        patient_ids = data["groups"]
        fold_ids = data["folds"]
    groups_per_fold = [set(patient_ids[fold_ids == index]) for index in range(5)]
    total_patients = len(set.union(*groups_per_fold))
    assert total_patients == sum(map(len, groups_per_fold)) == 32
    assert set(fold_ids) == set(range(5))
    return {"patients": total_patients, "patients_per_fold": list(map(len, groups_per_fold))}


def inspect_inputs():
    root = Path("execution/d-mechanism-20261106-v1/incart-raw-20261106-v1/raw")
    headers = sorted(root.glob("I[0-9][0-9].hea"))
    assert len(headers) == 75
    assert all(header.with_suffix(ext).is_file() for header in headers for ext in [".dat", ".atr"])
    metadata = [path.read_text().splitlines()[0].split()[1:4] for path in headers]
    assert all(row == ["12", "257", "462600"] for row in metadata)
    noise = Path("<SERVER_HOME>/Ecg/sea-clutter-ecg-confirm-20261123/data/nstdb/1.0.0")
    metadata_noise = {}
    for name in ["em", "ma", "bw"]:
        assert (noise / f"{name}.dat").stat().st_size > 0
        channels, hz, samples = (noise / f"{name}.hea").read_text().splitlines()[0].split()[1:4]
        metadata_noise[name] = {"channels": int(channels), "sample_hz": int(hz), "samples": int(samples)}
    return {"incart": {"path": str(root.resolve()), "records": len(headers),
                       "channels": 12, "sample_hz": 257, "samples_per_record": 462600},
            "nstdb": {"path": str(noise), "records": metadata_noise,
                      "resample_up": 257, "resample_down": 360}}


def main():
    digest = hashlib.sha256(Path(__file__).with_name("registration.md").read_bytes()).hexdigest()
    if digest != "e76fe99b1575b766288c6bd1f30489281871ea49981f629499ca50fb766640da":
        raise ValueError("Unexpected preregistration SHA-256")
    report = {"registration_sha256": digest,
              "limit": 1e-10, "inputs": inspect_inputs(), "historical_folds": inspect_folds(),
              "comparisons": {}, "formal_experiment_started": False, "gpu_used": False}
    for dimension in (3, 4):
        for perturbation in ("gain", "posture"):
            first, first_trace = simulate(dimension, perturbation)
            second, second_trace = simulate(dimension, perturbation)
            report["comparisons"][f"{dimension}_lead_{perturbation}"] = dict(zip((
                "same_transform_score_error", "consecutive_transform_score_error",
                "streaming_ema_score_error", "within_window_covariance_mismatch"), first))
            report["comparisons"][f"{dimension}_lead_{perturbation}"]["synthetic_replay_error"] = float(
                max(np.max(np.abs(first - second)), np.max(np.abs(first_trace - second_trace))))
    rows = tuple(report["comparisons"].values())
    report["same_transform_pass"] = all(row["same_transform_score_error"] < report["limit"] for row in rows)
    report["same_transform_max_error"] = max(row["same_transform_score_error"] for row in rows)
    report["synthetic_replay_max_error"] = max(row["synthetic_replay_error"] for row in rows)
    report["time_varying_stream_is_diagnostic"] = True
    report["locked_datasets_accessed_by_this_script"] = []
    report["checked_transformation"] = "synchronized current-window and historical-baseline congruence"
    report["synthetic_replay_pass"] = all(row["synthetic_replay_error"] == 0 for row in rows)
    report["pass"] = report["same_transform_pass"] and report["synthetic_replay_pass"]
    output = Path(__file__).with_name("preflight_v2.json")
    with output.open("x") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
