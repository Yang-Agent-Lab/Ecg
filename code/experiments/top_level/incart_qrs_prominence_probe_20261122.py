"""Compare QRS boundary output on fixed mixed INCART evaluation windows."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import neurokit2 as nk
import numpy as np
import wfdb
from scipy.signal import butter, resample_poly, sosfiltfilt

from dprobe_mechanism import align_annotations


METHODS = {
    "dwt": ("dwt", {}),
    "prominence_default": ("prominence", {}),
    "prominence_wide_search": ("prominence", {"max_qrs_interval": 240, "max_r_basepoint_interval": 150}),
}
LEADS = "I II III AVR AVL AVF V1 V2 V3 V4 V5 V6".split()


def mixed_windows(previous, limit):
    mode = "local_refined_50ms"
    history = json.loads((previous / "summary.json").read_text())
    splits = history["cross_window_normal_reference"]["splits"][mode]
    evaluation = {(w["record"], w["window_start"]): patient
                  for patient, split in splits.items() for w in split["evaluation_windows"]}
    seen = set()
    with (previous / "windows.jsonl").open() as source:
        for line in source:
            w = json.loads(line)
            key = w["record"], w["window_start_original_samples"]
            patient = evaluation.get(key)
            data = w.get(mode, {})
            if patient is not None and patient not in seen and data.get("N") and data.get("V"):
                yield key, patient
                seen.add(patient)
                if len(seen) == limit:
                    return


def signal_for_window(raw, record, start):
    stem = str(raw / record)
    header = wfdb.rdheader(stem)
    ann = wfdb.rdann(stem, "atr")
    if header.fs != 257 or header.n_sig != 12 or any(unit.lower() != "mv" for unit in header.units):
        raise ValueError("Unexpected INCART acquisition metadata")
    left, right = max(0, start - 2570), min(header.sig_len, start + 5140)
    source = wfdb.rdrecord(stem, sampfrom=left, sampto=right).p_signal.T
    order = [list(map(str.upper, header.sig_name)).index(name) for name in LEADS]
    short = source[order, start - left:start + 2570 - left]
    selected = (ann.sample >= start) & (ann.sample < start + 2570)
    positions = np.rint((ann.sample[selected] - start) * 100 / 257).astype(int)
    p100, labels = align_annotations(resample_poly(short, 100, 257, axis=1), positions,
                                     np.asarray(ann.symbol)[selected], refine=True)
    target = start - left + np.rint(p100 * 257 / 100).astype(int)
    neighbors_left = ann.sample[(ann.sample >= left) & (ann.sample < start)] - left
    neighbors_right = ann.sample[(ann.sample >= start + 2570) & (ann.sample < right)] - left
    peaks = np.concatenate((neighbors_left, target, neighbors_right)).astype(int)
    if np.any(np.diff(peaks) <= 0):
        raise ValueError("Repeated or unordered input peaks")
    evaluation = slice(len(neighbors_left), len(neighbors_left) + len(target))
    lead = sosfiltfilt(butter(2, .5, fs=257, btype="highpass", output="sos"), source[order[1]])
    return lead, peaks, evaluation, labels


def boundaries(lead, peaks, selection, method, kwargs):
    _, marks = nk.ecg_delineate(lead, rpeaks=peaks, sampling_rate=257,
                               method=method, show=False, **kwargs)
    onset = np.asarray(marks["ECG_R_Onsets"], float)
    offset = np.asarray(marks["ECG_R_Offsets"], float)
    if len(onset) != len(peaks) or len(offset) != len(peaks):
        raise ValueError("Delineator does not return one result per input peak")
    onset, offset, target = onset[selection], offset[selection], peaks[selection]
    valid = np.isfinite(onset) & np.isfinite(offset) & (onset >= 0) & (offset < len(lead))
    valid &= (onset <= target) & (target <= offset) & (offset > onset)
    return np.where(valid, (offset - onset) * 1000 / 257, np.nan)


def summarize(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return {"eligible": len(values), "valid": len(finite),
            "p10_median_p90_ms": np.percentile(finite, [10, 50, 90]).tolist() if len(finite) else None,
            "over_180_ms": int(np.sum(finite > 180))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    windows = list(mixed_windows(args.previous, 24))
    comparisons = defaultdict(list)
    failures = defaultdict(int)
    for window_index, ((record, start), _) in enumerate(windows):
        wave, peaks, selection, labels = signal_for_window(args.raw, record, start)
        stratum = "repeat_first_12" if window_index < 12 else "additional_patients"
        for name, (method, kwargs) in METHODS.items():
            try:
                widths = boundaries(wave, peaks, selection, method, kwargs)
            except (ValueError, IndexError, TypeError, KeyError):
                failures[name] += 1
                widths = np.full(len(labels), np.nan)
            for label in ("N", "V"):
                comparisons[stratum, name, label].extend(widths[labels == label])
    result = {"patients": len(windows), "software": nk.__version__, "window_failures": failures,
              "coverage": {"/".join(key): summarize(values) for key, values in comparisons.items()},
              "manual_reference_used": False, "model_fits": 0}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
