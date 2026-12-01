"""CPU-only replay of the frozen INCART/NSTDB evaluation grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt
import wfdb
from wfdb.processing import XQRS

from stream import FS, WINDOW, collect_windows, streaming

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent.parent
INCART = ROOT / "execution/d-mechanism-20261106-v1/incart-raw-20261106-v1"
NOISE = Path("<SERVER_HOME>/Ecg/sea-clutter-ecg-confirm-20261123/data/nstdb/1.0.0")
HIST = DIR.parent / "20261123-incart-within-window-riemann/results"
LEADS = (("II", "V1", "V5"), ("I", "II", "V2", "V5"))
SCENARIOS = ("clean", "nstdb_12db", "nstdb_6db", "nstdb_0db", "gain_drift", "posture_mix", "outdoor_harsh")
ARMS = (
    "stream_spd_airm_sqi", "stream_spd_corr_sqi", "stream_spd_airm_nosqi",
    "stream_euc_cov_raw_sqi", "stream_euc_cov_trnorm_sqi", "stream_euc_corr_sqi",
    "stream_euc_wave_sqi", "rpeak_baseline",
)
RECORD_SECONDS = 1800
STOP = np.rint(np.arange(3, 10 * RECORD_SECONDS + 1) * FS / 10).astype(np.int64)
SECOND = (STOP-1) // FS
SEED = 20261126
CONFIRMED_SHA = "e76fe99b1575b766288c6bd1f30489281871ea49981f629499ca50fb766640da"
BEAT_TYPES = frozenset("NLRBAaJSVrFejnE/fQ?")
HP = butter(2, .5, fs=FS, btype="highpass", output="sos")
HF = butter(2, 40, fs=FS, btype="highpass", output="sos")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inputs():
    raw = INCART / "raw"
    manifest = INCART / "files.jsonl"
    precedent = json.loads((HIST / "summary.json").read_text())
    legacy_path = INCART.parent / "mechanism-lj-r6/incart/summary.json"
    legacy = json.loads(legacy_path.read_text())
    assert sha(manifest) == legacy["source_manifest_sha256"], "INCART source manifest differs"
    previous_code = HIST.parent / "incart_within_window_riemann_20261123.py"
    assert sha(previous_code) == precedent["source_sha256"], "Patient fold exporter identity differs"
    identities = {row["name"]: row["sha256"] for row in map(json.loads, manifest.read_text().splitlines())
                  if row["status"] == "ok"}
    mapping_file = raw / "files-patients-diagnoses.txt"
    assert sha(mapping_file) == identities[mapping_file.name]
    mapping = {}
    for line in mapping_file.read_text().splitlines():
        match = re.fullmatch(r"\s*patient\s+(\d+)\s*", line, re.I)
        if match:
            patient = int(match[1])
        for record in re.findall(r"\bI\d{2}\b", line):
            assert record not in mapping
            mapping[record] = patient
    patient_ids = sorted(set(mapping.values()))
    assert len(mapping) == 75 and len(patient_ids) == 32
    with np.load(HIST / "predictions.npz", allow_pickle=False) as hist:
        group, fold = hist["groups"], hist["folds"]
    # The earlier script saved np.unique(raw_patient_ids, return_inverse=True).
    assert np.array_equal(np.unique(group), np.arange(len(patient_ids)))
    folds = {}
    for idx, patient in enumerate(patient_ids):
        [fold_id] = np.unique(fold[group == idx])
        folds[patient] = int(fold_id)
    assert [list(folds.values()).count(i) for i in range(5)] == [6, 5, 6, 7, 8]
    return sorted(mapping.items()), folds, identities


def load_noise():
    noise = []
    for name in ("em", "ma", "bw"):
        data = wfdb.rdrecord(str(NOISE / name), physical=False)
        assert data.fs == 360 and data.n_sig == 2 and data.d_signal.shape == (650000, 2)
        values = resample_poly(data.d_signal.astype(np.float64), FS, 360, axis=0)
        values -= np.mean(values, axis=0)
        values /= np.sqrt(np.mean(values ** 2, axis=0))
        noise.append(values)
    return np.stack(noise)


def standardized_noise(noise, record, length, lead_indexes):
    combined = np.zeros((length, len(lead_indexes)))
    for j in range(len(noise)):
        for column, lead in enumerate(lead_indexes):
            rng = np.random.default_rng([SEED, record, j, lead, 11])
            first = int(rng.integers(noise.shape[1] - length + 1))
            channel = rng.integers(2)
            combined[:, column] += noise[j, first:first + length, channel] * rng.choice((-1, 1))
    return combined


def at_snr(signal, noise, db):
    amplitude = np.sqrt(np.mean((signal - signal.mean(axis=0)) ** 2, axis=0))
    noise = noise - noise.mean(axis=0)
    noise /= np.sqrt(np.mean(noise ** 2, axis=0))
    return signal + noise * amplitude * 10 ** (-db / 20)


def gain(signal, record, lead_indexes):
    length = len(signal)
    anchors = np.arange(0, length + 30 * FS, 30 * FS)
    samples = np.arange(length)
    result = signal.copy()
    for column, lead in enumerate(lead_indexes):
        rng = np.random.default_rng([SEED, record, lead, 12])
        level = np.zeros(len(anchors))
        for i in range(1, len(level)):
            level[i] = np.clip(.55 * level[i-1] + rng.normal(0., .55), np.log(.3), np.log(3.))
        result[:, column] *= np.exp(np.interp(samples, anchors, level))
    return result


def posture(signal, record):
    result = signal.copy()
    d = result.shape[1]
    rng = np.random.default_rng([SEED, record, d, 13])
    for start in range(0, len(result), 180 * FS):
        section = result[start:start+180*FS]
        initial = rng.uniform(-.65, .65, d-1)
        final = initial + rng.uniform(-.30, .30, d-1)
        for left in range(d-1):
            angle = np.linspace(initial[left], final[left], len(section))
            c = np.cos(angle)
            s = np.sin(angle)
            a, b = section[:, left].copy(), section[:, left+1].copy()
            section[:, left] = a * c - b * s
            section[:, left+1] = a * s + b * c
    return result


def dropout(signal, record):
    rng = np.random.default_rng([SEED, record, signal.shape[1], 14])
    damaged = signal.copy()
    mask = np.zeros(len(signal), dtype=bool)
    remaining = round(.05 * len(signal))
    limit = np.quantile(np.abs(signal), .995, axis=0)
    while remaining >= 2 * FS:
        length = int(rng.integers(2 * FS, min(5 * FS, remaining) + 1))
        start = int(rng.integers(FS, len(signal) - length + 1))
        selection = slice(start, start+length)
        if np.any(mask[max(0, start-FS):start+length+FS]):
            continue
        lead = int(rng.integers(signal.shape[1]))
        damaged[selection, lead] = rng.choice((0., -limit[lead], limit[lead]))
        mask[selection] = True
        remaining -= length
    return damaged, mask.reshape(RECORD_SECONDS, FS).any(axis=1)


def perturb(signal, noise, record, lead_indexes, scenario):
    if scenario == "clean":
        return signal, None
    if scenario.startswith("nstdb_"):
        db = int(scenario.rsplit("_", 1)[1][:-2])
        return at_snr(signal, noise, db), None
    if scenario == "gain_drift":
        return gain(signal, record, lead_indexes), None
    if scenario == "posture_mix":
        return posture(signal, record), None
    if scenario == "outdoor_harsh":
        drift = posture(gain(signal, record, lead_indexes), record)
        return dropout(at_snr(drift, noise, 6), record)
    raise ValueError(scenario)


def peak_matching(reference, found):
    i = j = hits = 0
    limit = round(.15 * FS)
    while i < len(reference) and j < len(found):
        offset = int(reference[i]) - int(found[j])
        if offset < -limit:
            i += 1
        elif offset > limit:
            j += 1
        else:
            i += 1
            j += 1
            hits += 1
    return hits, len(reference) - hits, len(found) - hits


def rpeak_baseline(signal, reference):
    detector = XQRS(sig=signal, fs=FS)
    detector.detect(learn=True, verbose=False)
    found = detector.qrs_inds.astype(np.int64)
    scores = np.zeros(RECORD_SECONDS)
    history = []
    amplitudes = []
    last = None
    for beat in found:
        segment = signal[max(0, beat-round(.06*FS)):beat+round(.08*FS)+1]
        amplitude = np.ptp(segment)
        if last is not None:
            interval = (beat-last)/FS
            if history and amplitudes:
                rr_med = np.median(history[-8:])
                amp_med = np.median(amplitudes[-8:])
                prematurity = max(0., np.log(max(rr_med, 1e-15) / interval))
                magnitude = abs(np.log(max(amplitude, 1e-15) / max(amp_med, 1e-15)))
                second = min(RECORD_SECONDS-1, (beat + round(.08*FS))//FS)
                scores[second] = max(scores[second], prematurity + magnitude)
            history.append(interval)
        amplitudes.append(amplitude)
        last = beat
    return scores, peak_matching(reference, found)


def characterize(signal, ref_beats, lead_names, delta_stop, seconds):
    filtered = np.ascontiguousarray(sosfilt(HP, signal, axis=0))
    high = np.ascontiguousarray(sosfilt(HF, filtered, axis=0))
    t0 = time.process_time()
    cov, wave, high_ratio = collect_windows(filtered, high, delta_stop)
    scores, quality, first = streaming(cov, wave, high_ratio)
    process_seconds = time.process_time() - t0
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite streaming scores")
    per_second = np.zeros((RECORD_SECONDS, len(ARMS)), dtype=np.float64)
    np.maximum.at(per_second[:, :7], seconds, scores)
    available = delta_stop[-1]
    per_second[:, 7], detections = rpeak_baseline(
        signal[:available, lead_names.index("II")].copy(), ref_beats[ref_beats < available]
    )
    return per_second, np.count_nonzero(~quality), first, np.array(detections), process_seconds


def replay_task(record, patient, folds, identities, path, smoke=False):
    t0 = time.monotonic()
    raw = INCART / "raw"
    for ext in ("hea", "dat", "atr"):
        name = f"{record}.{ext}"
        assert sha(raw / name) == identities[name], f"Frozen INCART file changed: {name}"
    sig = wfdb.rdrecord(str(raw / record))
    ann = wfdb.rdann(str(raw / record), "atr")
    symbols = np.asarray(ann.symbol)
    assert sig.fs == FS and sig.p_signal.shape == (FS * RECORD_SECONDS, 12)
    assert all(unit.lower() == "mv" for unit in sig.units)
    assert len(ann.sample) == len(symbols) and np.max(ann.sample) < len(sig.p_signal)
    y = np.zeros(RECORD_SECONDS, dtype=bool)
    y[ann.sample[symbols == "V"] // FS] = True
    ref_beats = ann.sample[np.isin(symbols, list(BEAT_TYPES))]
    all_scores = np.empty((2, 7, RECORD_SECONDS, len(ARMS)), dtype=np.float64)
    all_drop = np.zeros((2, 7, RECORD_SECONDS), dtype=bool)
    diagnostics = []
    record_number = int(record[1:])
    noise = load_noise()
    for k, leads in enumerate(LEADS):
        lead_indexes = [sig.sig_name.index(lead) for lead in leads]
        clean = np.ascontiguousarray(sig.p_signal[:, lead_indexes])
        drawn = standardized_noise(noise, record_number, len(clean), lead_indexes)
        for j, scenario in enumerate(SCENARIOS):
            perturbed, mask = perturb(clean, drawn, record_number, lead_indexes, scenario)
            if mask is not None:
                all_drop[k, j] = mask
            stop = STOP[:700] if smoke else STOP
            if smoke:
                print(f"smoke {len(leads)} leads {scenario}", flush=True)
            result, failed_quality, first, peaks, timing = characterize(
                perturbed, ref_beats, leads, stop, SECOND[:len(stop)]
            )
            if smoke:
                repeat = characterize(perturbed, ref_beats, leads, stop, SECOND[:len(stop)])
                assert np.array_equal(result, repeat[0]) and np.array_equal(peaks, repeat[3])
            all_scores[k, j] = result
            diagnostics.append([k, j, failed_quality, first, *peaks, timing])
    temp = path.with_suffix(".tmp")
    with temp.open("xb") as handle:
        np.savez_compressed(handle, scores=all_scores, drop=all_drop, y=y, patient=patient,
                            fold=folds[patient], diagnostics=diagnostics)
    temp.replace(path)
    return record, int(y.sum()), time.monotonic() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    preflight = json.loads((DIR / "preflight_v2.json").read_text())
    assert preflight["registration_sha256"] == sha(DIR / "registration.md") == CONFIRMED_SHA
    assert preflight["pass"] and preflight["synthetic_replay_max_error"] == 0
    assert preflight["same_transform_max_error"] < 1e-10
    records, folds, identities = inputs()
    results = DIR / ("smoke_recovery" if args.smoke else "records")
    results.mkdir(exist_ok=args.smoke or args.resume)
    if args.smoke:
        record, patient = records[0]
        item = replay_task(record, patient, folds, identities, results / "one_record.npz", smoke=True)
        print({"smoke": item, "paired_replay_max_error": 0.0})
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(replay_task, rec, patient, folds, identities, results / f"{rec}.npz"): rec
            for rec, patient in records
            if not (args.resume and (results / f"{rec}.npz").is_file())
        }
        failures = {}
        for idx, future in enumerate(as_completed(futures), start=1):
            try:
                record, positives, elapsed = future.result()
            except Exception as error:
                failures[futures[future]] = repr(error)
                print(json.dumps({"failure": futures[future], "error": repr(error)}), flush=True)
                continue
            print(json.dumps({"completed_pending": idx-len(failures), "pending_at_launch": len(futures),
                              "record": record, "positive_seconds": positives,
                              "elapsed_s": round(elapsed, 2)}), flush=True)
        if failures:
            raise RuntimeError(f"Failed records: {failures}")


if __name__ == "__main__":
    main()
