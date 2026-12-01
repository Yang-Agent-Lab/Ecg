"""Fixed-window geometric and traditional morphology feature extraction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
from pathlib import Path
import numpy as np
import neurokit2 as nk
import config as C
import riemann as R
from features import detect_r, highpass
from marker_protocol import load_data, load_fold, SOURCES, TARGETS


def covariance(x):
    s = np.cov(x, bias=False)
    c = .95 * s + .05 * np.trace(s) / 8 * np.eye(8)
    if not np.isfinite(c).all() or np.linalg.eigvalsh(c).min() <= 0:
        raise ValueError('non-positive fixed-shrinkage covariance')
    return c


def features_one(x):
    x = highpass(x, 1000)[C.INDEP_IDX]
    peaks = detect_r(x, 1000)
    peaks = peaks[(peaks >= 10) & (peaks + 15 <= 1000)]
    if len(peaks) < 3: raise ValueError('fewer than three beats')
    beats = np.stack([x[:, p-10:p+15] for p in peaks])
    samples = np.concatenate(list(beats), axis=1)
    corr = np.corrcoef(samples)
    pearson = np.arctanh(np.clip(corr[np.triu_indices(8, 1)], -1 + 1e-7, 1 - 1e-7))
    cov = covariance(samples)
    d = np.sqrt(np.diag(cov)); shrunk_corr = cov / np.outer(d, d)
    beat_cov = np.stack([covariance(b) for b in beats])
    center = R.mean_riemann(beat_cov)
    dispersion = np.mean(R.distance_riemann(center, beat_cov)**2)
    morphology = []
    try:
        _, waves = nk.ecg_delineate(x[1], rpeaks=peaks, sampling_rate=100, method='dwt', show=False)
        on, off = np.asarray(waves['ECG_R_Onsets'], float), np.asarray(waves['ECG_R_Offsets'], float)
        width = (off - on) * 10
        width = width[np.isfinite(width) & (width > 0)]
        morphology.append(float(np.median(width)) if len(width) else np.nan)
    except (ValueError, IndexError, KeyError, TypeError):
        morphology.append(np.nan)
    for lead in range(8):
        b = beats[:, lead, :]
        amp = np.ptp(b, axis=1); area = np.sum(np.abs(b), axis=1) / 100
        pos, neg = np.max(b, axis=1), -np.min(b, axis=1)
        ratio = np.divide(pos, neg, out=np.full_like(pos, np.nan), where=neg > 0)
        morphology.extend([np.median(amp), np.median(area), np.nanmedian(ratio) if np.isfinite(ratio).any() else np.nan])
    return pearson, dispersion, cov, shrunk_corr, morphology


_worker_signals = None


def _init_worker(root):
    global _worker_signals
    _worker_signals = load_data(root)['signals']


def _extract_index(i):
    return features_one(_worker_signals[i])


def verify_parallel(root, workers, rows):
    data = load_data(root)
    indices = np.linspace(0, len(data['records']) - 1, min(rows, len(data['records'])), dtype=int).tolist()
    if not indices:
        raise ValueError('no rows to verify')
    serial = [features_one(data['signals'][i]) for i in indices]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(root,)) as pool:
        parallel = list(pool.map(_extract_index, indices, chunksize=1))
    for row, (a, b) in enumerate(zip(serial, parallel)):
        for j, (x, y) in enumerate(zip(a, b)):
            if not np.allclose(x, y, rtol=1e-12, atol=1e-12, equal_nan=True):
                raise AssertionError(f'serial/parallel mismatch at row {row}, feature {j}')
    print(json.dumps({'verification': 'serial_parallel_match', 'rows': len(indices), 'workers': workers, 'rtol': 1e-12, 'atol': 1e-12}), flush=True)


def extract(root, workers=1, progress_every=100):
    start = time.perf_counter(); data = load_data(root); n = len(data['records']); output = Path(root)
    if workers < 1 or progress_every < 1: raise ValueError('invalid workers or progress interval')
    names = ('raw_pearson', 'dispersion', 'raw_cov', 'raw_corr', 'morphology')
    if any((output / (name + '.npy')).exists() for name in names):
        raise FileExistsError('feature output already exists')
    pearson = np.empty((n, 28)); dispersion = np.empty(n); cov = np.empty((n,8,8)); corr = np.empty_like(cov); morph = np.empty((n,25))
    def collect(results):
        for i, result in enumerate(results):
            pearson[i], dispersion[i], cov[i], corr[i], morph[i] = result
            if (i + 1) % progress_every == 0 or i + 1 == n:
                print(json.dumps({'processed': i + 1, 'total': n, 'seconds': time.perf_counter()-start}), flush=True)
    if workers == 1:
        collect(features_one(data['signals'][i]) for i in range(n))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(root),)) as pool:
            collect(pool.map(_extract_index, range(n), chunksize=1))
    for name, value in [('raw_pearson', pearson), ('dispersion', dispersion), ('raw_cov', cov), ('raw_corr', corr), ('morphology', morph)]:
        np.save(output / (name + '.npy'), value)
    print(json.dumps({'n': n, 'seconds': time.perf_counter()-start, 'qrs_observed': int(np.isfinite(morph[:,0]).sum())}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--workers', type=int, default=1); p.add_argument('--progress-every', type=int, default=100); p.add_argument('--verify-parallel', type=int, metavar='ROWS'); a = p.parse_args()
    if a.verify_parallel is not None: verify_parallel(a.data, a.workers, a.verify_parallel)
    else: extract(a.data, a.workers, a.progress_every)
