import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

BASE = Path('<SERVER_DATA_ROOT>')
OUT = BASE / '07_paper_supplements_dev/part_b_af_pac_radius_cases'
spec = importlib.util.spec_from_file_location('original', BASE / '05_wuke_step1_cpu_check/partial_commutator_check.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

def calculate(row):
    valid = min(int(np.sum(original.V[row])), 1000)
    if valid < 80:
        return (float('nan'), float('nan'))
    raw = np.asarray(original.W[row, [0, 1, 6, 7, 8, 9, 10, 11], :valid], dtype=np.float64)
    peaks = np.asarray(original.detect_r(original.highpass(raw, valid), valid), dtype=int)
    peaks = peaks[(peaks >= 10) & (peaks + 38 <= valid)]
    filt = original.sosfiltfilt(original.S, raw, axis=-1)
    mats = []
    for t in peaks:
        c, _ = original.ledoit_wolf(filt[:, t-10:t+15].T, assume_centered=False)
        c = (c+c.T)*.5+1e-6*np.eye(8)
        s = np.sqrt(np.diag(c)); c = c/s[:, None]/s[None, :]
        mats.append((c+c.T)*.5+1e-6*np.eye(8))
    if len(mats) < 2:
        return (float('nan'), float('nan'))
    mats = np.asarray(mats); avg = mats.mean(axis=0)
    ev, u = np.linalg.eigh((avg+avg.T)*.5)
    assert ev.min() > 0
    ir = (u*(ev**-.5))@u.T
    white = np.array([(ir@x@ir+(ir@x@ir).T)*.5 for x in mats])
    rad = np.linalg.norm(white-np.eye(8), axis=(1,2))
    return float(np.median(rad)), float(np.quantile(rad, .9))

def main():
    z = np.load(BASE / '05_wuke_step1_cpu_check/dev7112_commutator_cache.npz')
    rows, role = z['rows'], z['role']
    assert len(rows) == 7112 and len(set(rows)) == 7112 and set(role) <= {'T','V'}
    with ProcessPoolExecutor(max_workers=8) as pool:
        result = np.array(list(pool.map(calculate, rows, chunksize=12)))
    cached = z['radius_p50']; finite = np.isfinite(cached)
    assert np.array_equal(finite, np.isfinite(result[:,0]))
    error = float(np.max(np.abs(result[finite,0]-cached[finite])))
    assert error < 1e-10, error
    np.savez_compressed(OUT/'radius_dev7112.npz', rows=rows, radius_p50=result[:,0], radius_p90=result[:,1])
    (OUT/'radius_extract_receipt.json').write_text(json.dumps({'status':'completed','records':len(rows),'valid':int(finite.sum()),'p50_max_absolute_error':error}, indent=2))
    print('RADIUS_COMPLETE', error, flush=True)

if __name__ == '__main__':
    main()
