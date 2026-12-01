#!/usr/bin/env python3
"""Batch J fixed-projection feature extraction; development T/V only."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = Path('<SERVER_CODE_ROOT>')
OUT = ROOT / '.scratch/20261127-subband25-pure-metric-and-learnable-w-6seed'
C = ROOT / '.scratch/20261127-crossband-spd-and-geodesic-inflection-6seed'
sys.path.insert(0, str(C))
import extract_features_batch_c as c

def record_features(item):
    i, covs, base, st, peaks, ws = item
    covs = covs.copy()
    covs[:, :8, 8:] = 0.
    covs[:, 8:, :8] = 0.
    out = []
    for w in ws:
        ref, _ = c.cross_features(covs, st, w, 'intra')
        if len(covs) < 2:
            eu = np.zeros(25)
        else:
            mats = np.array([c.sym(w.T @ x @ w) + c.EPS * np.eye(8) for x in covs])
            d, s = c.dists(mats, 'white')
            local, _ = c.dists(st, 'airm')
            eu = np.concatenate((d, s, c.summary(np.zeros(len(covs))), local,
                                 c.summary(np.linalg.cond(mats))))
        out.append((ref, eu))
    return i, out

def main():
    data = c.mt4.load_tv_data_with_4tasks(ROOT)
    assert len(data['rows']) == 7112 and set(data['role']) <= {'T', 'V'}
    assert set(data['source']) <= set(c.FOLDS)
    with np.load(C / 'features_batch_c.npz', allow_pickle=False) as z:
        assert np.array_equal(z['rows'], data['rows'])
        assert np.array_equal(z['role'], data['role'])
        assert np.array_equal(z['source'], data['source'])
        ws = z['projection_W'].copy()
        assert list(z['fold_names']) == list(c.FOLDS)
        reference = np.stack([z['crossband_intra_only__' + h] for h in c.FOLDS])
    orth = max(float(np.linalg.norm(w.T @ w - np.eye(8))) for w in ws)
    assert orth < 1e-5
    tasks = ((i, data['wave'][i], data['valid_mask'][i]) for i in range(len(data['rows'])))
    print('extracting development matrices', flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(c.extract_record, tasks, chunksize=12))
    work = [(i, cb, base, st, peaks, ws) for i, cb, base, st, peaks in records]
    with ProcessPoolExecutor(max_workers=12) as pool:
        result = list(pool.map(record_features, work, chunksize=8))
    ref = np.stack([np.stack([r[1][f][0] for r in result]) for f in range(3)])
    euc = np.stack([np.stack([r[1][f][1] for r in result]) for f in range(3)])
    error = float(np.max(np.abs(ref - reference)))
    assert error < 1e-6 and np.isfinite(ref).all() and np.isfinite(euc).all(), error
    replay = [record_features(work[i]) for i in range(20)]
    replay_error = max(float(np.max(np.abs(replay[i][1][f][j] - result[i][1][f][j])))
                       for i in range(20) for f in range(3) for j in range(2))
    assert replay_error == 0.
    lengths = np.array([len(r[1]) for r in records], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    cov = np.concatenate([r[1] for r in records], axis=0)
    st = np.concatenate([r[3] for r in records], axis=0)
    cov[:, :8, 8:] = 0.
    cov[:, 8:, :8] = 0.
    assert np.isfinite(cov).all() and np.isfinite(st).all()
    eigmin = min(float(np.linalg.eigvalsh(cov).min()), float(np.linalg.eigvalsh(st).min()))
    assert eigmin > 0
    np.savez_compressed(OUT / 'features_part1.npz', rows=data['rows'], source=data['source'],
                        role=data['role'], projection_W=ws, fold_names=np.array(c.FOLDS),
                        fixed_w_riem_ref=ref, fixed_w_euc_exact=euc)
    np.savez_compressed(OUT / 'development_beat_matrices.npz', offsets=offsets, cov=cov, st=st)
    receipt = {'feature_reference_max_abs_error': error, 'orthogonality_max_fro': orth,
               'feature_replay_20_max_abs_error': replay_error, 'min_input_eigenvalue': eigmin,
               'records': len(data['rows']), 'scope': 'development T/V only',
               'training_replay': 'not run', 'status': 'feature checks passed; training pending'}
    (OUT / 'feature_smoke.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)

if __name__ == '__main__':
    main()
