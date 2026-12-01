#!/usr/bin/env python3
"""CPU feature extraction for the three-source development validation set.

Legacy feature code is imported only in child processes, which isolates its
environment-variable side effects from callers of this module.
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BASE = Path('<SERVER_DATA_ROOT>')
SCRATCH = BASE / '03_core_batches_scratch'
DATA = BASE / '01_core_datasets/data-science-three-source-20261106-v1'
ROOT = Path('<SERVER_CODE_ROOT>')
SPLITS = ROOT / 'execution/pvc-sourcewise-development-20261116-v1/splits'
FOLDS = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')
AX = SCRATCH / '20261125-riem-tta-3axis-4disease-6seed'
C = SCRATCH / '20261127-crossband-spd-and-geodesic-inflection-6seed'
J = SCRATCH / '20261127-subband25-pure-metric-and-learnable-w-6seed'
B = SCRATCH / '20261127-dual-engine-local-geo-arbitration-6seed'
_CTX = None

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def _init_worker():
    global _CTX
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(BASE / '04_code_results_logs/releases/stable-geometry-continuation-20261106-r1'),
                     str(BASE / '04_code_results_logs/src'), str(C), str(J), str(SCRATCH),
                     str(SCRATCH / '20261126-dual-engine-4disease-fusion-6seed-v2')]
    sys.path += [str(p) for p in sorted(SCRATCH.iterdir()) if p.is_dir()]
    axis = _load('axis_cpu_legacy', AX / 'riem_tta_3axis_4disease_6seed_20261125.py')
    c = _load('extract_features_batch_c', C / 'extract_features_batch_c.py')
    j = _load('batch_j_cpu_legacy', J / 'run_batch_j_part1.py')
    b = _load('batch_b_cpu_legacy', B / 'run_batch_b.py')
    from riem_component_shrinkage_6seed_20261123 import extract_shrinkage_cache
    from riem_morph_rhythm_coupled_6seed_20261123 import extract_morph_rhythm_cache
    _CTX = axis, c, j, b, extract_shrinkage_cache, extract_morph_rhythm_cache

def _one(task):
    row, wave, mask, source, w = task
    axis, c, j, b, shrink, rhythm = _CTX
    valid = int(np.sum(mask))
    m, e, quality, counts = axis.axis2(wave, valid)
    a = shrink(wave[None], mask[None])[0]
    rr = rhythm(wave[None], mask[None])[0]['rr_rhythm12_only'][0]
    ie, ir = axis.intrinsic(m[None], e[None])
    euc = np.r_[a['euc_full40_s20'][0], axis.offdiag(e).reshape(-1), ie[0], rr]
    riem = np.r_[a['riem_full40_s20'][0], axis.offdiag(axis.log_spd(m)).reshape(-1), ir[0], rr]
    _, cb, base, st, peaks = c.extract_record((row, wave, mask))
    intra, _ = c.cross_features(cb, st, w, 'intra')
    white, _ = c.cross_features(cb, st, w, 'white')
    _, jf = j.record_features((row, cb, base, st, peaks, [w]))
    _, events, _ = b.beat_features((row, wave, mask))
    return (riem, euc, intra, white, jf[0][0], jf[0][1], *events)

NAMES = ('axis3_riem', 'axis3_euc', 'crossband_intra_only',
         'crossband_euc_whitened', 'fixed_w_riem_ref', 'fixed_w_euc_exact',
         'e_riem', 'e_euc', 'e_shuf')

def extract_core_features_cpu(signals, valid_samples, row_indices, sources,
                              projection_W, projection_fold_names, n_workers=8):
    rows = np.asarray(row_indices, dtype=np.int64)
    src = np.asarray(sources).astype(str)
    folds = [str(x) for x in projection_fold_names]
    if len(rows) != len(set(rows.tolist())) or len(rows) != len(signals) or len(rows) != len(valid_samples) or len(rows) != len(src):
        raise ValueError('inconsistent or duplicate input rows')
    if set(folds) != set(FOLDS) or not set(src).issubset(FOLDS):
        raise ValueError('unexpected source or projection fold')
    W = np.asarray(projection_W)
    if W.shape != (3, 16, 8):
        raise ValueError('invalid projection shape')
    tasks = ((int(r), wave, mask, s, W[folds.index(s)]) for r, wave, mask, s in zip(rows, signals, valid_samples, src))
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        results = list(pool.map(_one, tasks, chunksize=8))
    features = {name: np.stack(values) for name, values in zip(NAMES, zip(*results))}
    for name, value in features.items():
        if not np.isfinite(value).all():
            raise ValueError('nonfinite feature: ' + name)
    return features

def _selection():
    with (DATA / 'records.csv').open(newline='') as f:
        records = list(csv.DictReader(f))
    rows, sources, all_e = [], [], set()
    for source in FOLDS:
        split = json.loads((SPLITS / (source + '.json')).read_text())['splits']
        all_e.update(split['E']['row_indices'])
        for row in split['V']['row_indices']:
            rec = records[row]
            if rec['source'] != source or int(rec['row_index']) != row or 'georgia' in str(rec).lower():
                raise ValueError('invalid record identity')
            rows.append(row); sources.append(source)
    if len(rows) != 1764 or len(set(rows)) != 1764 or set(rows) & all_e:
        raise ValueError('development selection is invalid')
    return np.array(rows), np.array(sources)

def _aligned(z, rows):
    lookup = {int(r): i for i, r in enumerate(z['rows'])}
    if len(lookup) != len(z['rows']):
        raise ValueError('duplicate cache row')
    return np.array([lookup[int(r)] for r in rows])

def self_test():
    import torch
    start = time.monotonic()
    rows, sources = _selection()
    params = torch.load(BASE / '06_locked_eval_e/prep/stage3_freeze/frozen_stage3_params.pt', map_location='cpu', weights_only=False)
    waves = np.load(DATA / 'signals.npy', mmap_mode='r', allow_pickle=False)[rows]
    masks = np.load(DATA / 'valid_samples.npy', mmap_mode='r', allow_pickle=False)[rows]
    result = extract_core_features_cpu(waves, masks, rows, sources, params['projection_W'], params['projection_fold_names'])
    errors = {}
    with np.load(AX / 'axis1_3_cache.npz') as a, np.load(AX / 'axis2_mats_cache.npz') as z:
        ix = _aligned(a, rows); iz = _aligned(z, rows)
        m, e = z['clean_manifold'][iz], z['clean_euclidean'][iz]
        # Axis geometry is evaluated independently in a CPU child, using the historical definitions.
        with ProcessPoolExecutor(max_workers=1, initializer=_init_worker) as pool:
            re, rr = pool.submit(_reference_axis, m, e, a['clean_euc40'][ix], a['clean_riem40'][ix], a['clean_rr12'][ix]).result()
        errors['axis3_euc'] = float(np.max(np.abs(result['axis3_euc']-re)))
        errors['axis3_riem'] = float(np.max(np.abs(result['axis3_riem']-rr)))
    with np.load(C / 'features_batch_c.npz') as z:
        ix = _aligned(z, rows)
        for name in ('crossband_intra_only','crossband_euc_whitened'):
            ref = np.stack([z[name+'__'+s][ix[k]] for k,s in enumerate(sources)])
            errors[name] = float(np.max(np.abs(result[name]-ref)))
    with np.load(J / 'features_part1.npz') as z:
        ix = _aligned(z, rows); folds = list(z['fold_names'].astype(str))
        for name in ('fixed_w_riem_ref','fixed_w_euc_exact'):
            ref = np.stack([z[name][folds.index(s), ix[k]] for k,s in enumerate(sources)])
            errors[name] = float(np.max(np.abs(result[name]-ref)))
    with np.load(B / 'local_events_cache.npz') as z:
        ix = _aligned(z, rows)
        for name in ('e_riem','e_euc','e_shuf'):
            errors[name] = float(np.max(np.abs(result[name]-z[name][ix])))
    if not all(np.isfinite(v) and v < 1e-6 for v in errors.values()):
        raise AssertionError(errors)
    receipt = {'status':'passed','records':len(rows),'max_absolute_errors':errors,'seconds':time.monotonic()-start,'shuffle_seed':'20261127 + row_index'}
    path = Path(__file__).with_name('features_core_cpu_selftest_receipt.json')
    path.write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    print(json.dumps(receipt), flush=True)

def _reference_axis(m, e, ae, ar, rr):
    axis = _CTX[0]
    ie, ir = axis.intrinsic(m, e)
    return (np.c_[ae, axis.offdiag(e).reshape(len(e),-1), ie, rr],
            np.c_[ar, axis.offdiag(axis.log_spd(m)).reshape(len(m),-1), ir, rr])

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test-dev', action='store_true', required=True)
    parser.parse_args()
    self_test()
