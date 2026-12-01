#!/usr/bin/env python3
"""Batch H gate applied to fixed-W Batch J predictions, development only."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import sys
import json
import importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import logit
from sklearn.metrics import average_precision_score

ROOT = Path('<SERVER_CODE_ROOT>')
OUT = ROOT / '.scratch/20261127-subband25-pure-metric-and-learnable-w-6seed'
H = ROOT / '.scratch/20261127-dual-engine-unified-081-074-6seed'
spec = importlib.util.spec_from_file_location('batch_h_j', H / 'run_batch_h.py')
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
ARMS = ('riem_base_riem_local', 'euc_base_riem_local', 'euc_base_euc_local', 'riem_base_euc_local')
CTX = None

def job(task):
    seed, held = task
    data, feat = CTX
    _, val, tgt = h.inputs.fold(data, held)
    with np.load(h.OLD / f'formal_{seed}_{held}.npz', allow_pickle=False) as z:
        h.inputs.identity(z['val_rows'], data['rows'][val], 'historical val')
        h.inputs.identity(z['target_rows'], data['rows'][tgt], 'historical target')
        fm = [z[f'fm_ft_mt4_only__{i}'].copy() for i in (0, 1)]
        original = [z[f'bigru_mt4_3axis_riem_raw__{i}'].copy() for i in (0, 1)]
    base = {}
    for arm in ('fixed_w_riem_ref', 'fixed_w_euc_exact'):
        pair = [v.copy() for v in original]
        with np.load(OUT / 'training' / f'seed{seed}' / f'{held}__{arm}.npz', allow_pickle=False) as z:
            h.inputs.identity(z['val_idx'], val, 'batch J validation')
            h.inputs.identity(z['tgt_idx'], tgt, 'batch J target')
            pair[0][:, 0] = z['val_probs_cal']
            pair[1][:, 0] = z['tgt_probs_cal']
        base[arm] = pair
    lg = lambda x: logit(np.clip(x, 1e-12, 1-1e-12))
    X = {a: [np.stack((lg(fm[k]), lg(pair[k])), axis=-1) for k in (0, 1)]
         for a, pair in base.items()}
    group = np.char.add(np.char.add(data['source'][val], '::'), data['groups'][val])
    y = data['y4'][val].astype(int)
    out = {arm: np.empty((len(tgt), 4)) for arm in ARMS}
    diagnostics = []
    configs = ((ARMS[0], 'fixed_w_riem_ref', 'e_riem'),
               (ARMS[1], 'fixed_w_euc_exact', 'e_riem'),
               (ARMS[2], 'fixed_w_euc_exact', 'e_euc'),
               (ARMS[3], 'fixed_w_riem_ref', 'e_euc'))
    for j in range(4):
        for arm, base_name, local in configs:
            _, p, info = h.b.nested_predict(X[base_name][0][:, j], feat[local][val], y[:, j], group,
                                             X[base_name][1][:, j], feat[local][tgt], seed*100+j*10)
            out[arm][:, j] = p
            diagnostics.append(info)
    return seed, held, tgt, out, diagnostics

def main():
    global CTX
    assert json.loads((OUT / 'training_smoke.json').read_text())['passed']
    CTX = h.setup()
    data, _ = CTX
    with ProcessPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(job, [(s, fold) for fold in h.inputs.HELD for s in h.inputs.SEEDS]))
    rows = np.flatnonzero(data['role'] == 'V')
    pos = {int(r): i for i, r in enumerate(rows)}
    scores = {a: np.full((6, len(rows), 4), np.nan) for a in ARMS}
    for seed, held, tgt, result, diagnostics in results:
        assert all(d['zero_beta_max_error'] == 0 and d['optimizer_nonconvergence'] == 0 for d in diagnostics)
        ix = np.array([pos[int(r)] for r in tgt])
        for a in ARMS: scores[a][seed-101, ix] = result[a]
    assert all(np.isfinite(p).all() for p in scores.values())
    mask = data['site'][rows] != 'cpsc_supplemental'
    selected = rows[mask]
    y = data['y4'][selected].astype(int)
    groups = np.char.add(np.char.add(data['source'][selected], '::'), data['groups'][selected])
    _, inv = np.unique(groups, return_inverse=True)
    ng = int(inv.max()+1)
    assert len(y) == 1556 and ng == 1484
    draws = np.random.default_rng(488001).multinomial(ng, np.full(ng, 1/ng), size=10000).astype(np.int16)
    metrics, boots = {}, {}
    for a in ARMS:
        p = scores[a][:, mask]
        metrics[a] = {'by_seed': [[float(average_precision_score(y[:, j], x[:, j])) for j in range(4)] for x in p],
                      'ensemble': [float(average_precision_score(y[:, j], p.mean(0)[:, j])) for j in range(4)]}
        boots[a] = [h.evaluate.vectorized_ap_bootstrap(y[:, j], p.mean(0)[:, j], inv, draws) for j in range(4)]
    contrasts = {}
    for a, b in ((ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), (ARMS[0], ARMS[3]),
                 (ARMS[3], ARMS[2]), (ARMS[1], ARMS[2])):
        for j, name in ((0, 'PVC'), (4, 'macro_AP')):
            get = lambda values: float(np.mean(values)) if j == 4 else values[j]
            ba = np.mean(boots[a], axis=0) if j == 4 else boots[a][j]
            bb = np.mean(boots[b], axis=0) if j == 4 else boots[b][j]
            contrasts[a + '_minus_' + b + ':' + name] = h.evaluate.contrast(
                get(metrics[a]['ensemble']), get(metrics[b]['ensemble']), ba, bb,
                [get(x) for x in metrics[a]['by_seed']], [get(x) for x in metrics[b]['by_seed']], False)
    report = {'scope': 'held source excluded; existing non-target checkpoints and calibration reused; not full-pipeline patient OOF',
              'records': len(y), 'patient_groups': ng, 'bootstrap_draws': 10000,
              'task_order': list(h.inputs.TASKS), 'arms': metrics, 'contrasts': contrasts}
    (OUT / 'part1_dual_2x2_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(OUT / 'part1_dual_2x2_predictions.npz', rows=data['rows'][rows], **scores)
    print('DUAL_COMPLETE', flush=True)

if __name__ == '__main__': main()
