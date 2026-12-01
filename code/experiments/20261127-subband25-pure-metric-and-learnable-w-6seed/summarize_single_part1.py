#!/usr/bin/env python3
"""Patient-paired developmental single-model comparison for batch J."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path('<SERVER_CODE_ROOT>')
S = ROOT / '.scratch'
OUT = S / '20261127-subband25-pure-metric-and-learnable-w-6seed'
for p in sorted(S.glob('*')):
    if p.is_dir(): sys.path.append(str(p))
sys.path.extend((str(S), str(ROOT / 'releases/stable-geometry-continuation-20261106-r1')))
import mt4_stage2_riemann_concat_and_mlp_6seed_20261124 as stage
HELD = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')
SITES = ('ptb_xl', 'chapman_ningbo', 'cpsc_public')
ARMS = ('fixed_w_riem_ref', 'fixed_w_euc_exact')
SEEDS = range(101, 107)

def main():
    data = stage.mt4.load_tv_data_with_4tasks(ROOT)
    assert set(data['role']) <= {'T', 'V'}
    yparts, gparts = [], []
    predictions = {a: [] for a in ARMS}
    for held, site in zip(HELD, SITES):
        idx = np.flatnonzero((data['source'] == held) & (data['role'] == 'V'))
        mask = data['site'][idx] == site
        chosen = idx[mask]
        yparts.append(data['y'][chosen].astype(int))
        gparts.extend(site + '::' + str(g) for g in data['groups'][chosen])
        for arm in ARMS:
            p = []
            for seed in SEEDS:
                with np.load(OUT / 'training' / f'seed{seed}' / f'{held}__{arm}.npz', allow_pickle=False) as z:
                    assert np.array_equal(z['tgt_idx'], idx)
                    vi = z['val_idx']
                    assert np.all(data['source'][vi] != held) and np.all(data['role'][vi] == 'V')
                    p.append(z['tgt_probs_cal'][mask])
            predictions[arm].append(np.stack(p))
    y, groups = np.concatenate(yparts), np.asarray(gparts)
    assert len(y) == 1556 and len(np.unique(groups)) == 1484
    pred = {a: np.concatenate(predictions[a], axis=1) for a in ARMS}
    _, inv = np.unique(groups, return_inverse=True)
    ng = int(inv.max() + 1)
    draws = np.random.default_rng(20261127).multinomial(ng, np.full(ng, 1 / ng), size=10000)
    boot = {a: stage.vectorized_ap_bootstrap(y, pred[a].mean(axis=0), inv, draws) for a in ARMS}
    ap = {a: float(average_precision_score(y, pred[a].mean(axis=0))) for a in ARMS}
    assert abs(ap[ARMS[0]] - .8043) < 1e-4, ap
    seed_diff = [float(average_precision_score(y, x) - average_precision_score(y, z))
                 for x, z in zip(pred[ARMS[0]], pred[ARMS[1]])]
    diff = boot[ARMS[0]] - boot[ARMS[1]]
    diff = diff[np.isfinite(diff)]
    report = {'scope': 'pooled three main development validation cohorts; held source excluded',
              'records': len(y), 'patient_groups': ng, 'n_bootstrap': 10000,
              'single_model_ap': ap, 'delta': ap[ARMS[0]] - ap[ARMS[1]],
              'ci95': np.quantile(diff, [.025, .975]).tolist(),
              'p_two_sided': min(1., float(2 * min((np.sum(diff <= 0) + 1) / (len(diff) + 1),
                                                   (np.sum(diff >= 0) + 1) / (len(diff) + 1)))),
              'seed_deltas': seed_diff, 'positive_seeds': sum(x > 0 for x in seed_diff),
              'negative_seeds': sum(x < 0 for x in seed_diff),
              'dual_engine': 'not run', 'part2': 'not run'}
    (OUT / 'part1_single_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)

if __name__ == '__main__': main()
