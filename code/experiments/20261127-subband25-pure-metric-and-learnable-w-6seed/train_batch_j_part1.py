#!/usr/bin/env python3
"""Train the two fixed-projection Batch J single-model arms on physical GPU 1."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score

ROOT = Path('<SERVER_CODE_ROOT>')
SCRATCH = ROOT / '.scratch'
OUT = SCRATCH / '20261127-subband25-pure-metric-and-learnable-w-6seed'
for path in sorted(SCRATCH.glob('*')):
    if path.is_dir(): sys.path.append(str(path))
sys.path.extend([str(SCRATCH), str(ROOT / 'releases/stable-geometry-continuation-20261106-r1')])
import mt4_stage2_riemann_concat_and_mlp_6seed_20261124 as stage

HELD = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')
ARMS = ('fixed_w_riem_ref', 'fixed_w_euc_exact')
SEEDS = tuple(range(101, 107))

def fit(data, features, held, seed, arm):
    device = torch.device('cuda:0')
    train = np.flatnonzero((data['source'] != held) & (data['role'] == 'T'))
    val = np.flatnonzero((data['source'] != held) & (data['role'] == 'V'))
    tgt = np.flatnonzero((data['source'] == held) & (data['role'] == 'V'))
    with np.load(SCRATCH / '20261124-multitask-confounder-highpass-stage1-6seed/frozen_bigru' /
                 f'hp_aug_mt4_s1__seed{seed}__{held}.npz', allow_pickle=False) as z:
        logits = z['z_all'][:, 0].astype(np.float32)
        hidden = z['h_all'].astype(np.float32)
    g = features[arm][HELD.index(held)].astype(np.float32)
    mean, std = g[train].mean(axis=0), np.maximum(g[train].std(axis=0), 1e-6)
    x = torch.as_tensor(np.concatenate((hidden, (g - mean) / std), axis=1).astype(np.float32), device=device)
    lt = torch.as_tensor(logits, device=device)
    yt = torch.as_tensor(data['y'].astype(np.float32), device=device)
    yv, vs = data['y'][val], data['source'][val]
    vsrc = np.unique(vs)
    best = stage.macro_val_ap(yv, vs, vsrc, logits[val])
    r = stage.fit_single_concat(lt, x, yt, train, val, tgt, yv, vs, vsrc, best, seed, device, smoke=False)
    return val, tgt, r

def main():
    assert json.loads((OUT / 'feature_smoke.json').read_text())['feature_reference_max_abs_error'] < 1e-6
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.use_deterministic_algorithms(True)
    data = stage.mt4.load_tv_data_with_4tasks(ROOT)
    assert set(data['role']) <= {'T', 'V'} and len(data['rows']) == 7112
    with np.load(OUT / 'features_part1.npz', allow_pickle=False) as z:
        assert np.array_equal(z['rows'], data['rows'])
        features = {a: z[a].copy() for a in ARMS}
    _, _, a = fit(data, features, HELD[0], 101, ARMS[0])
    _, _, b = fit(data, features, HELD[0], 101, ARMS[0])
    replay = max(float(np.max(np.abs(a[k] - b[k]))) for k in ('val_probs_cal', 'tgt_probs_cal'))
    assert replay == 0. and a['best_ep'] == b['best_ep']
    (OUT / 'training_smoke.json').write_text(json.dumps({'replay_max_abs_error': replay,
        'seed': 101, 'fold': HELD[0], 'physical_gpu': 1, 'passed': True}, indent=2) + '\n')
    for seed in SEEDS:
        for held in HELD:
            for arm in ARMS:
                dest = OUT / 'training' / f'seed{seed}' / f'{held}__{arm}.npz'
                if dest.exists():
                    raise RuntimeError('refusing to overwrite ' + str(dest))
                val, tgt, result = fit(data, features, held, seed, arm)
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest, val_idx=val, tgt_idx=tgt, **result)
                print(f'TRAIN_DONE {seed} {held} {arm}', flush=True)
    print('SINGLE_MODEL_TRAINING_COMPLETE; summary and dual-engine pending', flush=True)

if __name__ == '__main__': main()
