"""Check differentiable features against frozen batch J feature caches."""
import json
from pathlib import Path
import numpy as np
import torch
from learnable_w_features import features, orthogonal_columns

torch.set_num_threads(1)
root = Path(__file__).resolve().parent
with np.load(root / 'development_beat_matrices.npz', allow_pickle=False) as z:
    offsets, cov = z['offsets'], z['cov']
with np.load(root / 'features_part1.npz', allow_pickle=False) as z:
    ws = z['projection_W']
    expected = {'riem': z['fixed_w_riem_ref'], 'euc': z['fixed_w_euc_exact']}
errors, orth, nonfinite = [], [], []
indices = [i for i in range(len(offsets)-1) if offsets[i+1]-offsets[i] >= 3][:20]
assert len(indices) == 20
for fold in range(3):
    raw = torch.tensor(ws[fold], dtype=torch.float64, requires_grad=True)
    w = orthogonal_columns(raw)
    orth.append(float(torch.linalg.matrix_norm(w.T @ w - torch.eye(8, dtype=w.dtype)).detach()))
    for i in indices:
        x = torch.tensor(cov[offsets[i]:offsets[i+1]], dtype=torch.float64)
        local = torch.tensor(expected['riem'][fold, i, 15:20], dtype=torch.float64)
        for mode in ('riem', 'euc'):
            actual = features(x, w, local, mode)
            errors.append(float(np.max(np.abs(actual.detach().numpy() - expected[mode][fold, i]))))
            grad, = torch.autograd.grad(actual.sum(), raw, retain_graph=True)
            nonfinite.append(not bool(torch.isfinite(grad).all()))
assert max(errors) < 1e-6, max(errors)
assert max(orth) < 1e-5 and not any(nonfinite)
print(json.dumps({'records': len(indices), 'folds': 3, 'max_error': max(errors),
                  'orthogonality_max': max(orth), 'finite_gradients': True}))
