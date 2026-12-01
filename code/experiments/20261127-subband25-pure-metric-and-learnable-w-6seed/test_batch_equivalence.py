"""Compare batched and recordwise values and projection gradients on GPU 1."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import json
from pathlib import Path
import numpy as np
import torch
from learnable_w_features import features, features_batch, orthogonal_columns

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
root = Path(__file__).resolve().parent
with np.load(root/'development_beat_matrices.npz', allow_pickle=False) as z:
    offsets, cov = z['offsets'].copy(), z['cov'].copy()
with np.load(root/'features_part1.npz', allow_pickle=False) as z:
    ws, local_np = z['projection_W'].copy(), z['fixed_w_riem_ref'][0, :, 15:20].copy()
device = torch.device('cuda:0')
cov = torch.as_tensor(cov, dtype=torch.float64, device=device)
local = torch.as_tensor(local_np, dtype=torch.float64, device=device)
ids = np.array([i for i in range(len(offsets)-1) if offsets[i+1]-offsets[i] >= 3][:20])
assert len(ids) == 20
errors, grad_errors = [], []
for mode in ('riem', 'euc'):
    for i in ids:
        x = cov[offsets[i]:offsets[i+1]]
        raw = torch.tensor(ws[0], dtype=torch.float64, device=device, requires_grad=True)
        original = features(x, orthogonal_columns(raw), local[i], mode)
        weights = torch.linspace(.1, 1., 25, device=device, dtype=torch.float64)
        go, = torch.autograd.grad((original*weights).sum(), raw)
        raw2 = torch.tensor(ws[0], dtype=torch.float64, device=device, requires_grad=True)
        batched = features_batch(cov, offsets, np.array([i]), orthogonal_columns(raw2), local, mode)[0]
        gb, = torch.autograd.grad((batched*weights).sum(), raw2)
        errors.append(float((original-batched).abs().max()))
        grad_errors.append(float((go-gb).abs().max()))
    raw = torch.tensor(ws[0], dtype=torch.float64, device=device, requires_grad=True)
    expected = torch.stack([features(cov[offsets[i]:offsets[i+1]], orthogonal_columns(raw), local[i], mode) for i in ids])
    grad_a, = torch.autograd.grad(expected.sum(), raw)
    raw2 = torch.tensor(ws[0], dtype=torch.float64, device=device, requires_grad=True)
    actual = features_batch(cov, offsets, ids, orthogonal_columns(raw2), local, mode)
    grad_b, = torch.autograd.grad(actual.sum(), raw2)
    errors.append(float((expected-actual).abs().max()))
    grad_errors.append(float((grad_a-grad_b).abs().max()))
assert max(errors) < 1e-11 and max(grad_errors) < 1e-11, (max(errors), max(grad_errors))
receipt = {'passed': True, 'records': 20, 'metrics': ['riem', 'euc'],
           'max_feature_error': max(errors), 'max_gradient_error': max(grad_errors), 'physical_gpu': 1}
(root/'batch_equivalence_sorted_smoke.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt), flush=True)
