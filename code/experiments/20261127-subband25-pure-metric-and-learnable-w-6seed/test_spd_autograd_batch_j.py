"""Numerical derivative checks for the isolated SPD autograd primitive."""
import json
import torch
from spd_autograd_batch_j import spd_log, spd_invsqrt, whitening_metrics

torch.set_num_threads(1)
torch.manual_seed(101)
a = torch.randn(4, 4, dtype=torch.float64)
x = (a @ a.T + .5 * torch.eye(4, dtype=torch.float64)).requires_grad_()
for f in (spd_log, spd_invsqrt):
    assert torch.autograd.gradcheck(f, (x,), eps=1e-6, atol=1e-5, rtol=1e-4)
    identity = torch.eye(4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (identity,), eps=1e-6, atol=1e-5, rtol=1e-4)
    out = f(identity)
    grad, = torch.autograd.grad(out.sum(), identity)
    assert torch.isfinite(out).all() and torch.isfinite(grad).all()
projected = torch.stack((x.detach(), x.detach() * 1.2, x.detach() * .8)).requires_grad_()
for mode in ('riem', 'euc'):
    z, metric = whitening_metrics(projected, mode)
    grad, = torch.autograd.grad(metric.square().sum(), projected)
    assert torch.isfinite(z).all() and torch.isfinite(metric).all() and torch.isfinite(grad).all()
print(json.dumps({'gradcheck': 'passed on general and repeated eigenvalues',
                  'finite_forward_and_backward': True, 'device': 'cpu'}))
