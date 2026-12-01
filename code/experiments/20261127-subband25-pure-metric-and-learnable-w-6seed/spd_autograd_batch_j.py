"""Stable symmetric SPD matrix functions for the Batch J differentiable path.

The spectral backward uses divided differences with the repeated-eigenvalue
limit instead of differentiating eigenvectors. Clipped eigenvalues have zero
derivative below the floor. Double precision is intentional.
"""
import torch


class _SymmetricSpectral(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, mode, floor):
        matrix = (matrix + matrix.transpose(-1, -2)) * .5
        eig, vec = torch.linalg.eigh(matrix)
        if not torch.isfinite(eig).all():
            raise FloatingPointError('non-finite SPD eigenvalues')
        x = eig.clamp_min(floor)
        if mode == 'log':
            fx = x.log()
            derivative = x.reciprocal()
        elif mode == 'invsqrt':
            fx = x.rsqrt()
            derivative = -.5 * x.pow(-1.5)
        else:
            raise ValueError(mode)
        derivative = torch.where(eig > floor, derivative, torch.zeros_like(eig))
        ctx.save_for_backward(eig, fx, derivative, vec)
        return (vec * fx.unsqueeze(-2)) @ vec.transpose(-1, -2)

    @staticmethod
    def backward(ctx, grad_output):
        eig, fx, derivative, vec = ctx.saved_tensors
        gap = eig.unsqueeze(-1) - eig.unsqueeze(-2)
        fdiff = fx.unsqueeze(-1) - fx.unsqueeze(-2)
        scale = torch.maximum(eig.abs().unsqueeze(-1), eig.abs().unsqueeze(-2)).clamp_min(1.)
        close = gap.abs() <= 1e-10 * scale
        safe_gap = torch.where(close, torch.ones_like(gap), gap)
        limit = .5 * (derivative.unsqueeze(-1) + derivative.unsqueeze(-2))
        loewner = torch.where(close, limit, fdiff / safe_gap)
        grad = (grad_output + grad_output.transpose(-1, -2)) * .5
        grad = vec.transpose(-1, -2) @ grad @ vec
        grad = vec @ (loewner * grad) @ vec.transpose(-1, -2)
        return (grad + grad.transpose(-1, -2)) * .5, None, None


def spd_log(matrix, floor=1e-12):
    return _SymmetricSpectral.apply(matrix, 'log', floor)


def spd_invsqrt(matrix, floor=1e-12):
    return _SymmetricSpectral.apply(matrix, 'invsqrt', floor)


def whitening_metrics(projected, mode, floor=1e-12):
    """Return the record's leave-one-beat-out whitened matrices and metric."""
    n = projected.shape[0]
    if n < 2:
        raise ValueError('at least two beats required')
    reference = (projected.sum(dim=0, keepdim=True) - projected) / (n - 1)
    invroot = spd_invsqrt(reference, floor)
    z = invroot @ projected @ invroot
    z = (z + z.transpose(-1, -2)) * .5
    if mode == 'riem':
        metric = spd_log(z, floor)
    elif mode == 'euc':
        metric = z - torch.eye(z.shape[-1], dtype=z.dtype, device=z.device)
    else:
        raise ValueError(mode)
    return z, metric
