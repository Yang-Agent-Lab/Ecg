"""Differentiable batch C 25-feature construction for one development record."""
import numpy as np
import torch
from spd_autograd_batch_j import whitening_metrics, spd_invsqrt, spd_log


def orthogonal_columns(raw):
    q, r = torch.linalg.qr(raw, mode='reduced')
    signs = torch.where(torch.diagonal(r) < 0, -torch.ones_like(torch.diagonal(r)),
                        torch.ones_like(torch.diagonal(r)))
    return q * signs.unsqueeze(0)


def summary(values):
    q = torch.tensor([.5, .9, 1.], device=values.device, dtype=values.dtype)
    return torch.cat((values.mean().view(1), values.std(correction=0).view(1),
                      torch.quantile(values, q)))


def features(covariances, w, local_five, metric, eps=1e-6, floor=1e-12):
    if len(covariances) < 2:
        return torch.zeros(25, device=w.device, dtype=w.dtype)
    if not torch.all(covariances[:, :8, 8:] == 0) or not torch.all(covariances[:, 8:, :8] == 0):
        raise ValueError('nonzero cross-band block')
    mats = w.T @ covariances @ w
    mats = (mats + mats.transpose(-1, -2)) * .5 + eps * torch.eye(8, device=w.device, dtype=w.dtype)
    z, tangent = whitening_metrics(mats, metric, floor)
    z_min = torch.linalg.eigvalsh(z.detach()).min()
    if not torch.isfinite(z_min) or z_min <= floor:
        raise FloatingPointError('whitened eigenvalue at or below safety floor')
    eig = torch.linalg.eigvalsh(tangent)
    distance = torch.linalg.matrix_norm(tangent, ord='fro')
    signed = eig[:, 0] + eig[:, -1]
    eig_mats = torch.linalg.eigvalsh(mats)
    if not torch.isfinite(eig_mats).all() or bool((eig_mats <= 0).any()):
        raise FloatingPointError('projected matrix is not SPD')
    condition = eig_mats[:, -1] / eig_mats[:, 0]
    out = torch.cat((summary(distance), summary(signed), torch.zeros(5, dtype=w.dtype, device=w.device),
                     local_five, summary(condition)))
    if not torch.isfinite(out).all() or not torch.isfinite(z).all():
        raise FloatingPointError('non-finite features')
    return out


def features_batch(cov_gpu, offsets, ids, w, local, metric, eps=1e-6, floor=1e-12):
    """Batch all beat matrix operations while retaining per-record summaries."""
    ids = np.asarray(ids, dtype=np.int64)
    lens = offsets[ids + 1] - offsets[ids]
    valid = lens >= 2
    n_valid = lens[valid]
    if not len(n_valid):
        return torch.zeros((len(ids), 25), dtype=w.dtype, device=w.device)
    idx = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in ids[valid]])
    x = cov_gpu[torch.as_tensor(idx, device=w.device)]
    mats = w.T @ x @ w
    mats = (mats + mats.transpose(-1, -2)) * .5 + eps * torch.eye(8, device=w.device, dtype=w.dtype)
    pieces = torch.split(mats, n_valid.tolist())
    refs = torch.cat([(p.sum(dim=0, keepdim=True) - p) / (len(p)-1) for p in pieces])
    invroot = spd_invsqrt(refs, floor)
    z = invroot @ mats @ invroot
    z = (z + z.transpose(-1, -2)) * .5
    z_min = torch.linalg.eigvalsh(z.detach()).min()
    if not torch.isfinite(z_min) or z_min <= floor:
        raise FloatingPointError('whitened eigenvalue at or below safety floor')
    if metric == 'riem':
        tangent = spd_log(z, floor)
    elif metric == 'euc':
        tangent = z - torch.eye(8, device=w.device, dtype=w.dtype)
    else:
        raise ValueError(metric)
    vals = torch.linalg.eigvalsh(tangent)
    distances = torch.linalg.matrix_norm(tangent, ord='fro')
    signs = vals[:, 0] + vals[:, -1]
    eig = torch.linalg.eigvalsh(mats)
    if not torch.isfinite(eig).all() or bool((eig <= 0).any()):
        raise FloatingPointError('projected matrix is not SPD')
    conditions = eig[:, -1] / eig[:, 0]
    values = torch.stack((distances, signs, conditions), dim=-1)
    padded = torch.nn.utils.rnn.pad_sequence(torch.split(values, n_valid.tolist()), batch_first=True)
    lengths = torch.as_tensor(n_valid.copy(), device=w.device)
    mask = torch.arange(padded.shape[1], device=w.device)[None, :] < lengths[:, None]
    weights = mask[:, :, None]
    means = torch.where(weights, padded, 0.).sum(dim=1) / lengths[:, None]
    centered = torch.where(weights, padded - means[:, None, :], 0.)
    # vector_norm has a finite zero derivative when all observations agree.
    std = torch.linalg.vector_norm(centered, dim=1) / lengths[:, None].to(w.dtype).sqrt()
    ordered = torch.sort(torch.where(weights, padded, float('inf')), dim=1).values
    fractions = torch.tensor((.5, .9, 1.), dtype=w.dtype, device=w.device)
    positions = (lengths[:, None] - 1) * fractions[None, :]
    lo, hi = positions.floor().long(), positions.ceil().long()
    lower = torch.gather(ordered, 1, lo[:, :, None].expand(-1, -1, 3))
    upper = torch.gather(ordered, 1, hi[:, :, None].expand(-1, -1, 3))
    quantiles = torch.lerp(lower, upper, (positions-lo)[:, :, None])
    summaries = torch.cat((means[:, None, :], std[:, None, :], quantiles), dim=1)
    zero5 = torch.zeros((len(n_valid), 5), dtype=w.dtype, device=w.device)
    selected = torch.as_tensor(ids[valid].copy(), device=w.device)
    valid_rows = torch.cat((summaries[:, :, 0], summaries[:, :, 1], zero5,
                            local[selected], summaries[:, :, 2]), dim=1)
    # index_copy creates a fresh tensor; rows with fewer than two beats stay zero.
    out = torch.zeros((len(ids), 25), dtype=w.dtype, device=w.device)
    valid_idx = torch.as_tensor(np.flatnonzero(valid), device=w.device)
    out = out.index_copy(0, valid_idx, valid_rows)
    if not torch.isfinite(out).all():
        raise FloatingPointError('non-finite features')
    return out
