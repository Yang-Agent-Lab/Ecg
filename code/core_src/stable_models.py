"""Four-output E4-A networks with padding-safe convolution and pooling."""
import math
import torch
from torch import nn
from explore_models import _SPDLog

STRUCTURES = ('F00', 'F10', 'F01', 'F11')


class StableModel(nn.Module):
    def __init__(self, method):
        super().__init__()
        if method not in STRUCTURES:
            raise ValueError('unknown structure')
        self.method = method
        self.encoder = nn.Sequential(nn.Conv1d(12, 16, 7, padding=3), nn.ReLU(),
                                     nn.Conv1d(16, 8, 5, padding=2), nn.ReLU())
        dim = (176 if method in ('F10', 'F11') else 32) + 7 + (3 if method in ('F01', 'F11') else 0)
        hidden = max(1, round((10000 - 4)/(dim + 5)))
        self.head = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 4))

    def forward(self, data):
        valid = data['valid_samples'].bool().unsqueeze(1)
        # Mask after every layer, including biases, so padding cannot leak back
        # into valid features through the next convolution.
        x = torch.where(valid, data['x'], torch.zeros_like(data['x']))
        for layer in self.encoder:
            x = layer(x)
            x = torch.where(valid, x, torch.zeros_like(x))
        masks = data['window_masks'].bool() & valid
        means, logs = [], []
        for k in range(4):
            w = masks[:, k:k+1].to(x.dtype)
            n = w.sum(-1, keepdim=True)
            mu = (x*w).sum(-1, keepdim=True)/n.clamp_min(1)
            means.append(mu.squeeze(-1))
            if self.method in ('F10', 'F11'):
                centered = (x-mu)*w
                cov = centered @ centered.transpose(-1, -2)/(n-1).clamp_min(1)
                trace = cov.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
                cov = .9*cov + (.1*trace+1e-4)*torch.eye(8, device=x.device, dtype=x.dtype)
                matrix = _SPDLog.apply(cov)
                tri = torch.triu_indices(8, 8, device=x.device)
                scale = torch.where(tri[0] == tri[1], 1., math.sqrt(2))
                logs.append(matrix[:, tri[0], tri[1]]*scale)
        blocks = means + logs + [data['rr']]
        if self.method in ('F01', 'F11'): blocks.append(data['marker'])
        return self.head(torch.cat(blocks, dim=1))


def masked_bce(logits, labels, masks):
    if logits.ndim != 2 or logits.shape[1] != 4 or logits.shape != labels.shape or logits.shape != masks.shape:
        raise ValueError('four-output logits, labels and masks must match')
    if not torch.isfinite(masks).all() or not ((masks == 0) | (masks == 1)).all():
        raise ValueError('invalid label mask')
    observed = masks.bool()
    if not observed.any(): raise ValueError('batch has no observed labels')
    y = labels[observed]
    if not torch.isfinite(y).all() or not ((y == 0) | (y == 1)).all():
        raise ValueError('observed labels must be finite binary values')
    return nn.functional.binary_cross_entropy_with_logits(logits[observed], y)
