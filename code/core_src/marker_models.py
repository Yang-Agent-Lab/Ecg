"""Four-target experiment models; output remains the original eleven labels."""
import math
import torch
from torch import nn
from explore_models import _SPDLog, head


class MarkerModel(nn.Module):
    def __init__(self, method_id, marker_count=0):
        super().__init__()
        if method_id not in {f'N{i}' for i in range(1, 7)}:
            raise ValueError(f'unknown method {method_id}')
        if method_id == 'N6' and not 1 <= marker_count <= 12:
            raise ValueError('N6 requires 1–12 selected markers')
        if method_id != 'N6' and marker_count:
            raise ValueError('markers are only used by N6')
        self.method_id = method_id
        self.encoder = nn.Sequential(nn.Conv1d(12, 16, 7, padding=3), nn.ReLU(),
                                     nn.Conv1d(16, 8, 5, padding=2), nn.ReLU())
        second = method_id in ('N2', 'N4', 'N5', 'N6')
        dim = (176 if second else 32) + (7 if method_id in ('N3', 'N4', 'N5', 'N6') else 0) + marker_count
        self.head = head(dim)

    def forward(self, d):
        x = self.encoder(d['x'])
        masks = d['window_masks'].bool() & d['valid_samples'].bool().unsqueeze(1)
        means, covariances = [], []
        for k in range(4):
            w = masks[:, k].unsqueeze(1).to(x.dtype)
            n = w.sum(-1, keepdim=True)
            mu = (x * w).sum(-1, keepdim=True) / n.clamp_min(1)
            means.append(mu.squeeze(-1))
            if self.method_id in ('N2', 'N4', 'N5', 'N6'):
                centered = (x - mu) * w
                cov = centered @ centered.transpose(-1, -2) / (n - 1).clamp_min(1)
                trace = cov.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
                cov = .9 * cov + (.1 * trace + 1e-4) * torch.eye(8, dtype=x.dtype, device=x.device)
                if self.method_id != 'N5':
                    cov = _SPDLog.apply(cov)
                tri = torch.triu_indices(8, 8, device=x.device)
                scale = torch.where(tri[0] == tri[1], 1., math.sqrt(2))
                covariances.append(cov[:, tri[0], tri[1]] * scale)
        features = means + covariances
        if self.method_id in ('N3', 'N4', 'N5', 'N6'):
            features.append(d['rr'])
        if self.method_id == 'N6':
            features.append(d['marker'])
        return self.head(torch.cat(features, dim=1))
