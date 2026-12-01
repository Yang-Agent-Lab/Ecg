"""Neural models for the approved exploration; inputs follow INTERFACE.md."""
import math
import torch
from torch import nn
from s05_deep_baseline import ResNet1d


class _SPDLog(torch.autograd.Function):
    """Spectral logarithm with the continuous divided-difference derivative."""
    @staticmethod
    def forward(ctx, a):
        values, vectors = torch.linalg.eigh(a)
        if not torch.isfinite(values).all() or (values <= 0).any():
            raise ValueError('matrix logarithm requires finite positive eigenvalues')
        ctx.save_for_backward(values, vectors)
        return (vectors * values.log().unsqueeze(-2)) @ vectors.transpose(-1, -2)

    @staticmethod
    def backward(ctx, grad):
        values, vectors = ctx.saved_tensors
        x, y = values.unsqueeze(-1), values.unsqueeze(-2)
        delta = x - y
        close = delta.abs() <= 1e-5 * torch.maximum(x, y)
        safe = torch.where(close, torch.ones_like(delta), delta)
        ratio = (x.log() - y.log()) / safe
        # Symmetric first-order limit; no eigenvector derivative singularity.
        ratio = torch.where(close, 2 / (x + y), ratio)
        g = (grad + grad.transpose(-1, -2)) * .5
        return vectors @ (ratio * (vectors.transpose(-1, -2) @ g @ vectors)) @ vectors.transpose(-1, -2)


def head(dim, hidden=None):
    hidden = hidden or max(1, round((10000 - 11) / (dim + 12)))
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 11))


class FeatureMLP(nn.Module):
    def __init__(self, method):
        super().__init__(); self.method = method
        self.head = head({'M03': 144, 'M04': 144, 'M09': 151, 'M10': 252}[method], 64 if method in ('M03', 'M04') else None)

    def forward(self, d):
        x = d['g'] if self.method in ('M03', 'M04') else (torch.cat((d['g'], d['rr']), 1) if self.method == 'M09' else d['beat_stats'])
        return self.head(x)


class BeatGRU(nn.Module):
    def __init__(self):
        super().__init__(); self.gru = nn.GRU(111, 32, batch_first=True); self.head = head(68)

    def forward(self, d):
        mask = d['beat_mask'].bool(); inp = torch.cat((d['beat'], d['beat_band_mask'].to(d['beat'].dtype)), -1)
        # Compact valid beats; no-beat examples receive a zero recurrent representation.
        z = inp.new_zeros((inp.shape[0], 32))
        for i in range(inp.shape[0]):
            seq = inp[i, mask[i]]
            if seq.shape[0]:
                _, h = self.gru(seq.unsqueeze(0)); z[i] = h[-1, 0]
        return self.head(torch.cat((z, d['whole']), 1))


class WindowPool(nn.Module):
    def __init__(self, second_order):
        super().__init__(); self.second_order = second_order
        self.encoder = nn.Sequential(nn.Conv1d(12, 16, 7, padding=3), nn.ReLU(), nn.Conv1d(16, 8, 5, padding=2), nn.ReLU())
        self.head = head(176 if second_order else 32)

    def forward(self, d):
        x = self.encoder(d['x']); masks = d['window_masks'].bool() & d['valid_samples'].bool().unsqueeze(1)
        means, logs = [], []
        for k in range(4):
            w = masks[:, k].unsqueeze(1).to(x.dtype); n = w.sum(-1, keepdim=True)
            mu = (x * w).sum(-1, keepdim=True) / n.clamp_min(1)
            means.append(mu.squeeze(-1))
            if self.second_order:
                centered = (x - mu) * w
                cov = centered @ centered.transpose(-1, -2) / (n - 1).clamp_min(1)
                trace = cov.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
                eye = torch.eye(8, dtype=x.dtype, device=x.device)
                cov = .9 * cov + (.1 * trace + 1e-4) * eye
                log = _SPDLog.apply(cov)
                tri = torch.triu_indices(8, 8, device=x.device)
                scale = torch.where(tri[0] == tri[1], 1., math.sqrt(2))
                logs.append(log[:, tri[0], tri[1]] * scale)
        return self.head(torch.cat(means + logs, 1))


class WaveModel(nn.Module):
    def __init__(self, method):
        super().__init__(); self.method = method
        self.wave = ResNet1d(n_extra=144 if method == 'M08' else 0)
        if method in ('M15', 'M16'):
            self.geometry = nn.Sequential(nn.Linear(144, 128), nn.ReLU())
            self.delta = nn.Linear(128, 11); nn.init.zeros_(self.delta.weight); nn.init.zeros_(self.delta.bias)
            self.gate = nn.Linear(256 + 128 + (3 if method == 'M16' else 0), 11)

    def forward(self, d, return_feat=False):
        logits, h = self.wave(d['x'], d['g'] if self.method == 'M08' else None, return_feat=True)
        if self.method in ('M15', 'M16'):
            geom = self.geometry(d['g']); gate_in = [h, geom]
            if self.method == 'M16': gate_in.append(d['quality'])
            logits = logits + torch.sigmoid(self.gate(torch.cat(gate_in, 1))) * self.delta(geom)
        return (logits, h) if return_feat else logits


def make_model(method_id):
    if method_id in ('M03', 'M04', 'M09', 'M10'): return FeatureMLP(method_id)
    if method_id in ('M11', 'M12'): return BeatGRU()
    if method_id in ('M13', 'M14'): return WindowPool(method_id == 'M14')
    if method_id in ('M06', 'M07', 'M08', 'M15', 'M16'): return WaveModel(method_id)
    raise ValueError(f'unknown neural method: {method_id}')
