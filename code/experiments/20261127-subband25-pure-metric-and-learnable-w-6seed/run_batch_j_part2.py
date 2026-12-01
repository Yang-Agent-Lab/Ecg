#!/usr/bin/env python3
"""Batch J learnable projection: isolated T/V data, physical GPU 1 only."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import sys, json, argparse, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from learnable_w_features import features_batch, orthogonal_columns

ROOT = Path('<SERVER_CODE_ROOT>')
SCRATCH = ROOT / '.scratch'
OUT = SCRATCH / '20261127-subband25-pure-metric-and-learnable-w-6seed'
for p in sorted(SCRATCH.glob('*')):
    if p.is_dir(): sys.path.append(str(p))
sys.path.extend((str(SCRATCH), str(ROOT / 'releases/stable-geometry-continuation-20261106-r1')))
import mt4_stage2_riemann_concat_and_mlp_6seed_20261124 as stage

HELD = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')
SEEDS = range(101, 107)
REGS = (.01, .1)
BATCH_SIZE = 256

class Context:
    def __init__(self):
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        torch.use_deterministic_algorithms(True)
        self.device = torch.device('cuda:0')
        self.data = stage.mt4.load_tv_data_with_4tasks(ROOT)
        assert len(self.data['rows']) == 7112 and set(self.data['role']) <= {'T', 'V'}
        with np.load(OUT / 'features_part1.npz', allow_pickle=False) as z:
            assert np.array_equal(z['rows'], self.data['rows'])
            assert np.array_equal(z['source'], self.data['source'])
            assert np.array_equal(z['role'], self.data['role'])
            self.ws = z['projection_W'].copy()
            self.fixed = {'riem': z['fixed_w_riem_ref'].copy(), 'euc': z['fixed_w_euc_exact'].copy()}
        with np.load(OUT / 'development_beat_matrices.npz', allow_pickle=False) as z:
            self.offsets, self.cov = z['offsets'].copy(), z['cov'].copy()
        assert len(self.offsets) == 7113 and self.offsets[-1] == len(self.cov)
        assert np.isfinite(self.cov).all()
        self.cov_gpu = torch.as_tensor(self.cov, dtype=torch.float64, device=self.device)

    def fold(self, held, seed, mode, smoke):
        d, fi = self.data, HELD.index(held)
        fit = np.flatnonzero((d['source'] != held) & (d['role'] == 'T'))
        val = np.flatnonzero((d['source'] != held) & (d['role'] == 'V'))
        tgt = np.flatnonzero((d['source'] == held) & (d['role'] == 'V'))
        if smoke: fit, val, tgt = fit[:64], val[:64], tgt[:64]
        assert len(np.unique(d['y'][val])) == 2, 'smoke validation has one class'
        with np.load(SCRATCH / '20261124-multitask-confounder-highpass-stage1-6seed/frozen_bigru' /
                     f'hp_aug_mt4_s1__seed{seed}__{held}.npz', allow_pickle=False) as z:
            logits, hidden = z['z_all'][:, 0].astype(np.float32), z['h_all'].astype(np.float32)
        g = self.fixed[mode][fi].astype(np.float64)
        mean = torch.tensor(g[fit].mean(0), dtype=torch.float64, device=self.device)
        std = torch.tensor(np.maximum(g[fit].std(0), 1e-6), dtype=torch.float64, device=self.device)
        w0 = torch.tensor(self.ws[fi], dtype=torch.float64, device=self.device)
        local = torch.tensor(self.fixed['riem'][fi, :, 15:20], dtype=torch.float64, device=self.device)
        return {'fit': fit, 'val': val, 'tgt': tgt, 'logits': torch.tensor(logits, device=self.device),
                'hidden': torch.tensor(hidden, device=self.device), 'y': torch.tensor(d['y'].astype(np.float32), device=self.device),
                'mean': mean, 'std': std, 'w0': w0, 'local': local, 'mode': mode}

    def get_features(self, ids, w, local, mode):
        return features_batch(self.cov_gpu, self.offsets, ids, w, local, mode)

    def predict(self, head, raw, f, ids, mode):
        head.eval()
        result = []
        with torch.no_grad():
            w = orthogonal_columns(raw)
            for chunk in np.array_split(ids, max(1, math.ceil(len(ids)/BATCH_SIZE))):
                g = self.get_features(chunk, w, f['local'], mode)
                x = torch.cat((f['hidden'][chunk], ((g - f['mean']) / f['std']).float()), dim=1)
                result.append(head(f['logits'][chunk], x).cpu().numpy().astype(np.float64))
        return np.concatenate(result)

    def train(self, f, seed, reg, smoke, epoch_limit=None):
        stage.set_full_deterministic(seed + 40000)
        raw = torch.nn.Parameter(f['w0'].clone())
        head = stage.SingleConcatHead(int(f['hidden'].shape[1] + 25)).to(self.device)
        opt = torch.optim.AdamW([{'params': head.parameters()}, {'params': [raw], 'weight_decay': 0.}], lr=1e-3, weight_decay=1e-2)
        rng = np.random.default_rng(seed + 700)
        yv = self.data['y'][f['val']]
        vs = self.data['source'][f['val']]
        sources = np.unique(vs)
        best = stage.macro_val_ap(yv, vs, sources, self.predict(head, raw, f, f['val'], f['mode']))
        state = (raw.detach().clone(), {k: v.detach().clone() for k, v in head.state_dict().items()})
        best_ep = 0
        max_epochs = epoch_limit if epoch_limit is not None else (2 if smoke else 60)
        for ep in range(1, max_epochs + 1):
            torch.cuda.synchronize()
            start_time = time.perf_counter()
            head.train()
            for ids in np.array_split(rng.permutation(f['fit']), max(1, math.ceil(len(f['fit'])/BATCH_SIZE))):
                opt.zero_grad(set_to_none=True)
                w = orthogonal_columns(raw)
                g = self.get_features(ids, w, f['local'], f['mode'])
                x = torch.cat((f['hidden'][ids], ((g-f['mean'])/f['std']).float()), dim=1)
                p = head(f['logits'][ids], x)
                shift = (w @ w.T - f['w0'] @ f['w0'].T).square().sum()
                loss = F.binary_cross_entropy_with_logits(p, f['y'][ids]) + reg * shift
                if not torch.isfinite(loss): raise FloatingPointError('non-finite loss')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in [raw, *head.parameters()]):
                    raise FloatingPointError('non-finite gradient')
                opt.step()
            score = stage.macro_val_ap(yv, vs, sources, self.predict(head, raw, f, f['val'], f['mode']))
            torch.cuda.synchronize()
            print(f'seed={seed} mode={f["mode"]} reg={reg} ep={ep} val={score:.6f} epoch_seconds={time.perf_counter()-start_time:.3f}', flush=True)
            if score > best:
                best, best_ep = score, ep
                state = (raw.detach().clone(), {k: v.detach().clone() for k, v in head.state_dict().items()})
            if not smoke and ep >= 5 and ep-best_ep >= 10: break
        raw0, head0 = state
        head.load_state_dict(head0)
        w = orthogonal_columns(raw0)
        error = float(torch.linalg.matrix_norm(w.T @ w - torch.eye(8, device=self.device, dtype=w.dtype)))
        assert error < 1e-5
        val = self.predict(head, raw0, f, f['val'], f['mode'])
        tgt = self.predict(head, raw0, f, f['tgt'], f['mode'])
        return {'w': w.detach().cpu().numpy(), 'val_logits': val, 'tgt_logits': tgt,
                'best_ap': float(best), 'best_ep': best_ep, 'reg': reg, 'orthogonality_error': error}

    def swap(self, f, learned, seed, other):
        w = torch.tensor(learned['w'], dtype=torch.float64, device=self.device)
        with torch.no_grad():
            g = self.get_features(np.arange(len(self.data['rows'])), w, f['local'], other).cpu().numpy().astype(np.float32)
        mean, std = g[f['fit']].mean(0), np.maximum(g[f['fit']].std(0), 1e-6)
        x = torch.cat((f['hidden'], torch.tensor((g-mean)/std, device=self.device)), dim=1)
        yv, vs = self.data['y'][f['val']], self.data['source'][f['val']]
        sources = np.unique(vs)
        baseline = stage.macro_val_ap(yv, vs, sources, f['logits'][f['val']].cpu().numpy())
        return stage.fit_single_concat(f['logits'], x, f['y'], f['fit'], f['val'], f['tgt'],
                                       yv, vs, sources, baseline, seed, self.device, smoke=False)

def smoke(ctx):
    receipt = {}
    for held in HELD:
        for mode in ('riem', 'euc'):
            f = ctx.fold(held, 101, mode, True)
            a, b = ctx.train(f, 101, REGS[0], True), ctx.train(f, 101, REGS[0], True)
            err = max(float(np.max(np.abs(a[k]-b[k]))) for k in ('w', 'val_logits', 'tgt_logits'))
            assert err == 0. and a['best_ep'] == b['best_ep']
            receipt[held + '__' + mode] = {'replay_max_abs_error': err, 'orthogonality_error': a['orthogonality_error'],
                                           'subset_records': [len(f[k]) for k in ('fit', 'val', 'tgt')], 'epochs': 2}
    path = OUT / 'part2_training_smoke_both_metrics.json'
    path.write_text(json.dumps({'passed': True, 'scope': 'seed 101, 3 folds, reduced-size and 2 epochs',
                                'folds': receipt}, indent=2) + '\n')
    print('SMOKE_PASSED', flush=True)

def full(ctx):
    assert json.loads((OUT / 'batch_equivalence_sorted_smoke.json').read_text())['passed']
    receipt = json.loads((OUT / 'part2_training_smoke_both_metrics.json').read_text())
    assert receipt['passed'] and len(receipt['folds']) == 6
    for seed in SEEDS:
        for held in HELD:
            for mode in ('riem', 'euc'):
                f = ctx.fold(held, seed, mode, False)
                candidates = [ctx.train(f, seed, reg, False) for reg in REGS]
                learned = max(candidates, key=lambda x: x['best_ap'])
                temp = stage.fit_temperature(learned['val_logits'], ctx.data['y'][f['val']])
                path = OUT / 'part2_training' / f'seed{seed}' / f'{held}__learnable_w_{mode}.npz'
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists(): raise FileExistsError(path)
                np.savez_compressed(path, val_idx=f['val'], tgt_idx=f['tgt'], w=learned['w'],
                                    val_probs_cal=stage.sigmoid_np(learned['val_logits']/temp),
                                    tgt_probs_cal=stage.sigmoid_np(learned['tgt_logits']/temp),
                                    best_ap=learned['best_ap'], best_ep=learned['best_ep'], reg=learned['reg'],
                                    candidate_regularizations=np.asarray(REGS),
                                    candidate_val_ap=np.asarray([c['best_ap'] for c in candidates]),
                                    orthogonality_error=learned['orthogonality_error'], temperature=temp)
                other = 'euc' if mode == 'riem' else 'riem'
                swapped = ctx.swap(f, learned, seed, other)
                dest = path.with_name(f'{held}__swap_{mode}W_{other}Metric.npz')
                if dest.exists(): raise FileExistsError(dest)
                np.savez_compressed(dest, val_idx=f['val'], tgt_idx=f['tgt'], **swapped)
                print('FINISHED', seed, held, mode, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--full', action='store_true')
    p.add_argument('--benchmark', action='store_true')
    args = p.parse_args()
    if not (args.smoke or args.full or args.benchmark): p.error('choose --smoke, --full or --benchmark')
    assert json.loads((OUT / 'batch_equivalence_sorted_smoke.json').read_text())['passed']
    ctx = Context()
    if args.benchmark:
        f = ctx.fold(HELD[0], 101, 'riem', False)
        ctx.train(f, 101, REGS[0], False, epoch_limit=1)
    if args.smoke: smoke(ctx)
    if args.full: full(ctx)
