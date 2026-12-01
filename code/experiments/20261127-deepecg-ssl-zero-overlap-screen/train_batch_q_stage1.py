"""Batch Q CUDA entry point. Only frozen T/V waveforms and metadata are read."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
import importlib.util
import copy

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path('<SERVER_CODE_ROOT>')
HERE = ROOT / '.scratch/20261127-deepecg-ssl-zero-overlap-screen'
MODEL_DIR = ROOT / '.scratch/pretrained_fm/deepecg_ssl'
sys.path.insert(0, str(MODEL_DIR))
if not MODEL_DIR.exists():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / '.scratch/pretrained_fm/deepecg_ssl'))
from deepecg_ssl_backbone import DeepECGSSLClassifier


def seed_everything(seed=101):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def smoke_inputs():
    path = ROOT / '.scratch/20261127-crossband-spd-and-geodesic-inflection-6seed/features_batch_c.npz'
    with np.load(path, allow_pickle=False) as z:
        role = z['role'].copy()
        rows = z['rows'].copy()
    assert len(rows) == 7112 and len(set(rows.tolist())) == 7112
    masks = np.load(HERE / 'tv_padding_mask.npy', mmap_mode='r', allow_pickle=False)
    waves = np.load(HERE / 'tv_250hz_mv.npy', mmap_mode='r', allow_pickle=False)
    assert masks.shape == (7112, 2500) and waves.shape == (7112, 12, 2500)
    short = np.flatnonzero((role == 'T') & np.asarray(masks[:, -1]))
    assert len(short) == 2, f'expected two short training records, found {len(short)}'
    other = np.flatnonzero((role == 'T') & ~np.asarray(masks[:, -1]))[:6]
    ix = np.concatenate((short, other))
    assert len(ix) == 8 and np.all((~np.asarray(masks[short])).sum(1) == 2250)
    return np.asarray(waves[ix]).copy(), np.asarray(masks[ix]).copy(), rows[ix]


def construct(mode):
    model = DeepECGSSLClassifier(freeze_mode={'linear': 'linear', 'top_k': 'top_k',
                                               'rand_init': 'none'}[mode],
                                 unfreeze_last_k=2, dropout=0.2).cuda()
    if mode != 'rand_init':
        report = model.backbone.load_pretrained(MODEL_DIR / 'base_ssl.pt')
        assert report['keys'] == 207 and not report['missing'] and not report['unexpected']
    return model


def replay(mode, batch_size, x, mask):
    seed_everything()
    model = construct(mode)
    model.train()
    if mode == 'linear':
        model.backbone.eval()
    opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    x = torch.from_numpy(np.tile(x, (batch_size // 8, 1, 1))).cuda()
    mask = torch.from_numpy(np.tile(mask, (batch_size // 8, 1))).cuda()
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(2):
        torch.cuda.synchronize()
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        logits = model(x, mask)
        assert torch.isfinite(logits).all()
        loss = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert any(g is not None and torch.isfinite(g).all() and g.abs().max() > 0 for g in grads)
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        assert all(g is None or torch.isfinite(g).all() for g in grads)
        opt.step()
        torch.cuda.synchronize()
        timings.append(time.monotonic() - start)
    state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    peak = torch.cuda.max_memory_allocated()
    del model, opt, x, mask
    torch.cuda.empty_cache()
    return state, timings, peak


def smoke():
    receipt = {'status': 'FAIL', 'device': os.environ.get('CUDA_VISIBLE_DEVICES'), 'cases': {}}
    try:
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        x, mask, rows = smoke_inputs()
        receipt['training_rows'] = rows.tolist()
        for mode in ('linear', 'top_k', 'rand_init'):
            for batch in (8, 32):
                a, durations, peak = replay(mode, batch, x, mask)
                b, durations2, peak2 = replay(mode, batch, x, mask)
                assert a.keys() == b.keys()
                delta = max((a[n] - b[n]).abs().max().item() for n in a)
                assert delta == 0.0, f'{mode} batch {batch}: replay error {delta}'
                receipt['cases'][f'{mode}_batch{batch}'] = {
                    'replay_max_abs_error': delta, 'step_seconds': durations,
                    'replay_step_seconds': durations2, 'peak_bytes': max(peak, peak2),
                    'finite': True, 'gradient_isolation': True}
                print(f'SMOKE_PASS {mode} batch={batch} peak={max(peak, peak2)}', flush=True)
        receipt['status'] = 'PASS'
    except Exception as exc:
        receipt['error'] = str(exc)
        receipt['traceback'] = traceback.format_exc()
    (HERE / 'gpu_smoke_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if receipt['status'] != 'PASS':
        raise RuntimeError(receipt.get('error', 'CUDA smoke failed'))


TASKS = ('PVC', 'PAC', 'AF', 'RBBB')
ARMS = ('deepecg_ssl_linear', 'deepecg_ssl_top_ft_k2', 'deepecg_ssl_top_ft_k4',
        'deepecg_ssl_top_ft', 'deepecg_rand_init')


def masked_loss(logits, labels, weight):
    valid = torch.isfinite(labels)
    safe = torch.where(valid, labels, torch.zeros_like(labels))
    losses = F.binary_cross_entropy_with_logits(logits, safe, pos_weight=weight, reduction='none')
    return (losses * valid).sum() / valid.sum().clamp(min=1)


def weights_for(y):
    valid = np.isfinite(y)
    pos = ((y == 1) & valid).sum(axis=0)
    neg = ((y == 0) & valid).sum(axis=0)
    return np.clip(neg / np.maximum(pos, 1), 1, 10).astype(np.float32)


def augment(x, mask):
    gain = 0.9 + 0.2 * torch.rand((len(x), 1, 1), device=x.device)
    x = x * gain + 0.01 * torch.randn_like(x)
    return x.masked_fill(mask[:, None, :], 0)


def metrics(y, scores):
    from sklearn.metrics import average_precision_score
    result = {}
    for j, task in enumerate(TASKS):
        ok = np.isfinite(y[:, j]) & np.isfinite(scores[:, j])
        result[task] = (float(average_precision_score(y[ok, j], scores[ok, j]))
                        if ok.any() and np.any(y[ok, j] == 1) else None)
    result['macro_AP'] = (float(np.mean([result[t] for t in TASKS]))
                          if all(result[t] is not None for t in TASKS) else None)
    return result


def calibrate(y, logits):
    from scipy.optimize import minimize_scalar
    temperatures = []
    for j in range(4):
        ok = np.isfinite(y[:, j]) & np.isfinite(logits[:, j])
        if not ok.any():
            raise ValueError(f'No validation labels for {TASKS[j]}')
        z, target = logits[ok, j].astype(np.float64), y[ok, j].astype(np.float64)
        result = minimize_scalar(lambda t: np.mean(np.logaddexp(0, z / np.exp(t)) - target * z / np.exp(t)),
                                 bounds=(-2.5, 2.5), method='bounded')
        if not result.success:
            raise RuntimeError(f'Temperature fitting failed: {result.message}')
        temperatures.append(np.exp(result.x))
    return np.asarray(temperatures)


def probabilities(logits, temp):
    from scipy.special import expit
    return expit(logits / temp).astype(np.float32)


def choose_top(k2_score, k4_score):
    if k2_score is None or k4_score is None:
        raise ValueError('Cannot select a top arm without all four validation APs')
    return ARMS[1] if k2_score >= k4_score else ARMS[2]


def batches(indices, size, shuffle=False):
    indices = np.asarray(indices)
    if shuffle:
        indices = np.random.permutation(indices)
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def infer(model, indices, waves, masks, feats=None, batch_size=32):
    out = []
    model.eval()
    with torch.no_grad():
        for ix in batches(indices, batch_size):
            if feats is not None:
                z = model(torch.from_numpy(np.array(feats[ix], copy=True)).cuda())
            else:
                x = torch.from_numpy(np.array(waves[ix], copy=True)).cuda()
                m = torch.from_numpy(np.array(masks[ix], copy=True)).cuda()
                z = model(x, m)
            out.append(z.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def frozen_features(waves, masks):
    seed_everything(10100)
    model = construct('linear').eval()
    def extract(ix):
        with torch.no_grad():
            x = torch.from_numpy(np.array(waves[ix], copy=True)).cuda()
            m = torch.from_numpy(np.array(masks[ix], copy=True)).cuda()
            return model.backbone(x, m).cpu().numpy()
    a, b = extract(np.arange(8)), extract(np.arange(8))
    assert np.max(np.abs(a - b)) == 0.0
    out = np.lib.format.open_memmap(HERE / 'ssl_frozen_feats_768.npy', mode='w+', dtype=np.float32, shape=(7112, 768))
    for ix in batches(np.arange(7112), 64):
        out[ix] = extract(ix)
    out.flush()
    del model
    torch.cuda.empty_cache()
    return out


def train_fold(arm, arm_id, f_idx, tr, val, tgt, y, waves, masks, feats):
    seed_everything(10100 + arm_id * 100 + f_idx)
    w = torch.from_numpy(weights_for(y[tr])).cuda()
    labels = torch.from_numpy(y.astype(np.float32)).cuda()
    if arm == ARMS[0]:
        best = None
        for wd in (1e-4, 1e-3, 1e-2, 1e-1):
            model = torch.nn.Linear(768, 4).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=wd)
            for step in range(200):
                ix = np.random.choice(tr, min(128, len(tr)), replace=False)
                x = torch.from_numpy(np.array(feats[ix], copy=True)).cuda()
                opt.zero_grad(set_to_none=True)
                masked_loss(model(x), labels[ix], w).backward()
                opt.step()
            zv = infer(model, val, waves, masks, feats)
            score = metrics(y[val], zv)['macro_AP']
            if score is None:
                raise ValueError('Missing class in non-target validation')
            if best is None or score > best[0]:
                best = (score, cpu_copy(model.state_dict()), wd)
        model.load_state_dict(best[1])
        return infer(model, val, waves, masks, feats), infer(model, tgt, waves, masks, feats), {'best_epoch': 200, 'weight_decay': best[2], 'nontarget_v_macro_AP': best[0]}
    mode = 'none' if arm == ARMS[4] else 'top_k'
    k = 2 if arm == ARMS[1] else 4
    model = DeepECGSSLClassifier(freeze_mode=mode, unfreeze_last_k=k, dropout=0.2).cuda()
    if mode != 'none':
        report = model.backbone.load_pretrained(MODEL_DIR / 'base_ssl.pt')
        assert report['keys'] == 207 and not report['missing'] and not report['unexpected']
    groups = ([{'params': model.parameters(), 'lr': 3e-4}] if mode == 'none' else
              [{'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': 5e-5 if k == 2 else 3e-5},
               {'params': model.classifier.parameters(), 'lr': 5e-4}])
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    epochs, patience = (30, 7) if mode == 'none' else (25, 6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best_score, best_state, best_epoch, stale, batch_size = -float('inf'), None, 0, 0, 32
    for epoch in range(1, epochs + 1):
        model.train()
        # Restart the entire epoch on OOM to avoid silently skipping samples.
        epoch_state = cpu_copy(model.state_dict())
        opt_state = cpu_copy(opt.state_dict())
        rng_cpu, rng_gpu, rng_np = torch.get_rng_state(), torch.cuda.get_rng_state(), np.random.get_state()
        while True:
            try:
                for ix in batches(tr, batch_size, shuffle=True):
                    x = torch.from_numpy(np.array(waves[ix], copy=True)).cuda()
                    m = torch.from_numpy(np.array(masks[ix], copy=True)).cuda()
                    opt.zero_grad(set_to_none=True)
                    loss = masked_loss(model(augment(x, m), m), labels[ix], w)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                break
            except torch.cuda.OutOfMemoryError:
                if batch_size == 16:
                    raise
                model.load_state_dict(epoch_state); opt.load_state_dict(opt_state)
                torch.set_rng_state(rng_cpu); torch.cuda.set_rng_state(rng_gpu); np.random.set_state(rng_np)
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); batch_size = 16
        scheduler.step()
        zv = infer(model, val, waves, masks, batch_size=batch_size)
        score = metrics(y[val], zv)['macro_AP']
        if score is None:
            raise ValueError('Missing class in non-target validation')
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = cpu_copy(model.state_dict())
        else:
            stale += 1
        if epoch >= 5 and stale >= patience:
            break
    model.load_state_dict(best_state)
    result = (infer(model, val, waves, masks, batch_size=batch_size),
              infer(model, tgt, waves, masks, batch_size=batch_size),
              {'best_epoch': best_epoch, 'nontarget_v_macro_AP': best_score, 'batch_size': batch_size})
    del model, opt
    torch.cuda.empty_cache()
    return result


def run_all():
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    h_path = ROOT / '.scratch/20261127-dual-engine-unified-081-074-6seed/run_batch_h.py'
    spec = importlib.util.spec_from_file_location('batch_h', h_path)
    h = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(h_path.parent))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    try:
        spec.loader.exec_module(h)
    finally:
        if visible is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = visible
    data = h.inputs.load_data()
    assert set(data['role']) == {'T', 'V'} and len(data['rows']) == 7112
    waves = np.load(HERE / 'tv_250hz_mv.npy', mmap_mode='r', allow_pickle=False)
    masks = np.load(HERE / 'tv_padding_mask.npy', mmap_mode='r', allow_pickle=False)
    assert waves.shape == (7112, 12, 2500) and waves.dtype == np.float32
    assert masks.shape == (7112, 2500) and masks.dtype == np.bool_
    y = np.asarray(data['y4'], dtype=np.float32)
    assert y.shape == (7112, 4)
    val_all = np.flatnonzero(data['role'] == 'V')
    pooled = data['site'][val_all] != 'cpsc_supplemental'
    assert len(val_all) == 1764 and pooled.sum() == 1556
    position = np.full(7112, -1, dtype=np.int64); position[val_all] = np.arange(len(val_all))
    output = {'val_rows': np.asarray(data['rows'][val_all], dtype=np.int64), 'y_val': y[val_all],
              'sources': np.asarray(data['source'][val_all], dtype=str), 'pooled_3main_mask': pooled.astype(bool)}
    folds = []
    for f_idx, held in enumerate(h.inputs.HELD):
        tr, val, tgt = h.inputs.fold(data, held)
        assert not set(tr) & set(val) and not set(tr) & set(tgt) and not set(val) & set(tgt)
        output[f'nontarget_v_rows_fold{f_idx}'] = np.asarray(data['rows'][val], dtype=np.int64)
        folds.append((tr, val, tgt))
    assert len(folds) == 3 and np.array_equal(np.sort(np.concatenate([f[2] for f in folds])), val_all)
    assert set(np.unique(data['site'][val_all])) == {'ptb_xl', 'chapman_ningbo', 'cpsc_public', 'cpsc_supplemental'}
    feats = frozen_features(waves, masks)
    summary = {'arms': {}, 'top_ft_selection': {}}
    all_results = {}
    for arm_id, arm in enumerate(ARMS):
        assembled = np.full((len(val_all), 4), np.nan, dtype=np.float32)
        calibrated = np.full_like(assembled, np.nan)
        fold_info = []
        for f_idx, (tr, val, tgt) in enumerate(folds):
            if arm == ARMS[3]:
                left, right = all_results[ARMS[1]][f_idx], all_results[ARMS[2]][f_idx]
                chosen = choose_top(left[2]['nontarget_v_macro_AP'], right[2]['nontarget_v_macro_AP'])
                zv, zt, info = all_results[chosen][f_idx]
                info = dict(info, selected_subarm=chosen)
                summary['top_ft_selection'][str(f_idx)] = {'selected_subarm': chosen, 'nontarget_v_macro_AP': info['nontarget_v_macro_AP'], 'k2_macro_AP': left[2]['nontarget_v_macro_AP'], 'k4_macro_AP': right[2]['nontarget_v_macro_AP']}
            else:
                zv, zt, info = train_fold(arm, arm_id, f_idx, tr, val, tgt, y, waves, masks, feats)
            temp = calibrate(y[val], zv)
            pv, pt = probabilities(zv, temp), probabilities(zt, temp)
            output[f'{arm}_nontarget_v_logits_fold{f_idx}'] = zv
            output[f'{arm}_nontarget_v_probs_cal_fold{f_idx}'] = pv
            assembled[position[tgt]], calibrated[position[tgt]] = zt, pt
            info = dict(info, held=str(h.inputs.HELD[f_idx]), temperature=temp.tolist())
            fold_info.append(info)
            all_results.setdefault(arm, []).append((zv, zt, info))
        assert np.isfinite(assembled).all() and np.isfinite(calibrated).all()
        output[f'{arm}_logits_val'] = assembled
        output[f'{arm}_probs_cal_val'] = calibrated
        cohorts = {'pooled_3main': pooled}
        for site in np.unique(data['site'][val_all]):
            cohorts[str(site)] = data['site'][val_all] == site
        summary['arms'][arm] = {'folds': fold_info, 'cohorts': {name: dict(n=int(mask.sum()), **metrics(y[val_all][mask], calibrated[mask])) for name, mask in cohorts.items()}}
        np.savez_compressed(HERE / 'stage1_predictions.npz', **output)
        (HERE / 'stage1_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        print(f'COMPLETED {arm}', flush=True)


def unit_test_cpu():
    y = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [1, np.nan, 0, 1], [0, 1, 1, 0]], dtype=np.float32)
    z = np.array([[-2, 1, -1, 2], [2, -1, 1, -2], [1, 4, -2, 1], [-1, 2, 2, -1]], dtype=np.float32)
    t = calibrate(y, z)
    assert t.shape == (4,) and np.isfinite(t).all() and (t > 0).all()
    assert probabilities(z, t).shape == y.shape
    yt = torch.tensor(y); zt = torch.tensor(z, requires_grad=True)
    loss = masked_loss(zt, yt, torch.ones(4)); loss.backward()
    assert torch.isfinite(loss) and zt.grad[2, 1] == 0
    x = torch.ones(3, 12, 20); mask = torch.zeros(3, 20, dtype=torch.bool); mask[:, 14:] = True
    aug = augment(x, mask)
    assert (aug[:, :, 14:] == 0).all() and (aug[:, :, :14] != 0).all()
    assert choose_top(0.8, 0.7) == ARMS[1] and choose_top(0.7, 0.8) == ARMS[2]
    keys = {'val_rows', 'y_val', 'sources', 'pooled_3main_mask'}
    for f in range(3):
        keys.add(f'nontarget_v_rows_fold{f}')
        for arm in ARMS:
            keys.update((f'{arm}_nontarget_v_logits_fold{f}', f'{arm}_nontarget_v_probs_cal_fold{f}'))
    for arm in ARMS:
        keys.update((f'{arm}_logits_val', f'{arm}_probs_cal_val'))
    assert len(keys) == 47 and 'deepecg_ssl_top_ft_nontarget_v_logits_fold2' in keys
    print('CPU_UNIT_TEST_PASS calibration masked_BCE augmentation zero_padding selection npz_keys', flush=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--smoke-only', action='store_true')
    group.add_argument('--run-all', action='store_true')
    group.add_argument('--unit-test-cpu', action='store_true')
    args = parser.parse_args()
    if args.run_all:
        run_all()
    elif args.unit_test_cpu:
        unit_test_cpu()
    else:
        smoke()


if __name__ == '__main__':
    main()
