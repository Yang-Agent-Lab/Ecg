"""Neural training for the approved four-target development experiment."""
import json
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from explore_protocol import evaluate_scores
from marker_models import MarkerModel
from s05_deep_baseline import masked_bce

TARGETS = [8, 7, 1, 9]
TARGET_NAMES = ['PVC', 'PAC', 'AF', 'RBBB']


def _fit_extra(values, indices):
    fit = np.asarray(values[indices], dtype=np.float64)
    finite = np.isfinite(fit)
    count = finite.sum(axis=0)
    if np.any(count == 0):
        raise ValueError('feature has no finite fit observations')
    fill = np.where(finite, fit, 0).sum(axis=0) / count
    fit = np.where(finite, fit, fill)
    mean = fit.mean(axis=0)
    std = fit.std(axis=0)
    std[std == 0] = 1
    return fill, mean, std


def train_marker_neural_task(method_id, data_path, fold_source, output_dir, device, epochs=40, patience=8, seed=42, batch_size=128, lr=1e-3, smoke=False):
    started = time.perf_counter()
    from marker_protocol import load_data, load_fold
    if method_id not in {f'N{i}' for i in range(1, 7)}:
        raise ValueError('unknown method')
    if not smoke and (epochs != 40 or patience != 8 or seed != 42 or batch_size != 128 or lr != 1e-3):
        raise ValueError('formal settings are fixed')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if str(device).startswith('cuda'): torch.cuda.manual_seed_all(seed)
    data = load_data(data_path)
    provenance_path = Path(data_path).resolve() / 'provenance.json'
    provenance = {'valid_length_rule': data['provenance']['valid_length_rule'],
                  'label_provenance': data['provenance']['labels'],
                  'provenance_path': str(provenance_path),
                  'provenance_sha256': hashlib.sha256(provenance_path.read_bytes()).hexdigest()}
    fold = load_fold(data, fold_source, require_markers=method_id == 'N6')
    tr = np.asarray(fold['fit_indices'], dtype=int)
    va = np.asarray(fold['val_indices'], dtype=int)
    ref = np.asarray(fold['reference_indices'], dtype=int)
    if not len(tr) or not len(va) or np.intersect1d(tr, va).size or np.intersect1d(tr, ref).size or np.intersect1d(va, ref).size:
        raise ValueError('invalid fit, reference, validation partition')
    labels, masks, signals = data['labels'], data['masks'], data['signals']
    for c in TARGETS:
        observed = np.asarray(masks[va, c], dtype=bool)
        if len(np.unique(np.asarray(labels[va, c])[observed])) != 2:
            raise ValueError(f'fixed target {c} lacks validation support')
    marker_cols = []
    if method_id == 'N6':
        marker_cols = fold['selected_markers']['union']
        if not marker_cols:
            result = {'method_id': method_id, 'fold_source': fold_source, 'status': 'NOT_APPLICABLE_NO_MARKERS', 'wall_seconds': time.perf_counter()-started, **provenance}
            (out/'result.json').write_text(json.dumps(result, indent=2))
            print(json.dumps({'event': 'complete', 'method': method_id, 'fold': fold_source, 'status': result['status'], 'result_path': str(out/'result.json')}), flush=True)
            return result
        if len(marker_cols) > 12: raise ValueError('marker union exceeds 12')
    extra = []
    if method_id in ('N3', 'N4', 'N5', 'N6'): extra.append(np.asarray(data['rr']))
    if method_id == 'N6': extra.append(np.asarray(fold['candidate_features'])[:, marker_cols])
    extras = np.concatenate(extra, axis=1) if extra else None
    stats = _fit_extra(extras, tr) if extras is not None else None
    total = np.zeros(12); squares = np.zeros(12); count = 0
    for start in range(0, len(tr), batch_size):
        idx = tr[start:start+batch_size]
        x = np.asarray(signals[idx], dtype=np.float64)
        valid = np.asarray(data['valid_samples'][idx], dtype=bool)[:, None, :]
        total += (x * valid).sum((0, 2)); squares += (x*x*valid).sum((0, 2)); count += int(valid.sum())
    if not count: raise ValueError('no valid fit samples')
    mean_np = total/count
    std_np = np.sqrt(np.maximum(squares/count - mean_np**2, 0)) + 1e-6
    mean = torch.tensor(mean_np, dtype=torch.float32, device=device)[None, :, None]
    std = torch.tensor(std_np, dtype=torch.float32, device=device)[None, :, None]
    model = MarkerModel(method_id, len(marker_cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    def batch(idx):
        d = {k: torch.as_tensor(np.array(data[k][idx], copy=True), device=device) for k in ('valid_samples', 'window_masks')}
        d['x'] = (torch.as_tensor(np.array(signals[idx], dtype=np.float32, copy=True), device=device) - mean)/std
        if extras is not None:
            fill, center, scale = stats
            z = np.asarray(extras[idx], dtype=np.float64)
            z = (np.where(np.isfinite(z), z, fill) - center)/scale
            z = torch.tensor(z, dtype=torch.float32, device=device)
            d['rr'] = z[:, :7]
            if method_id == 'N6': d['marker'] = z[:, 7:]
        return d
    def predict():
        model.eval(); predictions = []
        with torch.no_grad():
            for start in range(0, len(va), batch_size):
                predictions.append(torch.sigmoid(model(batch(va[start:start+batch_size]))).cpu().numpy())
        result = np.concatenate(predictions)
        if not np.isfinite(result).all(): raise ValueError('nonfinite prediction')
        return result
    setup_seconds = time.perf_counter()-started
    best = -float('inf'); stale = 0; curve = []; fit_seconds = val_seconds = 0.
    print(json.dumps({'event': 'train_start', 'method': method_id, 'fold': fold_source, 'device': str(device), 'fit': len(tr), 'val': len(va), 'nmarkers': len(marker_cols)}), flush=True)
    for epoch in range(epochs):
        model.train(); t = time.perf_counter(); losses = []; order = rng.permutation(tr)
        for start in range(0, len(tr), batch_size):
            idx = order[start:start+batch_size]
            y = torch.as_tensor(np.array(labels[idx], dtype=np.float32, copy=True), device=device)
            m = torch.as_tensor(np.array(masks[idx], dtype=np.float32, copy=True), device=device)
            if m.sum() == 0: raise ValueError('batch has no observed labels')
            loss = masked_bce(model(batch(idx)), y, m)
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise ValueError('nonfinite gradient')
            optimizer.step(); losses.append(float(loss.detach().cpu()))
        fit_seconds += time.perf_counter()-t; t = time.perf_counter(); pred = predict()
        auc = []
        for c in TARGETS:
            observed = np.asarray(masks[va, c], dtype=bool)
            auc.append(roc_auc_score(np.asarray(labels[va, c])[observed], pred[observed, c]))
        score = float(np.mean(auc)); val_seconds += time.perf_counter()-t
        curve.append({'epoch': epoch+1, 'loss': float(np.mean(losses)), 'selection_macro_auroc': score})
        should_stop = False
        if score > best:
            best = score; stale = 0
            torch.save({'state_dict': model.state_dict(), 'mean': mean.cpu(), 'std': std.cpu(), 'method_id': method_id, 'marker_cols': marker_cols, 'extra_stats': stats}, out/'best.pt')
        else:
            stale += 1
            should_stop = stale >= patience
        print(json.dumps({'event': 'epoch_end', 'method': method_id, 'fold': fold_source, 'epoch': epoch+1, 'loss': curve[-1]['loss'], 'lr': float(optimizer.param_groups[0]['lr']), 'macro_auroc': score, 'best': best, 'stale': stale, 'elapsed': time.perf_counter()-started}), flush=True)
        if should_stop: break
    checkpoint = torch.load(out/'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    t = time.perf_counter(); pred = predict(); inference_seconds = time.perf_counter()-t
    thresholds = np.full(11, .5)
    for c in TARGETS:
        observed = np.asarray(masks[va, c], dtype=bool); y = np.asarray(labels[va, c])[observed]
        grid = np.linspace(.05, .95, 19)
        thresholds[c] = grid[np.argmax([f1_score(y, pred[observed, c] >= threshold, zero_division=0) for threshold in grid])]
    metrics = evaluate_scores(pred, np.asarray(labels[va]), np.asarray(masks[va]), TARGETS, thresholds)
    for row, c in zip(metrics['per_class'], TARGETS):
        observed = np.asarray(masks[va, c], dtype=bool)
        y = np.asarray(labels[va, c])[observed]
        predicted = pred[observed, c] >= thresholds[c]
        row['sensitivity'] = row['recall']
        row['specificity'] = float(np.mean(~predicted[y == 0]))
    np.savez_compressed(out/'validation_predictions.npz', scores=pred, labels=np.asarray(labels[va]), masks=np.asarray(masks[va]), indices=va, thresholds=thresholds)
    result = {'method_id': method_id, 'fold_source': fold_source, 'targets': TARGET_NAMES, 'target_indices': TARGETS, 'marker_cols': marker_cols, 'device': str(device), 'seed': seed, 'smoke': smoke, 'curve': curve, 'metrics': metrics, 'setup_seconds': setup_seconds, 'fit_seconds': fit_seconds, 'validation_seconds': val_seconds, 'inference_seconds': inference_seconds, 'wall_seconds': time.perf_counter()-started, 'exit': 'completed', **provenance}
    (out/'result.json').write_text(json.dumps(result, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x), allow_nan=False))
    print(json.dumps({'event': 'complete', 'method': method_id, 'fold': fold_source, 'status': result['exit'], 'result_path': str(out/'result.json')}), flush=True)
    return result
