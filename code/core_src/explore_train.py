"""Approved neural exploration entry point; validation scores are selection scores."""
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
import config as C
from explore_models import make_model
from s05_deep_baseline import coral_loss, masked_bce


def _permutation(mask, record, seed):
    valid = np.flatnonzero(mask)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(record)]))
    return np.concatenate((rng.permutation(valid), np.flatnonzero(~mask)))


def train_neural_task(method_id, pilot_path, fold_source, output_dir, device, epochs=40, patience=8, seed=42, batch_size=128, lr=1e-3, smoke=False):
    from explore_protocol import load_pilot, load_fold, fold_features, evaluate_scores
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=False)
    if (epochs != 40 or batch_size != 128) and not smoke:
        raise ValueError('reduced epoch/batch is permitted only for explicitly marked smoke')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.startswith('cuda'): torch.cuda.manual_seed_all(seed)
    pilot = load_pilot(pilot_path); fold = load_fold(pilot, fold_source)
    tr, va = np.asarray(fold['train'], dtype=int), np.asarray(fold['val'], dtype=int)
    eligible = [C.CLASSES.index(c) if isinstance(c, str) else int(c) for c in fold['eligible_classes']]
    feats = fold_features(pilot, fold, variant='train_rc' if method_id == 'M04' else 'none')
    signals, labels, masks = pilot['signals'], pilot['labels'], pilot['masks']
    records = pilot['records']; sources = np.asarray(records['source'])
    if 'Georgia' in sources or not len(tr) or not len(va): raise ValueError('invalid pilot or empty split')
    # Fit per-lead statistics on valid training frames only, accumulated in bounded batches.
    total = np.zeros(12); squares = np.zeros(12); count = 0
    for start in range(0, len(tr), batch_size):
        idx = tr[start:start + batch_size]; x = np.asarray(signals[idx], dtype=np.float64)
        valid = np.asarray(pilot['valid_samples'][idx], dtype=bool)[:, None, :]
        total += (x * valid).sum((0, 2)); squares += (x*x*valid).sum((0, 2)); count += int(valid.sum())
    if count == 0: raise ValueError('no valid training frames')
    mean = total / count; std = np.sqrt(np.maximum(squares / count - mean**2, 0)) + 1e-6
    mean = torch.tensor(mean, dtype=torch.float32, device=device)[None, :, None]
    std = torch.tensor(std, dtype=torch.float32, device=device)[None, :, None]
    model = make_model(method_id).to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed); source_ids = {s: i for i, s in enumerate(sorted(set(sources[tr])))}
    def batch(idx):
        d = {k: torch.as_tensor(np.array(feats[k][idx], copy=True), device=device) for k in ('g','rr','quality','beat','beat_mask','beat_band_mask','whole','beat_stats')}
        for k in ('window_masks', 'valid_samples'): d[k] = torch.as_tensor(np.array(pilot[k][idx], copy=True), device=device)
        d['x'] = (torch.as_tensor(np.array(signals[idx], dtype=np.float32, copy=True), device=device) - mean) / std
        if method_id == 'M12':
            order = np.stack([_permutation(np.asarray(feats['beat_mask'][i], dtype=bool), i, seed) for i in idx])
            order = torch.as_tensor(order, device=device)
            for k in ('beat', 'beat_band_mask'):
                d[k] = torch.gather(d[k], 1, order.unsqueeze(-1).expand(-1, -1, d[k].shape[-1]))
            d['beat_mask'] = torch.gather(d['beat_mask'], 1, order)
        return d
    def predict():
        model.eval(); pred = []
        with torch.no_grad():
            for start in range(0, len(va), batch_size):
                pred.append(torch.sigmoid(model(batch(va[start:start+batch_size]))).cpu().numpy())
        pred = np.concatenate(pred)
        if not np.isfinite(pred).all(): raise ValueError('nonfinite prediction')
        return pred
    best = -float('inf'); stale = 0; curve = []; train_seconds = val_seconds = 0.
    for ep in range(epochs):
        model.train(); t = time.perf_counter(); losses = []
        for start in range(0, len(tr), batch_size):
            if start == 0: order = rng.permutation(tr)
            idx = order[start:start+batch_size]; d = batch(idx)
            y = torch.as_tensor(np.array(labels[idx], dtype=np.float32, copy=True), device=device)
            m = torch.as_tensor(np.array(masks[idx], dtype=np.float32, copy=True), device=device)
            if m.sum() == 0: raise ValueError('batch has no observed labels')
            if method_id == 'M07':
                logits, h = model(d, return_feat=True); domains = torch.tensor([source_ids[s] for s in sources[idx]], device=device)
                loss = masked_bce(logits, y, m) + coral_loss(h, domains)
            else: loss = masked_bce(model(d), y, m)
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise ValueError('nonfinite gradient')
            optimizer.step(); losses.append(float(loss.detach().cpu()))
        train_seconds += time.perf_counter() - t; t = time.perf_counter(); pred = predict()
        from sklearn.metrics import roc_auc_score
        aucs = [roc_auc_score(np.asarray(labels[va])[:, c][np.asarray(masks[va])[:, c].astype(bool)], pred[:, c][np.asarray(masks[va])[:, c].astype(bool)]) for c in eligible]
        score = float(np.mean(aucs))
        if not np.isfinite(score): raise ValueError('nonfinite selection score')
        val_seconds += time.perf_counter() - t; curve.append({'epoch': ep+1, 'loss': float(np.mean(losses)), 'selection_macro_auroc': score})
        print(json.dumps({'event': 'epoch_end', **curve[-1], 'lr': float(optimizer.param_groups[0]['lr'])}), flush=True)
        if score > best:
            best = score; stale = 0
            torch.save({'state_dict': model.state_dict(), 'mean': mean.cpu(), 'std': std.cpu(), 'method_id': method_id, 'seed': seed}, out/'best.pt')
        else:
            stale += 1
            if stale >= patience: break
    checkpoint = torch.load(out/'best.pt', map_location=device, weights_only=True); model.load_state_dict(checkpoint['state_dict'])
    t = time.perf_counter(); pred = predict(); inference_seconds = time.perf_counter()-t
    thresholds = np.full(labels.shape[1], .5)
    for c in eligible:
        valid = np.asarray(masks[va, c]).astype(bool); y = np.asarray(labels[va, c])[valid]
        grid = np.linspace(.05,.95,19); thresholds[c] = grid[np.argmax([f1_score(y, pred[valid,c] >= v, zero_division=0) for v in grid])]
    metrics = evaluate_scores(pred, np.asarray(labels[va]), np.asarray(masks[va]), eligible, thresholds)
    np.savez_compressed(out/'validation_predictions.npz', scores=pred, indices=va, thresholds=thresholds)
    info = {'method_id':method_id,'pilot_path':str(pilot_path),'fold_source':fold_source,'device':device,'epochs':epochs,'patience':patience,'seed':seed,'batch_size':batch_size,'lr':lr,'smoke':smoke,'selection_scores':True,'eligible_classes':list(eligible),'parameters':sum(p.numel() for p in model.parameters()),'head_parameters':sum(p.numel() for n,p in model.named_parameters() if 'head' in n or 'delta' in n or 'gate' in n),'train_seconds':train_seconds,'validation_seconds':val_seconds,'inference_seconds':inference_seconds,'curve':curve,'metrics':metrics,'exit':'completed'}
    (out/'result.json').write_text(json.dumps(info, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x), allow_nan=False))
    return info
