"""Approved LR and MiniRocket baselines on an already prepared pilot."""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

import config as C
from explore_protocol import evaluate_scores, fold_features, load_fold, load_pilot
from pipeline import MultiLabelLR
from s10_minirocket import ALPHAS, make_minirocket, transform


def ridge_dual_path(z, y, alphas=ALPHAS):
    """Exact ridge path using the sample-space eigendecomposition."""
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y, dtype=np.float64)
    values, vectors = np.linalg.eigh(z @ z.T)
    if values.min() < -1e-7 * max(1., values.max()):
        raise ValueError('indefinite ridge Gram matrix')
    values = np.maximum(values, 0.)
    projection = vectors.T @ y
    return {float(a): z.T @ (vectors @ (projection / (values + a))) for a in alphas}


def run_baseline_task(method_id, pilot_path, fold_source, output_dir, seed=42, n_jobs=1, smoke=False):
    if method_id not in ('M01', 'M02', 'M05') or seed != 42:
        raise ValueError('unknown baseline or seed')
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    pilot = load_pilot(pilot_path); fold = load_fold(pilot, fold_source)
    tr, va = fold['train'], fold['val']
    y, masks = np.asarray(pilot['labels']), np.asarray(pilot['masks'])
    eligible = [C.CLASSES.index(c) if isinstance(c, str) else int(c) for c in fold['eligible_classes']]
    feature_start = time.perf_counter()
    if method_id in ('M01', 'M02'):
        feats = fold_features(pilot, fold, 'none' if method_id == 'M01' else 'train_rc')
        ztr, zva = feats['g'][tr], feats['g'][va]
        feature_seconds = time.perf_counter() - feature_start
        fit_start = time.perf_counter()
        clf = MultiLabelLR().fit(ztr, y[tr], masks[tr], zva, y[va], masks[va])
        score = clf.predict_proba(zva); thresholds = clf.thresholds
        if not np.isfinite(score[:, eligible]).all():
            raise ValueError('nonfinite predictions on frozen support')
        # MultiLabelLR represents classes without a model as NaN. They are
        # outside the frozen evaluation support and are not scored.
        unscored = sorted(set(range(C.N_CLASSES)) - set(eligible))
        score[:, unscored] = 0.
        fit_seconds = time.perf_counter() - fit_start
        extra = {'C_grid': [0.1, 1.0]}
    else:
        rocket, lib = make_minirocket(seed, n_jobs, n_kernels=10000)
        x = pilot['signals']
        rocket.fit(np.asarray(x[tr], dtype=np.float64))
        ztr, zva = transform(rocket, x[tr]), transform(rocket, x[va])
        feature_seconds = time.perf_counter() - feature_start
        fit_start = time.perf_counter()
        mean, sd = ztr.mean(0), ztr.std(0) + 1e-6
        ztr, zva = (ztr - mean) / sd, (zva - mean) / sd
        score = np.full((len(va), C.N_CLASSES), np.nan); thresholds = np.zeros(C.N_CLASSES)
        distinct_masks = {np.asarray(masks[tr, c], dtype=bool).tobytes() for c in eligible}
        # Process each class sequentially; no simultaneous 10k-dimensional decompositions.
        for c in eligible:
            mt = np.asarray(masks[tr, c], dtype=bool); mv = np.asarray(masks[va, c], dtype=bool)
            yt, yv = y[tr, c][mt], y[va, c][mv]
            if len(np.unique(yt)) != 2 or len(np.unique(yv)) != 2:
                raise ValueError('frozen class support invalid')
            center = yt.mean(); path = ridge_dual_path(ztr[mt], yt - center)
            alpha = max(path, key=lambda a: roc_auc_score(yv, zva[mv] @ path[a]))
            score[:, c] = zva @ path[alpha] + center
            grid = np.quantile(score[mv, c], np.linspace(.05, .95, 19))
            thresholds[c] = grid[np.argmax([f1_score(yv, score[mv, c] >= t, zero_division=0) for t in grid])]
        # Explicitly mark classes outside frozen support as unscored, without
        # masking nonfinite values on any evaluated class.
        unscored = sorted(set(range(C.N_CLASSES)) - set(eligible))
        score[:, unscored] = 0.
        fit_seconds = time.perf_counter() - fit_start
        extra = {'library': lib, 'kernels': 10000, 'alphas': ALPHAS.tolist(),
                 'distinct_training_masks': len(distinct_masks)}
    metrics = evaluate_scores(score, y[va], masks[va], eligible, thresholds)
    np.savez_compressed(out/'validation_predictions.npz', scores=score, indices=va, thresholds=thresholds)
    result = {'method_id': method_id, 'fold_source': fold_source, 'seed': seed,
              'eligible_classes': eligible, 'feature_seconds': feature_seconds,
              'fit_selection_seconds': fit_seconds, 'total_seconds': time.perf_counter()-started,
              'metrics': metrics, 'extra': extra, 'status': 'completed', 'smoke': smoke}
    (out/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
