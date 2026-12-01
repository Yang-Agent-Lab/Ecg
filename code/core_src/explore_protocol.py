"""Bounded evaluation for the approved development folds.

Data preparation and geometric feature interfaces are not yet implemented.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

import config as C


def load_pilot(path):
    """Load a complete prepared pilot. Never invent missing files or masks."""
    path = Path(path)
    shapes = {'signals': (12, 1000), 'labels': (11,), 'masks': (11,),
              'valid_samples': (1000,), 'covs': (4, 8, 8), 'rr': (7,),
              'quality': (3,), 'window_masks': (4, 1000),
              'beat_covs': (40, 3, 8, 8), 'beat_mask': (40,),
              'beat_band_mask': (40, 3)}
    data = {k: np.load(path / (k + '.npy'), mmap_mode='r') for k in shapes}
    data['records'] = pd.read_csv(path / 'records.csv', dtype={'record_id': str, 'patient_id': str})
    data['splits'] = json.loads((path / 'split_manifest.json').read_text())
    data['provenance'] = json.loads((path / 'provenance.json').read_text())
    n = len(data['records'])
    for key, shape in shapes.items():
        if data[key].shape != (n,) + shape:
            raise ValueError(f'{key}: unexpected shape {data[key].shape}')
    if data['records']['source'].isin(['Georgia']).any():
        raise ValueError('Georgia is excluded')
    if not np.array_equal(data['records']['row_index'].to_numpy(), np.arange(n)):
        raise ValueError('records are not aligned with arrays')
    return data


def load_fold(pilot, fold_source):
    """Read and validate an already frozen leave-one-source-out split."""
    allowed = {'PTB-XL', 'Chapman-Ningbo', 'CPSC'}
    if fold_source not in allowed:
        raise ValueError('unknown development source')
    entry = pilot['splits'][fold_source]
    tr = np.asarray(entry['train_indices'], dtype=int)
    va = np.asarray(entry['val_indices'], dtype=int)
    n = len(pilot['records']); sources = np.asarray(pilot['records']['source'])
    if (not len(tr) or not len(va) or len(np.unique(tr)) != len(tr)
            or len(np.unique(va)) != len(va) or np.intersect1d(tr, va).size
            or np.any(tr < 0) or np.any(va < 0) or np.any(tr >= n) or np.any(va >= n)
            or not np.all(sources[va] == fold_source)
            or np.any(sources[tr] == fold_source)
            or not set(sources).issubset(allowed)):
        raise ValueError('invalid frozen split')
    eligible = entry['eligible_classes']
    if not eligible:
        raise ValueError('empty frozen support')
    return {'train': tr, 'val': va, 'eligible_classes': eligible, 'source': fold_source}


def fold_features(pilot, fold, variant='none'):
    """Map geometries using training-only references; impute RR from training."""
    import riemann as R
    from pipeline import Aligner, tangent_features

    if variant not in ('none', 'train_rc'):
        raise ValueError('unsupported alignment')
    tr, va = fold['train'], fold['val']
    sources = np.asarray(pilot['records']['source'])
    covs = np.asarray(pilot['covs'])
    if not np.isfinite(covs).all():
        raise ValueError('nonfinite geometry')
    aligner = Aligner(variant, seed=42).fit(covs[tr], sources[tr])
    g = np.empty((len(covs), 144), dtype=np.float32)
    g[tr] = tangent_features(aligner.transform_train(covs[tr], sources[tr]), aligner.refs(8), 'whole+bands')
    g[va] = tangent_features(aligner.transform_test(covs[va]), aligner.refs(8), 'whole+bands')
    # Every output row must belong to exactly one side of the fold.
    if len(tr) + len(va) != len(covs):
        raise ValueError('fold does not cover pilot')
    band_mask = np.asarray(pilot['beat_band_mask'], dtype=bool)
    beat_mask = np.asarray(pilot['beat_mask'], dtype=bool)
    if np.any(band_mask & ~beat_mask[:, :, None]):
        raise ValueError('beat band marked valid for invalid beat')
    bc = pilot['beat_covs']; beat = np.zeros((len(covs), 40, 108), dtype=np.float32)
    for band in range(3):
        # First average each record, then average records: every record has equal weight.
        per_record = []
        for i in tr:
            sel = band_mask[i, :, band]
            if sel.any():
                per_record.append(R.mean_riemann(np.asarray(bc[i, sel, band])))
        if not per_record:
            raise ValueError(f'no training beats in band {band}')
        ref = R.mean_riemann(np.asarray(per_record))
        for i in np.concatenate((tr, va)):
            sel = band_mask[i, :, band]
            if sel.any():
                beat[i, sel, band*36:(band+1)*36] = R.tangent_space(np.asarray(bc[i, sel, band]), ref)
    means = np.zeros((len(covs), 108), dtype=np.float32)
    stds = np.zeros_like(means)
    for i in range(len(covs)):
        for band in range(3):
            sel = band_mask[i, :, band]; sl = slice(band*36, (band+1)*36)
            if sel.any():
                means[i, sl] = beat[i, sel, sl].mean(axis=0)
                stds[i, sl] = beat[i, sel, sl].std(axis=0)
    rr = np.asarray(pilot['rr'], dtype=np.float64).copy()
    # First six fields may be unavailable; final field is the missing indicator.
    for c in range(6):
        observed = np.isfinite(rr[tr, c])
        if not observed.any():
            raise ValueError(f'no training RR support for field {c}')
        mean = rr[tr, c][observed].mean()
        rr[~np.isfinite(rr[:, c]), c] = mean
        sd = rr[tr, c].std()
        rr[:, c] = (rr[:, c] - mean) / (sd if sd > 0 else 1.)
    if not np.isfinite(rr).all():
        raise ValueError('invalid RR indicator')
    result = {'g': g, 'whole': g[:, :36], 'rr': rr.astype(np.float32),
              'quality': np.asarray(pilot['quality'], dtype=np.float32), 'beat': beat,
              'beat_mask': beat_mask, 'beat_band_mask': band_mask,
              'beat_stats': np.concatenate((g[:, :36], means, stds), axis=1)}
    if any(not np.isfinite(x).all() for x in result.values()):
        raise ValueError('nonfinite output feature')
    return result


def evaluate_scores(scores, labels, masks, eligible_classes, thresholds):
    """Evaluate exactly the frozen support; fail on missing or invalid scores.

    AP is sklearn's non-interpolated average precision. The caller must freeze
    support before fitting; this function never derives or shrinks it.
    """
    scores, labels, masks = map(np.asarray, (scores, labels, masks))
    thresholds = np.asarray(thresholds, dtype=float)
    if scores.ndim != 2 or scores.shape != labels.shape or scores.shape != masks.shape:
        raise ValueError("scores, labels, masks must have identical 2-D shapes")
    if scores.shape[1] != C.N_CLASSES or thresholds.shape != (C.N_CLASSES,):
        raise ValueError("class count or thresholds mismatch")
    if not np.isfinite(scores).all() or not np.isfinite(thresholds).all():
        raise ValueError("non-finite prediction or threshold")
    if not np.isin(labels, [0, 1]).all() or not np.isin(masks, [0, 1]).all():
        raise ValueError("labels and masks must be binary")
    indices = []
    for cls in eligible_classes:
        if isinstance(cls, str):
            if cls not in C.CLASSES:
                raise ValueError(f"unknown class: {cls}")
            idx = C.CLASSES.index(cls)
        elif isinstance(cls, (int, np.integer)) and not isinstance(cls, (bool, np.bool_)):
            idx = int(cls)
        else:
            raise ValueError(f"invalid class: {cls!r}")
        if idx < 0 or idx >= C.N_CLASSES or idx in indices:
            raise ValueError(f"invalid or duplicate class: {cls!r}")
        indices.append(idx)
    if not indices:
        raise ValueError("empty frozen support")
    rows = []
    for c in indices:
        use = masks[:, c] == 1
        y, p = labels[use, c], scores[use, c]
        if not len(y) or len(np.unique(y)) != 2:
            raise ValueError(f"frozen support lacks positive and negative cases: {C.CLASSES[c]}")
        pred = p >= thresholds[c]
        rows.append(dict(cls=C.CLASSES[c], n=int(len(y)), n_pos=int(y.sum()),
                         auroc=float(roc_auc_score(y, p)),
                         ap=float(average_precision_score(y, p)),
                         f1=float(f1_score(y, pred, zero_division=0)),
                         precision=float(precision_score(y, pred, zero_division=0)),
                         recall=float(recall_score(y, pred, zero_division=0))))
    metrics = ("auroc", "ap", "f1", "precision", "recall")
    return {"per_class": rows, "macro": {k: float(np.mean([r[k] for r in rows])) for k in metrics},
            "n_classes": len(rows), "score_role": "development_selection"}
