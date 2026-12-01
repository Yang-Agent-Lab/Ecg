"""Fixed-fold scalar controls and nonlinear baselines for d research.

Old B/B+a/B+d predictions and their existing comparisons are read-only inputs.
New features and T-derived tail thresholds never change the admitted cohort.
"""
import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from stable_association import _ols
from stable_evaluate import paired_bootstrap, score_metrics
from stable_protocol import SOURCES, load_data, load_fold
from stable_subsets import _thresholds, _transform


COLUMNS = ('d_airm', 'd_corr', 'd_logeuc', 'd_euclid_rel', 'amp_logtrace_var', 'd_q90', 'rr_rmssd')
NEW_SCALARS = COLUMNS[1:] + ('tail_fraction', 'd_airm_refined')
OLD_NAMES = {'LR_B': 'C0', 'LR_a': 'C1', 'LR_d_airm': 'C3'}
TAGS = {'PTB-XL': 'PTB', 'Chapman-Ningbo': 'CN', 'CPSC': 'CPSC'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))


def load_inputs(data_root, features_root):
    data = load_data(data_root)
    if data['admission_grade'] != 'SCIENCE_READY':
        raise ValueError('unchanged admitted three-source cohort required')
    root = Path(features_root)
    prov = json.loads((root / 'provenance.json').read_text())
    if prov.get('source_provenance_sha256') != sha(Path(data_root) / 'provenance.json'):
        raise ValueError('probe features refer to different base data')
    names = prov.get('columns', prov.get('feature_columns', prov.get('feature_names')))
    if tuple(names or ()) != COLUMNS:
        raise ValueError('feature column identity mismatch')
    for name, digest in prov.get('files_sha256', {}).items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts or sha(root / rel) != digest:
            raise ValueError('probe file digest mismatch: ' + name)
    needed = ('records.csv', 'features.npy', 'beat_offsets.npy', 'beat_residual.npy')
    if not all(name in prov.get('files_sha256', {}) for name in needed):
        raise ValueError('probe identity manifest is incomplete')
    records = pd.read_csv(root / 'records.csv', dtype={'record_id': str, 'patient_id': str})
    if len(records) != len(data['records']):
        raise ValueError('probe row count differs from admitted cohort')
    for column in ('row_index', 'source', 'record_id', 'cache_key', 'patient_group', 'pilot_index'):
        if not np.array_equal(records[column].astype(str), data['records'][column].astype(str)):
            raise ValueError('probe record order mismatch: ' + column)
    features = np.load(root / 'features.npy', mmap_mode='r', allow_pickle=False)
    offsets = np.load(root / 'beat_offsets.npy', allow_pickle=False)
    residual = np.load(root / 'beat_residual.npy', mmap_mode='r', allow_pickle=False)
    if features.shape != (len(records), len(COLUMNS)) or features.dtype != np.float64:
        raise ValueError('invalid scalar matrix shape or dtype')
    if offsets.dtype.kind not in 'iu' or offsets.shape != (len(records) + 1,) or offsets[0] != 0 or offsets[-1] != len(residual) or np.any(np.diff(offsets) < 3):
        raise ValueError('invalid ragged beat residual indexing')
    if not np.isfinite(residual).all() or np.any(residual < 0):
        raise ValueError('nonfinite or negative original residual')
    if not np.allclose(features[:, 0], data['transformed_geometry'][:, 28], rtol=1e-10, atol=1e-12, equal_nan=True):
        raise ValueError('original accepted d anchor changed')
    return data, features, offsets, residual, prov


def tail_feature(data, train, offsets, residual):
    y = np.asarray(data['labels'])[:, 0]
    observed = np.asarray(data['masks'])[:, 0].astype(bool)
    negative = train[observed[train] & (y[train] == 0)]
    if not len(negative):
        raise ValueError('no observed T-side PVC-negative reference')
    reference = [float(np.percentile(residual[offsets[i]:offsets[i + 1]], 95)) for i in negative]
    threshold = float(np.median(reference))
    values = np.asarray([np.mean(residual[offsets[i]:offsets[i + 1]] > threshold)
                         for i in range(len(y))], dtype=np.float64)
    return values, {'threshold': threshold, 'definition': 'median record q95 among observed T PVC-negative records',
                    'T_negative_records': len(negative), 'label_use': 'T only; predictive candidate, no ordinary T-association p'}


def predictions(indices, labels, masks, scores, records):
    return {'indices': np.asarray(indices), 'labels': labels[indices, None],
            'masks': masks[indices, None].astype(int), 'scores': np.asarray(scores)[:, None],
            'target_order': np.asarray(['PVC']),
            'record_keys': np.asarray(records.iloc[indices].cache_key.astype(str), dtype=str)}


def metrics(y, m, scores, ix, thresholds):
    keep = m[ix]
    return {rule: score_metrics(y[ix][keep], scores[keep], thresholds[rule],
                               thresholds['threshold_status'][rule], thresholds['threshold_reason'][rule])
            for rule in ('f1', 'spec95')}


def read_reused(old_stage, data, held, evaluation):
    root = Path(old_stage) / 'analysis' / ('E2_' + TAGS[held])
    result = json.loads((root / 'result.json').read_text())
    if result.get('status') != 'completed' or result.get('engineering_only') is not False or result.get('cohort_id') != data['cohort_id']:
        raise ValueError('expected accepted formal E2 source')
    models, preds = {}, {}
    for name, original in OLD_NAMES.items():
        source = root / (original + '_E.npz')
        with np.load(source, allow_pickle=False) as f:
            pred = {key: np.asarray(f[key]) for key in ('indices', 'labels', 'masks', 'scores', 'target_order')}
        if not np.array_equal(pred['indices'], evaluation) or not np.array_equal(pred['labels'][:, 0], np.asarray(data['labels'])[evaluation, 0]) or not np.array_equal(pred['masks'][:, 0], np.asarray(data['masks'])[evaluation, 0]):
            raise ValueError('old reference scores do not match current heldout rows')
        if not np.array_equal(pred['target_order'], np.asarray(['PVC'])):
            raise ValueError('old reference target mismatch')
        entry = result['subsets'][original]
        checked_metrics = metrics(np.asarray(data['labels'])[:, 0], np.asarray(data['masks'])[:, 0].astype(bool),
                                  pred['scores'][:, 0], evaluation, entry['thresholds'])
        if checked_metrics != entry['metrics']:
            raise ValueError('old reference metrics differ from current saved scores')
        models[name] = {'status': 'completed', 'reused': True, 'old_model': original,
                        'metrics': entry['metrics'], 'thresholds': entry['thresholds'],
                        'chosen_C': entry['chosen_C'], 'predictions_sha256': sha(source),
                        'source_result_sha256': sha(root / 'result.json'),
                        'source_prediction_path': str(source), 'metric_readback': 'PASS'}
        preds[name] = pred
    return models, preds, result


def fit_one(kind, name, x, data, fold, output, smoke):
    y = np.asarray(data['labels'])[:, 0]
    m = np.asarray(data['masks'])[:, 0].astype(bool)
    t, v, e = (np.asarray(fold[key], dtype=int) for key in ('train_indices', 'inner_val_indices', 'evaluation_indices'))
    tr, va = t[m[t]], v[m[v]]
    z, transform = _transform(np.asarray(x), t)
    entry = {'status': 'partial', 'reused': False, 'kind': kind, 'preprocessing': transform, 'candidates': []}
    if len(np.unique(y[tr])) != 2 or len(np.unique(y[va])) != 2:
        entry['failure'] = 'T_OR_V_NO_TWO_CLASS_SUPPORT'
        return entry, None
    grid = [(1.,)] if smoke and kind == 'lr' else [(c,) for c in (.1, 1., 10.)] if kind == 'lr' else [(.05, 15)] if smoke else [(rate, leaves) for rate in (.05, .1) for leaves in (15, 31)]
    best = None
    for config in grid:
        record = {'config': list(config)}
        try:
            model = LogisticRegression(C=config[0], penalty='l2', class_weight=None, max_iter=1000, random_state=42) if kind == 'lr' else HistGradientBoostingClassifier(learning_rate=config[0], max_leaf_nodes=config[1], max_iter=10 if smoke else 300, l2_regularization=1., early_stopping=False, random_state=42)
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                model.fit(z[tr], y[tr])
            pv = model.predict_proba(z[v])[:, 1]
            auc = float(roc_auc_score(y[va], pv[m[v]]))
            record.update(status='OK', V_auc=auc)
            if best is None or auc > best[0]:
                best = (auc, config, model, pv)
        except Exception as exc:
            record.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
        entry['candidates'].append(record)
    if best is None:
        entry['failure'] = 'ALL_CANDIDATES_FAILED'
        return entry, None
    _, config, model, pv = best
    thresholds = _thresholds(y[v], m[v], pv)
    pe = model.predict_proba(z[e])[:, 1]
    pred = predictions(e, y, m, pe, data['records'])
    np.savez_compressed(output / (name + '_E.npz'), **pred)
    np.savez_compressed(output / (name + '_V.npz'), **predictions(v, y, m, pv, data['records']))
    entry.update(status='completed' if all(item['status'] == 'OK' for item in entry['candidates']) else 'partial',
                 selected_config=list(config), V_auc=best[0], thresholds=thresholds,
                 metrics=metrics(y, m, pe, e, thresholds), V_metrics=metrics(y, m, pv, v, thresholds),
                 E_predictions_sha256=sha(output / (name + '_E.npz')))
    if kind == 'lr':
        entry.update(coef=model.coef_.tolist(), intercept=model.intercept_.tolist(), classes=model.classes_.tolist())
    else:
        import joblib
        joblib.dump(model, output / (name + '_model.joblib'))
        entry['model_sha256'] = sha(output / (name + '_model.joblib'))
    return entry, pred


def run(args):
    data, values, offsets, residual, provenance = load_inputs(args.data, args.features)
    fold = load_fold(data, args.fold)
    t, v, e = (np.asarray(fold[key], int) for key in ('train_indices', 'inner_val_indices', 'evaluation_indices'))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    base = np.concatenate((np.asarray(data['rr']), np.asarray(data['morphology'])), axis=1)
    sources = {name: np.asarray(values[:, index]) for index, name in enumerate(COLUMNS)}
    sources['tail_fraction'], tail_reference = tail_feature(data, t, offsets, residual)
    refined_path = Path(args.features) / 'd_airm_refined.npy'
    if not refined_path.is_file() or refined_path.name not in provenance.get('files_sha256', {}):
        raise ValueError('separate reviewed numerical-refinement vector required')
    refined = np.load(refined_path, allow_pickle=False)
    if refined.shape != (len(values),) or not np.isfinite(refined).all():
        raise ValueError('invalid numerical-refinement sensitivity vector')
    sources['d_airm_refined'] = refined
    models, preds, original = read_reused(args.old_stage, data, args.fold, e)
    if args.kind == 'lr':
        for scalar in NEW_SCALARS:
            name = 'LR_' + scalar
            models[name], pred = fit_one('lr', name, np.column_stack((base, sources[scalar])), data, fold, out, args.smoke)
            if pred is not None:
                preds[name] = pred
            print(json.dumps({'event': 'candidate_model_end', 'model': name, 'status': models[name]['status']}), flush=True)
        pair_keys = [(name, 'LR_B') for name in models if name != 'LR_B'] + [(name, 'LR_d_airm') for name in models if name not in ('LR_B', 'LR_d_airm')]
    else:
        models, preds = {}, {}
        for name, x in [('HGB_B', base), ('HGB_d_airm', np.column_stack((base, sources['d_airm'])))]:
            models[name], pred = fit_one('hgb', name, x, data, fold, out, args.smoke)
            if pred is not None:
                preds[name] = pred
            print(json.dumps({'event': 'candidate_model_end', 'model': name, 'status': models[name]['status']}), flush=True)
        pair_keys = [('HGB_d_airm', 'HGB_B')]
    origins = set(data['records'].iloc[e].patient_id_provenance.astype(str))
    unit = 'patient_group' if origins == {'manifest_patient_id'} else 'record_group' if origins == {'record_id_only'} else None
    if unit is None:
        raise ValueError('mixed or unknown heldout grouping')
    groups = data['records'].iloc[e].patient_group.astype(str).to_numpy()
    if unit == 'record_group' and len(np.unique(groups)) != len(groups):
        raise ValueError('record group duplicates')
    comparisons = {}
    for a, b in pair_keys:
        key = a + '-minus-' + b
        if a not in preds or b not in preds:
            comparisons[key] = {'status': 'NOT_EVALUABLE_MISSING_MODEL'}
            continue
        reused = {'LR_a': 'C1-C0', 'LR_d_airm': 'C3-C0'}.get(a) if b == 'LR_B' else None
        if reused:
            comparison = {**original['pairs'][reused], 'reused_formal_comparison': True}
        else:
            comparison = paired_bootstrap(preds[a], preds[b], groups, unit, seed=42,
                                          valid_replicates=20 if args.smoke else 2000,
                                          max_draws=200 if args.smoke else 20000)
        valid = comparison.get('targets', [])
        comparison.update(status='completed' if len(valid) == 1 and valid[0]['status'] == 'OK' and valid[0]['valid_draws'] >= (20 if args.smoke else 2000) else 'partial',
                          candidate=a, baseline=b)
        comparisons[key] = comparison
        dump(out / (key + '.json'), comparison)
        print(json.dumps({'event': 'pair_end', 'pair': key, 'status': comparison['status']}), flush=True)
    expected_models = 11 if args.kind == 'lr' else 2
    expected_fits = (8 if args.kind == 'lr' else 2) if args.smoke else 24 if args.kind == 'lr' else 8
    count = sum(len(x.get('candidates', [])) for x in models.values())
    complete = len(models) == expected_models and count == expected_fits and all(x['status'] == 'completed' for x in models.values()) and all(x['status'] == 'completed' for x in comparisons.values())
    result = {'status': 'completed' if complete else 'partial', 'kind': args.kind, 'held_source': args.fold,
              'engineering_only': args.smoke, 'cohort_id': data['cohort_id'],
              'features_provenance_sha256': sha(Path(args.features) / 'provenance.json'),
              'tail_reference': tail_reference, 'models': models, 'candidate_fit_count': count,
              'pairs': comparisons, 'group_unit': unit, 'script_sha256': sha(__file__),
              'scope': 'development exploration; no new external confirmation'}
    dump(out / 'result.json', result)
    return result


def association(args):
    data, values, _, _, _ = load_inputs(args.data, args.features)
    fold = load_fold(data, args.fold)
    t, e = np.asarray(fold['train_indices']), np.asarray(fold['evaluation_indices'])
    y = np.asarray(data['labels'])[:, 0]
    mask = np.asarray(data['masks'])[:, 0].astype(bool)
    hr = np.asarray(data['rr'])[:, 0]
    source = data['records'].source.to_numpy()
    group = data['records'].patient_group.to_numpy()
    candidates = {name: values[:, j] for j, name in enumerate(COLUMNS)}
    candidates['a'] = np.asarray(data['transformed_geometry'])[:, 0]
    rows = []
    for name, feature in candidates.items():
        train = t[mask[t] & np.isfinite(feature[t])]
        ev = e[mask[e] & np.isfinite(feature[e])]
        row = {'feature': name, 'T_A1': None, 'E_A1': None, 'failure': None}
        try:
            mean, sd = np.mean(feature[train]), np.std(feature[train])
            if not sd > 0:
                raise ValueError('constant T feature')
            row['T_A1'] = _ols((feature[train] - mean) / sd, y[train], hr[train], source[train], group[train], 'A1')
            row['E_A1'] = _ols((feature[ev] - mean) / sd, y[ev], hr[ev], source[ev], group[ev], 'A1')
            row.update(mean_T=float(mean), sd_T=float(sd))
        except Exception as exc:
            row['failure'] = type(exc).__name__ + ': ' + str(exc)
        rows.append(row)
    for key, field, method in [('T_A1', 'T_BH_q_family8', 'fdr_bh'), ('E_A1', 'E_Holm_p_family8', 'holm')]:
        adjusted = multipletests([r[key]['p'] if r[key] else 1. for r in rows], method=method)[1]
        for row, q in zip(rows, adjusted):
            row[field] = float(q) if row[key] else None
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    result = {'status': 'completed' if not any(r['failure'] for r in rows) else 'partial',
              'held_source': args.fold, 'cohort_id': data['cohort_id'], 'family_size': 8,
              'tail_fraction_association': 'not computed; supervised T-negative threshold, prediction exploration only',
              'rows': rows, 'engineering_only': args.smoke}
    dump(out / 'result.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--features', required=True)
    p.add_argument('--old-stage', required=True)
    p.add_argument('--fold', choices=SOURCES, required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--kind', choices=('lr', 'hgb', 'association'), required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--science-authorized', action='store_true')
    args = p.parse_args()
    if not args.smoke and not args.science_authorized:
        p.error('explicit approved d-study authorization required')
    result = association(args) if args.kind == 'association' else run(args)
    print(json.dumps({'event': 'd_probe_statistics_end', 'kind': args.kind, 'fold': args.fold,
                      'status': result['status'], 'engineering_only': args.smoke}), flush=True)
    raise SystemExit(0 if result['status'] == 'completed' else 2)


if __name__ == '__main__':
    main()
