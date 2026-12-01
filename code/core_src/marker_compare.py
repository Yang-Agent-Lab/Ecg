"""Paired, conditional bootstrap comparison of saved validation predictions.

Input directories contain result.json and validation_predictions.npz.  The latter
must contain aligned indices, labels, masks and 11-column scores.  An optional
records CSV supplies independently verified patient-group provenance for every row.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

TARGETS = (('PVC', 8), ('PAC', 7), ('AF', 1), ('RBBB', 9))
PAIRS = {('B4', 'B3'), ('N2', 'N1'), ('N3', 'N1'), ('N4', 'N2'),
         ('N4', 'N3'), ('N4', 'N5'), ('N6', 'N4')}
BOOTSTRAPS = 1000
SEED = 42


def _read(path):
    path = Path(path)
    result = json.loads((path / 'result.json').read_text())
    if result.get('status') == 'NOT_APPLICABLE_NO_MARKERS':
        return result, None
    with np.load(path / 'validation_predictions.npz', allow_pickle=False) as f:
        arrays = {k: np.array(f[k]) for k in ('indices', 'labels', 'masks', 'scores')}
    n = len(arrays['indices'])
    if arrays['indices'].ndim != 1 or len(np.unique(arrays['indices'])) != n:
        raise ValueError('indices must be one-dimensional and unique')
    if any(arrays[k].shape != (n, 11) for k in ('labels', 'masks', 'scores')):
        raise ValueError('labels, masks and scores must be N by 11')
    if not np.isin(arrays['labels'], [0, 1]).all() or not np.isin(arrays['masks'], [0, 1]).all():
        raise ValueError('labels and masks must be binary')
    for _, col in TARGETS:
        if not np.isfinite(arrays['scores'][arrays['masks'][:, col].astype(bool), col]).all():
            raise ValueError(f'observed target scores must be finite: {col}')
    return result, arrays


def _groups(indices, csv_path, fold_source):
    if csv_path is None:
        if fold_source == 'PTB-XL':
            raise ValueError('PTB-XL requires its cohort records CSV for patient-group bootstrap')
        return np.arange(len(indices)), {'unit': 'record', 'reason': 'patient groups not supplied'}
    path = Path(csv_path)
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    expected = {'row_index', 'source', 'patient_id', 'patient_group', 'patient_id_provenance'}
    if not rows or not expected.issubset(rows[0]):
        raise ValueError('records CSV lacks group identity or source fields')
    mapping = {}
    for row in rows:
        idx = row['row_index'].strip(); group = row['patient_group'].strip()
        source = row['source'].strip(); origin = row['patient_id_provenance'].strip(); patient = row['patient_id'].strip()
        if not idx or idx in mapping:
            raise ValueError('group CSV indices must be nonempty and unique')
        mapping[idx] = (group, source, origin, patient)
    if any(str(i) not in mapping for i in indices):
        raise ValueError('group CSV does not cover every prediction index')
    matched = [mapping[str(i)] for i in indices]
    if any(source != fold_source for _, source, _, _ in matched):
        raise ValueError('records do not match validation source')
    if fold_source != 'PTB-XL':
        if any(origin != 'record_id_only' for _, _, origin, _ in matched):
            raise ValueError('unknown grouping provenance for source')
        return np.arange(len(indices)), {'unit': 'record', 'reason': 'record_id_only', 'records_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    if any(origin != 'manifest_patient_id' or not patient or patient.lower() in {'unknown', 'nan', 'none', 'na'} or group != source + ':' + patient for group, source, origin, patient in matched):
        raise ValueError('PTB-XL requires verified manifest patient group for every row')
    groups = np.array([mapping[str(i)][0] for i in indices])
    return groups, {'unit': 'patient_group', 'patient_group_source': 'manifest_patient_id',
                    'records_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def compare(candidate_dir, baseline_dir, group_csv=None):
    candidate, a = _read(candidate_dir)
    baseline, b = _read(baseline_dir)
    pair = (candidate.get('method_id'), baseline.get('method_id'))
    if pair not in PAIRS:
        raise ValueError(f'comparison not approved: {pair}')
    source = candidate.get('fold_source')
    if not source or source != baseline.get('fold_source'):
        raise ValueError('both results must identify the same validation source')
    report = {'candidate': pair[0], 'baseline': pair[1], 'fold_source': source,
              'bootstrap_replicates': BOOTSTRAPS, 'seed': SEED,
              'interpretation': 'conditional on selected models; does not correct selection bias or replace new seeds'}
    if a is None or b is None:
        report['status'] = 'NOT_APPLICABLE_NO_MARKERS'
        return report
    for key in ('indices', 'labels', 'masks'):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f'{key} must match exactly, including order')
    no_marker_targets = set()
    if pair[0] == 'B4':
        if 'no_marker_targets' not in candidate:
            raise ValueError('B4 result must record no_marker_targets, even when empty')
        no_marker_targets = set(candidate['no_marker_targets'])
        if not no_marker_targets.issubset({name for name, _ in TARGETS}):
            raise ValueError('unknown no-marker target')
    groups, group_info = _groups(a['indices'], group_csv, source)
    if not len(groups): raise ValueError('empty predictions')
    _, group_index = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(group_index == i) for i in range(group_index.max() + 1)]
    if not members: raise ValueError('empty predictions')
    report.update(group_info)
    report['candidate_predictions_sha256'] = hashlib.sha256((Path(candidate_dir)/'validation_predictions.npz').read_bytes()).hexdigest()
    report['baseline_predictions_sha256'] = hashlib.sha256((Path(baseline_dir)/'validation_predictions.npz').read_bytes()).hexdigest()
    report['n_records'] = len(groups); report['n_sampling_units'] = len(members)
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))]) for _ in range(BOOTSTRAPS)]
    results = []
    for name, col in TARGETS:
        valid = a['masks'][:, col].astype(bool)
        y = a['labels'][valid, col]
        row = {'target': name, 'target_index': col, 'n_observed': int(valid.sum()),
               'n_positive': int(y.sum())}
        if name in no_marker_targets:
            row.update(status='NOT_APPLICABLE_NO_MARKERS', delta_auroc=None, delta_ap=None)
            results.append(row); continue
        if len(np.unique(y)) != 2:
            row.update(status='NOT_EVALUABLE_SUPPORT', delta_auroc=None, delta_ap=None)
            results.append(row); continue
        def differences(idx):
            use = idx[valid[idx]]
            yy = a['labels'][use, col]
            if len(np.unique(yy)) != 2: return None
            return (roc_auc_score(yy, a['scores'][use, col]) - roc_auc_score(yy, b['scores'][use, col]),
                    average_precision_score(yy, a['scores'][use, col]) - average_precision_score(yy, b['scores'][use, col]))
        point = differences(np.arange(len(groups)))
        values = [v for idx in draws if (v := differences(idx)) is not None]
        row['status'] = 'OK' if values else 'NOT_EVALUABLE_BOOTSTRAP'
        row['valid_bootstrap_replicates'] = len(values)
        row['invalid_bootstrap_replicates'] = BOOTSTRAPS - len(values)
        for j, metric in enumerate(('delta_auroc', 'delta_ap')):
            row[metric] = {'estimate': float(point[j]),
                           'ci95_percentile': np.percentile(np.asarray(values)[:, j], [2.5, 97.5]).tolist() if values else None}
        results.append(row)
    report['status'] = 'completed'
    report['targets'] = results
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate_dir'); parser.add_argument('baseline_dir')
    parser.add_argument('--records-csv', help='records.csv belonging to the prediction cohort; required for PTB-XL')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = compare(args.candidate_dir, args.baseline_dir, args.records_csv)
    output = Path(args.output)
    with output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(output)


if __name__ == '__main__':
    main()
