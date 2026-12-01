"""Label-blind technical probes and annotation-based INCART crop checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, x):
    Path(path).write_text(json.dumps(x, indent=2, allow_nan=False))


_DATA = None


def technical_one(index):
    from dprobe_mechanism import technical_probe
    data = _DATA
    try:
        result = technical_probe(data['signals'][index], int(data['valid_samples'][index].sum()), seed=42 + index)
        fixed_gain = [r for r in result['results'] if r['kind'] == 'common_gain' and r['mode'] == 'fixed']
        result['common_gain_fixed_max_abs_error'] = max(abs(r['d_raw'] - result['base_d_raw']) for r in fixed_gain)
        result['status'] = 'OK'
    except Exception as exc:
        result = {'status': 'FAILED', 'failure': type(exc).__name__ + ': ' + str(exc)}
    return {'row_index': int(index), 'source': str(data['records'].iloc[index].source),
            'patient_group': str(data['records'].iloc[index].patient_group), **result}


def technical(a, out):
    from stable_protocol import SOURCES, load_data
    global _DATA
    _DATA = load_data(a.data)
    if _DATA['admission_grade'] != 'SCIENCE_READY':
        raise ValueError('original admitted data required')
    rng = np.random.default_rng(42)
    records = _DATA['records']
    indices = []
    for source in SOURCES:
        rows = records.loc[records.source == source]
        groups = np.asarray(sorted(rows.patient_group.astype(str).unique()))
        selected = rng.choice(groups, size=min(a.limit or 100, 100, len(groups)), replace=False)
        for group in selected:
            eligible = rows.loc[rows.patient_group.astype(str) == group].index.to_numpy()
            indices.append(int(rng.choice(eligible)))
    results = []
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('fork')) as pool:
        for result in pool.map(technical_one, indices):
            results.append(result)
            print(json.dumps({'event': 'technical_record_end', 'row_index': result['row_index'], 'status': result['status']}), flush=True)
    dump(out / 'technical_records.json', results)
    failure = sum(r['status'] != 'OK' for r in results)
    return {'status': 'COMPLETED_PENDING_REVIEW' if not failure else 'PARTIAL_FAILED',
            'engineering_only': bool(a.limit), 'selected_rows': indices, 'records': len(results),
            'failures': failure, 'selection': 'seed42, up to100 groups/source, one random record/group; no disease labels used',
            'source_provenance_sha256': sha(Path(a.data) / 'provenance.json'),
            'common_gain_fixed_max_abs_error': max((r['common_gain_fixed_max_abs_error'] for r in results if r['status'] == 'OK'), default=None)}


def croptruth(a, out):
    import wfdb
    from dprobe_incart import official_mapping
    root = Path(a.incart)
    summary = json.loads((root / 'summary.json').read_text())
    mapping = official_mapping(root / 'raw/files-patients-diagnoses.txt')
    if len(mapping) != 75 or len(set(mapping.values())) != 32 or summary['patient_count'] != 32:
        raise ValueError('INCART record/patient identity differs')
    hashes = {x['name']: x['sha256'] for x in map(json.loads, (root / 'files.jsonl').read_text().splitlines()) if x['status'] == 'ok'}
    rows = []
    for name, patient in sorted(mapping.items())[:a.limit or 75]:
        for suffix in ('.hea', '.atr'):
            if sha(root / 'raw' / (name + suffix)) != hashes[name + suffix]:
                raise ValueError('INCART annotation/header digest differs')
        h = wfdb.rdheader(str(root / 'raw' / name))
        parsed = [int(m.group(1)) for c in h.comments if (m := re.search(r'patient\s*(?:number|no\.?|#|id)?\s*[:#]?\s*(\d+)', c, re.I))]
        if h.fs != 257 or set(parsed) != {patient}:
            raise ValueError('INCART fs/patient metadata differs')
        ann = wfdb.rdann(str(root / 'raw' / name), 'atr')
        pos = np.asarray(ann.sample)[np.asarray(ann.symbol) == 'V']
        starts = np.arange(0, h.sig_len - 2570 + 1, 2570)
        counts = np.asarray([np.sum((pos >= s) & (pos < s + 2570)) for s in starts])
        # Apply exactly the same rounding and complete-W0 gate as the mechanism.
        w0_counts = []
        for s in starts:
            relative = np.rint((pos[(pos >= s) & (pos < s + 2570)] - s) * 100 / 257).astype(int)
            w0_counts.append(int(np.sum((relative >= 10) & (relative + 15 <= 1000))))
        w0_counts = np.asarray(w0_counts)
        boundary = np.asarray([np.sum(np.abs(pos - s) <= 13) for s in np.arange(0, h.sig_len + 1, 2570)])
        rows.append({'record': name, 'patient_number': int(patient), 'full_record_V': int(len(pos)),
                     'full_record_PVC_positive': bool(len(pos)), 'first10_V': int(counts[0]),
                     'first10_complete_W0_V': int(w0_counts[0]), 'windows': len(starts),
                     'windows_with_V': int(np.sum(counts > 0)), 'windows_without_V': int(np.sum(counts == 0)),
                     'V_near_50ms_crop_boundary': int(boundary.sum()), 'window_V_counts': counts.tolist(),
                     'window_complete_W0_V_counts': w0_counts.tolist()})
    dump(out / 'crop_truth_records.json', rows)
    positive = [r for r in rows if r['full_record_PVC_positive']]
    missed = sum(r['first10_V'] == 0 for r in positive)
    patients = sorted({r['patient_number'] for r in rows})
    counts = np.asarray([[sum(r['full_record_PVC_positive'] for r in rows if r['patient_number'] == p),
                          sum(r['full_record_PVC_positive'] and r['first10_V'] == 0 for r in rows if r['patient_number'] == p)] for p in patients], float)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(20000):
        total = counts[rng.integers(0, len(counts), len(counts))].sum(0)
        if total[0]:
            draws.append(total[1] / total[0])
        if len(draws) == 2000:
            break
    return {'status': 'COMPLETED_PENDING_REVIEW', 'engineering_only': bool(a.limit), 'records': len(rows),
            'patients': len(patients), 'positive_records': len(positive), 'positive_first10_without_V': missed,
            'positive_first10_without_V_fraction': missed / len(positive) if positive else None,
            'patient_cluster_bootstrap_ci95': np.quantile(draws, [.025, .975]).tolist() if len(draws) == 2000 else None,
            'bootstrap_valid': len(draws), 'inherited_label_windows': sum(r['windows'] for r in positive),
            'inherited_positive_windows_without_V': sum(r['windows_without_V'] for r in positive),
            'V_near_50ms_crop_boundary': sum(r['V_near_50ms_crop_boundary'] for r in rows),
            'source_manifest_sha256': sha(root / 'files.jsonl'),
            'truth': 'INCART exact annotation symbol V; corrected beat types, annotation timing not manually calibrated',
            'CPSC_true_PVC_coverage': 'unknown; INCART rates are not estimates of CPSC rates'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=('technical', 'croptruth'), required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--incart', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--science-authorized', action='store_true')
    a = p.parse_args()
    if not a.limit and not a.science_authorized:
        p.error('explicit authorized finite analysis required')
    if a.limit is not None and a.limit < 1:
        p.error('smoke limit must be positive')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    result = technical(a, out) if a.kind == 'technical' else croptruth(a, out)
    result['script_sha256'] = sha(__file__)
    dump(out / 'result.json', result)
    print(json.dumps(result), flush=True)
    raise SystemExit(2 if result['status'] == 'PARTIAL_FAILED' else 0)


if __name__ == '__main__':
    main()
