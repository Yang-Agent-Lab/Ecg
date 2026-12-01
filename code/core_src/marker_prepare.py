"""Build a common quality cohort and label-blind source-stratified reference splits."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import config as C
from features import detect_r, highpass
from marker_protocol import SOURCES, TARGETS


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(pilot, output, limit=None):
    start = time.perf_counter(); pilot = Path(pilot).resolve(); output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    records = pd.read_csv(pilot / 'records.csv', dtype={'patient_id': str, 'record_id': str})
    x = np.load(pilot / 'signals.npy', mmap_mode='r')
    y = np.load(pilot / 'labels.npy', mmap_mode='r'); masks = np.load(pilot / 'masks.npy', mmap_mode='r')
    if len(x) != len(records) or y.shape != (len(x), 11) or masks.shape != y.shape:
        raise ValueError('pilot row mismatch')
    if records.cache_key.duplicated().any() or records.patient_id.isna().any() or not set(records.source).issubset(SOURCES):
        raise ValueError('invalid records')
    chosen = []; reasons = {'nonfinite': 0, 'constant_lead': 0, 'fewer_than_three_complete_beats': 0}
    indices = np.arange(len(records)) if limit is None else np.concatenate([np.flatnonzero(records.source.to_numpy() == s)[:limit] for s in SOURCES])
    for i in indices:
        raw = np.asarray(x[i])[C.INDEP_IDX]
        if not np.isfinite(raw).all():
            reasons['nonfinite'] += 1; continue
        if np.any(np.ptp(raw, axis=1) == 0):
            reasons['constant_lead'] += 1; continue
        filtered = highpass(np.asarray(x[i]), 1000)[C.INDEP_IDX]
        peaks = detect_r(filtered, 1000)
        if np.count_nonzero((peaks >= 10) & (peaks + 15 <= 1000)) < 3:
            reasons['fewer_than_three_complete_beats'] += 1; continue
        chosen.append(int(i))
    idx = np.asarray(chosen, dtype=int); rec = records.iloc[idx].copy().reset_index(drop=True)
    rec['row_index'] = np.arange(len(rec)); rec['valid_length_rule'] = 'full cached length; original unknown'
    rec['valid_length_original'] = np.nan
    rec['patient_group'] = rec.source.astype(str) + ':' + rec.patient_id.astype(str)
    for name in ('age', 'sex'):
        if name not in rec: rec[name] = np.nan
    splits = {}
    for held in SOURCES:
        reference = []
        for source in SOURCES:
            if source == held: continue
            sub = rec[rec.source == source]
            groups = np.array(sorted(sub.patient_group.unique()))
            rng = np.random.default_rng(42)
            selected = set(rng.permutation(groups)[:max(1, round(len(groups) * .1))])
            reference.extend(sub.index[sub.patient_group.isin(selected)].tolist())
        ref = np.asarray(sorted(reference), dtype=int)
        val = np.flatnonzero(rec.source.to_numpy() == held)
        fit = np.setdiff1d(np.flatnonzero(rec.source.to_numpy() != held), ref)
        splits[held] = {'reference_indices': ref.tolist(), 'fit_indices': fit.tolist(), 'val_indices': val.tolist()}
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / 'cohort_indices.npy', idx)
    rec.to_csv(output / 'records.csv', index=False)
    (output / 'split_manifest.json').write_text(json.dumps(splits, indent=2))
    provenance = {'pilot_relative': os.path.relpath(pilot, output), 'seed': 42, 'smoke_limit_per_source': limit,
                  'valid_length_rule': 'full cached length; original unknown', 'labels': 'legacy source-specific; PTB-XL SCP-derived',
                  'target_indices': TARGETS, 'excluded_source': 'Georgia', 'input_sha256': {f: sha(pilot / f) for f in ('signals.npy', 'labels.npy', 'masks.npy', 'records.csv')},
                  'exclusions': reasons, 'seconds': time.perf_counter() - start}
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    print(json.dumps({'cohort': len(idx), 'by_source': rec.source.value_counts().to_dict(), **provenance}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--pilot', required=True); p.add_argument('--output', required=True); p.add_argument('--smoke-per-source', type=int)
    a = p.parse_args(); prepare(a.pilot, a.output, a.smoke_per_source)
