"""Prepare an exploration pilot from verified metadata and the legacy cache.

The verified-records CSV must supply source, record_id, cache_key, patient_id,
patient_id_provenance, subsource, valid_len. It must not guess valid lengths.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from features import BAND_KEYS, detect_r, highpass, lw_cov, record_covs

SOURCES = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def sample_records(frame, cap=3000, seed=42):
    """Sample whole patient groups; preserve subsource proportions where known."""
    rng = np.random.default_rng(seed); selected = []
    for source in SOURCES:
        f = frame[frame.source == source]
        if f.empty: raise ValueError(f'no records for {source}')
        if f.groupby('patient_id').subsource.nunique().gt(1).any():
            raise ValueError('patient group occurs in multiple subsources')
        # Per-subsource quotas sum to cap, with largest remainders first.
        counts = f.groupby('subsource', sort=True).size()
        total = min(cap, len(f)); exact = total * counts / len(f)
        quota = np.floor(exact).astype(int)
        for name in (exact-quota).sort_values(ascending=False, kind='stable').index[:total-int(quota.sum())]:
            quota[name] += 1
        for sub, part in f.groupby('subsource', sort=True):
            groups = list(part.groupby('patient_id', sort=True).indices.values())
            used = 0
            for j in rng.permutation(len(groups)):
                loc = groups[j]
                if used + len(loc) <= quota[sub]:
                    selected.extend(part.iloc[loc].index.tolist()); used += len(loc)
    return frame.loc[selected].reset_index(drop=True)


def prepare(cache, verified_records, output, cap=3000, seed=42):
    start = time.perf_counter(); cache = Path(cache); out = Path(output)
    if not 1 <= cap <= 3000 or seed != 42:
        raise ValueError('cap or seed outside approved protocol')
    frame = pd.read_csv(verified_records, dtype={'record_id': str, 'patient_id': str})
    required = {'source', 'record_id', 'cache_key', 'patient_id', 'patient_id_provenance', 'subsource', 'valid_len'}
    if not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError('verified metadata missing required fields')
    if not set(frame.source).issubset(SOURCES) or frame.cache_key.duplicated().any():
        raise ValueError('invalid source or duplicate cache key')
    prefix = {'PTB-XL': 'ptbxl/', 'Chapman-Ningbo': 'chapman/', 'CPSC': 'cpsc/'}
    if any(row.cache_key != prefix[row.source] + row.record_id for row in frame.itertuples()):
        raise ValueError('cache key does not match source and record ID')
    valid = pd.to_numeric(frame.valid_len, errors='raise')
    if ((valid < 31) | (valid > 1000) | (valid != np.floor(valid))).any():
        raise ValueError('valid_len must be verified integer in [31,1000]')
    index = json.loads((cache/'index.json').read_text()); failed = json.loads((cache/'failed.json').read_text())
    if any(k not in index or k in failed for k in frame.cache_key):
        raise ValueError('metadata contains unknown or failed cache records')
    frame = sample_records(frame, cap, seed)
    ids = np.array([index[k] for k in frame.cache_key], dtype=int)
    source_signals = np.load(cache/'signals.npy', mmap_mode='r')
    y = np.asarray(np.load(cache/'labels.npy', mmap_mode='r')[ids], dtype=np.float32)
    m = np.asarray(np.load(cache/'masks.npy', mmap_mode='r')[ids], dtype=np.float32)
    n = len(ids); out.mkdir(parents=True, exist_ok=False)
    arrays = {'signals': np.asarray(source_signals[ids], dtype=np.float32), 'labels': y, 'masks': m,
              'valid_samples': np.zeros((n, 1000), bool), 'window_masks': np.zeros((n, 4, 1000), bool),
              'covs': np.zeros((n, 4, 8, 8), np.float32), 'rr': np.full((n, 7), np.nan, np.float32),
              'quality': np.zeros((n, 3), np.float32), 'beat_covs': np.zeros((n, 40, 3, 8, 8), np.float32),
              'beat_mask': np.zeros((n, 40), bool), 'beat_band_mask': np.zeros((n, 40, 3), bool)}
    for i in range(n):
        x = arrays['signals'][i]; length = int(frame.valid_len.iloc[i])
        if not np.isfinite(x).all(): raise ValueError(f'nonfinite signal at row {i}')
        arrays['valid_samples'][i, :length] = True; arrays['window_masks'][i, 0, :length] = True
        result = record_covs(x, length); filtered = highpass(x, length)[C.INDEP_IDX]; peaks = detect_r(filtered, length)
        if len(peaks) > 40: raise ValueError(f'beat count exceeds capacity at row {i}')
        for b, name in enumerate(BAND_KEYS): arrays['covs'][i, b] = result[name]
        if np.linalg.eigvalsh(arrays['covs'][i]).min() <= 1e-10:
            raise ValueError(f'degenerate covariance at row {i}')
        arrays['beat_mask'][i, :len(peaks)] = True
        for j, peak in enumerate(peaks):
            for b, window in enumerate(C.BAND_WINDOWS.values()):
                lo, hi = peak+window[0], peak+window[1]
                if 0 <= lo and hi <= length:
                    arrays['window_masks'][i, b+1, lo:hi] = True
                    arrays['beat_covs'][i, j, b] = lw_cov(filtered[:, lo:hi])
                    arrays['beat_band_mask'][i, j, b] = True
        unavailable = len(peaks) < 3
        arrays['rr'][i, 6] = float(unavailable)
        if not unavailable:
            rr = np.diff(peaks)/C.FS
            if rr.min() <= 0: raise ValueError('nonpositive RR interval')
            arrays['rr'][i, :6] = [len(peaks)/(length/C.FS)*60, np.median(rr),
                                  np.subtract(*np.percentile(rr, [75, 25])), np.std(rr)/np.mean(rr),
                                  np.median(np.abs(np.diff(rr))), rr.max()/rr.min()]
        arrays['quality'][i] = [result['fallback'], len(peaks)/(length/C.FS), unavailable]
    for name, value in arrays.items(): np.save(out/(name+'.npy'), value)
    frame.insert(0, 'row_index', np.arange(n)); frame.to_csv(out/'records.csv', index=False)
    splits, support = {}, {}
    for source in SOURCES:
        va = np.flatnonzero(frame.source.to_numpy() == source); tr = np.flatnonzero(frame.source.to_numpy() != source)
        eligible, cells = [], {}
        for c, name in enumerate(C.CLASSES):
            mt, mv = m[tr, c].astype(bool), m[va, c].astype(bool)
            yt, yv = y[tr, c][mt], y[va, c][mv]
            ok = len(np.unique(yt)) == 2 and len(np.unique(yv)) == 2
            cells[name] = {'train_observed': int(mt.sum()), 'train_positive': int(yt.sum()),
                           'val_observed': int(mv.sum()), 'val_positive': int(yv.sum()), 'eligible': ok}
            if ok: eligible.append(name)
        if not eligible: raise ValueError(f'empty fixed support: {source}')
        splits[source] = {'train_indices': tr.tolist(), 'val_indices': va.tolist(), 'eligible_classes': eligible}
        support[source] = cells
    (out/'split_manifest.json').write_text(json.dumps(splits, indent=2))
    (out/'support.json').write_text(json.dumps(support, indent=2))
    provenance = {'metadata_path': str(verified_records), 'metadata_sha256': digest(verified_records),
                  'cache_path': str(cache), 'index_sha256': digest(cache/'index.json'),
                  'labels_sha256': digest(cache/'labels.npy'), 'masks_sha256': digest(cache/'masks.npy'),
                  'signal_full_sha256': 'unknown', 'label_semantics': 'legacy source-specific; PTB-XL SCP-derived, not Challenge SNOMED',
                  'seed': seed, 'cap': cap, 'n': n, 'elapsed_seconds': time.perf_counter()-start,
                  'fallback_count': int(arrays['quality'][:, 0].sum())}
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2))
    return provenance


def main():
    p = argparse.ArgumentParser(); p.add_argument('--cache', required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--verified-records'); source.add_argument('--manifest')
    p.add_argument('--full-cached-length', action='store_true')
    p.add_argument('--output', required=True); p.add_argument('--cap', type=int, default=3000)
    a = p.parse_args()
    if a.manifest:
        if not a.full_cached_length: p.error('--manifest requires the approved --full-cached-length rule')
        frame = pd.read_csv(a.manifest, dtype=str)
        names = {'ptbxl': 'PTB-XL', 'chapman': 'Chapman-Ningbo', 'cpsc': 'CPSC'}
        frame = frame[frame.source.isin(names)].copy()
        frame['cache_key'] = frame.source + '/' + frame.record_id
        frame['patient_id_provenance'] = np.where(frame.source == 'ptbxl', 'manifest_patient_id', 'record_id_only')
        frame['subsource'] = np.where(frame.source == 'chapman', 'chapman_ningbo_merged', frame.source)
        frame['source'] = frame.source.map(names)
        frame['valid_len'] = np.load(Path(a.cache)/'signals.npy', mmap_mode='r').shape[-1]
        # Keep the derived metadata as a separate, reproducible task input.
        metadata = Path(a.output).parent / (Path(a.output).name + '.metadata.csv')
        with metadata.open('x') as handle: frame.to_csv(handle, index=False)
        print(json.dumps({'metadata': str(metadata), 'rule': 'full cached length', 'chapman_subsource': 'merged'}), flush=True)
        result = prepare(a.cache, metadata, a.output, a.cap)
        result.update({'valid_length_rule': 'full cached length', 'chapman_ningbo_sampling': 'merged',
                       'manifest_path': a.manifest, 'manifest_sha256': digest(a.manifest)})
        (Path(a.output)/'provenance.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    else:
        if a.full_cached_length: p.error('--full-cached-length is for --manifest')
        print(json.dumps(prepare(a.cache, a.verified_records, a.output, a.cap)), flush=True)


if __name__ == '__main__': main()
