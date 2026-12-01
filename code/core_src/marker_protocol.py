"""Read the frozen four-target cohort and validate the fold boundary."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')
TARGETS = {'PVC': 8, 'PAC': 7, 'AF': 1, 'RBBB': 9}


class IndexedSignals:
    def __init__(self, source, indices):
        self.source, self.indices = source, indices
        self.shape = (len(indices),) + source.shape[1:]

    def __getitem__(self, index):
        return self.source[self.indices[index]]


def load_data(root):
    root = Path(root).resolve()
    provenance = json.loads((root / 'provenance.json').read_text())
    pilot = (root / provenance['pilot_relative']).resolve()
    indices = np.load(root / 'cohort_indices.npy', allow_pickle=False)
    records = pd.read_csv(root / 'records.csv', dtype={'patient_id': str, 'record_id': str})
    n = len(records)
    if indices.shape != (n,) or len(np.unique(indices)) != n:
        raise ValueError('invalid cohort indices')
    if not set(records.source).issubset(SOURCES) or not np.array_equal(records.row_index, np.arange(n)):
        raise ValueError('invalid record alignment or source')
    data = {'root': root, 'records': records, 'provenance': provenance,
            'splits': json.loads((root / 'split_manifest.json').read_text()),
            'signals': IndexedSignals(np.load(pilot / 'signals.npy', mmap_mode='r'), indices)}
    for name, shape in [('labels', (11,)), ('masks', (11,)), ('rr', (7,)),
                        ('valid_samples', (1000,)), ('window_masks', (4, 1000))]:
        arr = np.load(pilot / (name + '.npy'), mmap_mode='r')
        if arr.shape[1:] != shape or np.any(indices < 0) or np.any(indices >= len(arr)):
            raise ValueError(f'invalid {name} input')
        data[name] = np.asarray(arr[indices])
    morphology = root / 'morphology.npy'
    if morphology.exists():
        data['morphology'] = np.load(morphology, mmap_mode='r')
        if data['morphology'].shape[0] != n:
            raise ValueError('morphology row mismatch')
    return data


def load_fold(data, source, require_markers=False):
    if source not in SOURCES:
        raise ValueError('unknown source')
    fold = dict(data['splits'][source])
    n = len(data['records']); sources = data['records'].source.to_numpy()
    parts = [np.asarray(fold[k], dtype=int) for k in ('reference_indices', 'fit_indices', 'val_indices')]
    joined = np.concatenate(parts)
    if any(len(x) == 0 for x in parts) or len(joined) != n or not np.array_equal(np.sort(joined), np.arange(n)):
        raise ValueError('split is not a partition')
    ref, fit, val = parts
    if np.any(sources[ref] == source) or np.any(sources[fit] == source) or not np.all(sources[val] == source):
        raise ValueError('validation source leakage')
    groups = (data['records'].source.astype(str) + ':' + data['records'].patient_id.astype(str)).to_numpy()
    if set(groups[ref]) & set(groups[fit]) or set(groups[ref]) & set(groups[val]) or set(groups[fit]) & set(groups[val]):
        raise ValueError('patient group leakage')
    if require_markers:
        directory = data['root'] / 'folds' / source
        fold['candidate_features'] = np.load(directory / 'candidate_features.npy', mmap_mode='r')
        fold['selected_markers'] = json.loads((directory / 'selected_markers.json').read_text())
        if fold['candidate_features'].shape != (n, 37):
            raise ValueError('invalid candidate feature shape')
    return fold
