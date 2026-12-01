"""Explicit legacy-only engineering adapter and label-blind T/V/E splits.

The existing cohort has no verified original valid lengths. This adapter cannot
produce SCIENCE_READY data and is not an authorization for scientific analysis.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')
TARGETS = ('PVC', 'PAC', 'AF', 'RBBB')
LEGACY_COLUMNS = (8, 7, 1, 9)


class IndexedSignals:
    def __init__(self, source, indices):
        self.source, self.indices = source, indices
        self.shape = (len(indices),) + source.shape[1:]

    def __getitem__(self, item):
        return self.source[self.indices[item]]


def load_data(root, *, allow_legacy=False):
    """Load an admitted cohort, or an explicitly authorized legacy fixture."""
    root = Path(root).resolve()
    provenance = json.loads((root/'provenance.json').read_text())
    if provenance.get('admission_grade') == 'SCIENCE_READY':
        from stable_data import load_science_data
        return load_science_data(root)
    if not allow_legacy:
        raise ValueError('legacy input is not SCIENCE_READY; pass allow_legacy for engineering only')
    if provenance.get('valid_length_rule') != 'full cached length; original unknown':
        raise ValueError('unsupported data provenance; no science-grade adapter implemented')
    pilot = (root/provenance['pilot_relative']).resolve()
    idx = np.load(root/'cohort_indices.npy', allow_pickle=False)
    records = pd.read_csv(root/'records.csv', dtype={'patient_id': str, 'record_id': str})
    n = len(records)
    required = {'source', 'patient_id', 'patient_group', 'patient_id_provenance',
                'cache_key', 'row_index', 'valid_length_rule', 'valid_length_original'}
    if not required.issubset(records.columns) or records[list(required-{'valid_length_original'})].isna().any().any():
        raise ValueError('legacy records lack required identity/provenance')
    if (idx.shape != (n,) or len(np.unique(idx)) != n or records.cache_key.duplicated().any()
            or not np.array_equal(records.row_index.to_numpy(), np.arange(n))
            or not set(records.source).issubset(SOURCES)):
        raise ValueError('invalid cohort identity')
    signals = np.load(pilot/'signals.npy', mmap_mode='r', allow_pickle=False)
    if signals.shape[1:] != (12,1000) or np.any(idx < 0) or np.any(idx >= len(signals)):
        raise ValueError('invalid signal indexing')
    arrays = {}
    for name, tail in [('labels',(11,)), ('masks',(11,)), ('rr',(7,)),
                       ('valid_samples',(1000,)), ('window_masks',(4,1000))]:
        arr = np.load(pilot/(name+'.npy'), mmap_mode='r', allow_pickle=False)
        if arr.shape[1:] != tail or len(arr) != len(signals):
            raise ValueError(f'invalid legacy array: {name}')
        arrays[name] = np.asarray(arr[idx])
    labels = arrays.pop('labels')[:, LEGACY_COLUMNS]
    masks = arrays.pop('masks')[:, LEGACY_COLUMNS]
    if not np.isin(labels,[0,1]).all() or not np.isin(masks,[0,1]).all():
        raise ValueError('nonbinary labels or masks')
    pearson = np.load(root/'raw_pearson.npy', mmap_mode='r', allow_pickle=False)
    dispersion = np.load(root/'dispersion.npy', mmap_mode='r', allow_pickle=False)
    morphology = np.load(root/'morphology.npy', mmap_mode='r', allow_pickle=False)
    if pearson.shape != (n,28) or dispersion.shape != (n,) or morphology.shape != (n,25):
        raise ValueError('invalid historical feature shapes')
    if not np.isfinite(pearson).all() or not np.isfinite(dispersion).all() or np.any(dispersion < 0):
        raise ValueError('invalid historical geometry')
    raw = np.column_stack((pearson,dispersion))
    transformed = raw.copy(); transformed[:,28] = np.log1p(raw[:,28])
    cohort_identity = sha256((root/'cohort_indices.npy').read_bytes()).hexdigest()
    return {'root': root, 'cohort_id': 'legacy-cohort-indices-sha256:'+cohort_identity,
            'admission_grade': 'EXPLORATORY_LEGACY', 'engineering_only': True,
            'provenance': provenance, 'records': records, 'signals': IndexedSignals(signals,idx),
            'labels': labels, 'masks': masks, 'target_order': TARGETS,
            'morphology': morphology, 'raw_geometry': raw, 'transformed_geometry': transformed,
            'geometry_transform': 'column 28 log1p; legacy engineering only', **arrays}


def build_tv_indices(records, held, seed=42):
    """Deterministically split the two training sources, independent of E rows."""
    if held not in SOURCES or seed != 42:
        raise ValueError('unknown held-out source or seed outside protocol')
    sources = records.source.to_numpy(); groups = records.patient_group.astype(str).to_numpy()
    train, inner = [], []
    for source_index, source in enumerate(SOURCES):
        if source == held: continue
        positions = np.flatnonzero(sources == source)
        unique_groups = np.unique(groups[positions])
        if len(unique_groups) < 2: raise ValueError('not enough groups for T/V split')
        generator = np.random.default_rng(np.random.SeedSequence([seed, source_index]))
        n_val = min(len(unique_groups)-1, max(1, round(.2*len(unique_groups))))
        selected = generator.permutation(unique_groups)[:n_val]
        val_mask = np.isin(groups[positions],selected)
        inner.extend(positions[val_mask]); train.extend(positions[~val_mask])
    t = np.sort(np.asarray(train,dtype=int)); v = np.sort(np.asarray(inner,dtype=int))
    if not len(t) or not len(v): raise ValueError('empty T or V')
    if set(groups[t]) & set(groups[v]): raise ValueError('known T/V group leakage')
    return t,v


def load_fold(data, held, seed=42):
    """Split by source and then by existing patient/record groups, without labels."""
    records=data['records'];sources=records.source.to_numpy();groups=records.patient_group.astype(str).to_numpy()
    t,v=build_tv_indices(records,held,seed);e=np.flatnonzero(sources==held)
    if not len(e): raise ValueError('empty evaluation source')
    if set(groups[t]) & set(groups[v]) or set(groups[t]) & set(groups[e]) or set(groups[v]) & set(groups[e]):
        raise ValueError('known group leakage')
    if not np.array_equal(np.sort(np.concatenate((t,v,e))),np.arange(len(records))):
        raise ValueError('split not exhaustive and disjoint')
    return {'train_indices':t, 'inner_val_indices':v, 'evaluation_indices':e,
            'held_source':held, 'seed':seed, 'admission_grade':data['admission_grade'],
            'cross_source_patient_identity':'unknown', 'selection_uses_labels':False}


def load_training_data(root, held='CPSC'):
    """Load the explicit two-source CPSC-held fit-only contract."""
    from stable_data import load_tv_data
    return load_tv_data(root,held)
