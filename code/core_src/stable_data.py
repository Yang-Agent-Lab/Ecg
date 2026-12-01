"""Fail-closed loader for an independently admitted, materialized cohort.

This module does not decide data admission or create a cohort. The file/record
contract is documented in DATA_SCIENCE_LOADER_SCHEMA.md.
"""
from fractions import Fraction
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')
TARGETS = ('PVC', 'PAC', 'AF', 'RBBB')
FILES = ('records.csv','signals.npy','valid_samples.npy','labels.npy','masks.npy',
         'rr.npy','morphology.npy','window_masks.npy','raw_geometry.npy')


def file_sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def _load_materialized(root, expected_grade, expected_sources):
    """Read a materialized cohort; no grades, labels or frames are inferred."""
    root=Path(root).resolve();provenance=json.loads((root/'provenance.json').read_text())
    if provenance.get('admission_grade')!=expected_grade:
        raise ValueError(f'{expected_grade} admission is absent')
    if not provenance.get('cohort_id') or not provenance.get('label_rule_version'):
        raise ValueError('cohort ID and label-rule version are required')
    if tuple(provenance.get('target_order',()))!=TARGETS:
        raise ValueError('target order must be PVC/PAC/AF/RBBB')
    if provenance.get('processed_units')!='mV' or provenance.get('processed_lead_order')!=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']:
        raise ValueError('processed unit or lead order is not documented')
    identities=provenance.get('files_sha256',{})
    needed=FILES+('split_manifest.json',) if expected_grade=='SCIENCE_READY_TV_ONLY' else FILES
    for name in needed:
        expected=identities.get(name)
        if not isinstance(expected,str) or len(expected)!=64 or file_sha(root/name)!=expected:
            raise ValueError(f'missing or mismatched data identity: {name}')
    records=pd.read_csv(root/'records.csv',dtype={'record_id':str,'patient_id':str})
    required={'row_index','source','record_id','patient_id','patient_group','patient_id_provenance','cache_key',
              'raw_fs_hz','raw_sample_count','valid_length_source','raw_units_json','raw_lead_order_json','unit_conversion_provenance',
              'header_sha256','source_identity_evidence','label_provenance'}
    if not required.issubset(records.columns) or records[list(required)].isna().any().any():
        raise ValueError('missing verified record provenance')
    n=len(records)
    if (not n or set(records.source)!=set(expected_sources) or records.cache_key.duplicated().any()
            or not np.array_equal(records.row_index.to_numpy(),np.arange(n))):
        raise ValueError('invalid cohort row/source identity')
    shapes={'signals':(12,1000),'valid_samples':(1000,),'labels':(4,),'masks':(4,),
            'rr':(7,),'morphology':(25,),'window_masks':(4,1000),'raw_geometry':(29,)}
    arrays={name:np.load(root/(name+'.npy'),mmap_mode='r',allow_pickle=False) for name in shapes}
    for name,tail in shapes.items():
        if arrays[name].shape!=(n,)+tail:raise ValueError(f'invalid shape: {name}')
    if arrays['valid_samples'].dtype!=np.bool_ or arrays['window_masks'].dtype!=np.bool_:
        raise ValueError('frame and window masks must be boolean')
    if not np.isin(arrays['masks'],[0,1]).all() or not np.isin(arrays['labels'][np.asarray(arrays['masks'],dtype=bool)],[0,1]).all():
        raise ValueError('observed labels/masks must be binary')
    expected_leads={'I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6'}
    for i,row in enumerate(records.itertuples(index=False)):
        fs=float(row.raw_fs_hz);samples=int(row.raw_sample_count)
        units=json.loads(row.raw_units_json);leads=json.loads(row.raw_lead_order_json)
        if fs<=0 or samples<=0 or len(units)!=12 or len(leads)!=12:
            raise ValueError(f'invalid raw metadata at row {i}')
        if any(str(u).strip().lower().replace('µ','u').replace('μ','u') not in ('mv','uv','v') for u in units) or {str(x).upper() for x in leads}!=expected_leads:
            raise ValueError(f'unverified unit or lead identity at row {i}')
        if not re.fullmatch('[0-9a-fA-F]{64}',str(row.header_sha256)) or not str(row.source_identity_evidence).strip() or not str(row.label_provenance).strip():
            raise ValueError(f'missing source evidence at row {i}')
        ratio=Fraction(100,1)/Fraction(fs).limit_denominator(1000)
        limit=min(1000,(samples*ratio.numerator+ratio.denominator-1)//ratio.denominator)
        valid=arrays['valid_samples'][i]
        if not valid.any() or valid[limit:].any() or np.any(arrays['window_masks'][i] & ~valid[None,:]):
            raise ValueError(f'valid or window mask contradicts header at row {i}')
        if not np.isfinite(arrays['signals'][i,:,valid]).all():
            raise ValueError(f'nonfinite valid signal at row {i}')
    raw=arrays['raw_geometry']; d=np.asarray(raw[:,28]);finite=np.isfinite(d)
    if np.any(d[finite]<0):raise ValueError('negative raw dispersion')
    transformed=np.asarray(raw).copy();transformed[:,28]=np.log1p(d)
    return {'root':root,'cohort_id':provenance['cohort_id'],'admission_grade':expected_grade,
            'engineering_only':False,'provenance':provenance,'records':records,'target_order':TARGETS,
            'feature_version':provenance.get('feature_version'),
            'transformed_geometry':transformed,'geometry_transform':'column 28 log1p',**arrays}


def load_science_data(root):
    return _load_materialized(root,'SCIENCE_READY',SOURCES)


def load_tv_data(root, held='CPSC'):
    if held!='CPSC':raise ValueError('TV-only admission is valid only for held=CPSC')
    data=_load_materialized(root,'SCIENCE_READY_TV_ONLY',('PTB-XL','Chapman-Ningbo'))
    p=data['provenance']
    if p.get('allowed_held_source')!='CPSC' or p.get('evaluation_status')!='PENDING_DATA':
        raise ValueError('invalid TV-only staging contract')
    if not p.get('feature_version'):raise ValueError('missing feature version')
    fold=json.loads((data['root']/'split_manifest.json').read_text())
    if fold.get('pending_source')!='CPSC' or fold.get('evaluation_status')!='PENDING_DATA':
        raise ValueError('invalid pending evaluation identity')
    t=np.asarray(fold['train_indices'],dtype=int);v=np.asarray(fold['inner_val_indices'],dtype=int)
    e=np.asarray(fold['evaluation_indices'],dtype=int);n=len(data['records'])
    joined=np.r_[t,v,e]
    if len(e) or not len(t) or not len(v) or not np.array_equal(np.sort(joined),np.arange(n)):
        raise ValueError('TV split is not an exhaustive partition with empty E')
    records=data['records'];src=records.source.to_numpy();groups=records.patient_group.astype(str).to_numpy()
    if set(src[t])!={'PTB-XL','Chapman-Ningbo'} or set(src[v])!={'PTB-XL','Chapman-Ningbo'} or set(groups[t]) & set(groups[v]):
        raise ValueError('TV source or group split is invalid')
    data['fold']={'train_indices':t,'inner_val_indices':v,'evaluation_indices':e,
                  'pending_source':'CPSC','evaluation_status':'PENDING_DATA'}
    return data
