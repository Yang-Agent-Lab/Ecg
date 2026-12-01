#!/usr/bin/env python3
"""Recover historical baseline temperatures from non-target V only."""
import csv, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

base = Path('<SERVER_DATA_ROOT>')
scratch = base/'03_core_batches_scratch'
data = base/'01_core_datasets/data-science-three-source-20261106-v1'
splits = Path('<SERVER_CODE_ROOT>/execution/pvc-sourcewise-development-20261116-v1/splits')
out = base/'06_locked_eval_e/prep/dryrun/bigru_baseline_temperatures.json'
helds = ('PTB-XL','Chapman-Ningbo','CPSC')
with (data/'records.csv').open(newline='') as f: rec = list(csv.DictReader(f))
with np.load(scratch/'20261125-riem-tta-3axis-4disease-6seed/axis2_mats_cache.npz',allow_pickle=False) as f: rows=f['rows'].astype(int)
v = {}
for source in helds:
    s=json.loads((splits/(source+'.json')).read_text())['splits']
    v[source]=set(s['V']['row_indices'])
    assert v[source].isdisjoint(s['E']['row_indices'])
    assert all(rec[i]['source']==source and 'georgia' not in str(rec[i]).lower() for i in v[source])
assert len(set(rows))==7112 and sum(map(len,v.values()))==1764
labels=np.load(data/'labels.npy',mmap_mode='r',allow_pickle=False)
result={}
for held in helds:
    selected=set().union(*(v[s] for s in helds if s!=held))
    ix=np.flatnonzero(np.isin(rows,list(selected)))
    assert set(rows[ix])==selected and all(rec[i]['source']!=held for i in rows[ix])
    yy=labels[rows[ix]]
    result[held]={}
    for seed in range(101,107):
        with np.load(scratch/f'20261124-multitask-confounder-highpass-stage1-6seed/frozen_bigru/hp_aug_mt4_s1__seed{seed}__{held}.npz',allow_pickle=False) as f:
            z=f['z_all'][ix].astype(float)
        ts=[]
        for j in range(4):
            def nll(log_t):
                zz=z[:,j]/np.exp(log_t)
                return np.mean(np.logaddexp(0.,zz)-yy[:,j]*zz)
            r=minimize_scalar(nll,bounds=(np.log(.1),np.log(10.)),method='bounded')
            assert r.success
            ts.append(float(np.exp(r.x)))
        result[held][str(seed)]=ts
with out.open('x') as f: json.dump({'scope':'historical non-target V only','temperatures':result},f,indent=2,allow_nan=False)
print('exported 18 four-disease historical temperatures',flush=True)
