#!/usr/bin/env python3
"""CPU-only extraction for preregistered batch I, frozen T/V only."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import detrend

ROOT = Path('<SERVER_CODE_ROOT>')
OUT = ROOT / '.scratch/20261127-pac-pwave-geo-and-af-route-6seed'
for path in sorted((ROOT / '.scratch').glob('*')):
    if path.is_dir(): sys.path.append(str(path))
sys.path[:0] = [str(ROOT / '.scratch'), str(ROOT / 'src'), str(ROOT / 'releases/stable-geometry-continuation-20261106-r1')]
import multitask_confounder_highpass_stage1_6seed_20261124 as mt4
from features import highpass, detect_r

def stats(a):
    a = np.asarray(a, dtype=float)
    return np.r_[np.mean(a), np.std(a), np.quantile(a, [.1,.5,.9,1])]

def covariance(w):
    c = np.cov(detrend(w, axis=1, type='linear'))
    c = .5 * c + .5 * np.trace(c) / 4 * np.eye(4)
    e, v = np.linalg.eigh((c+c.T)*.5)
    return (v * np.maximum(e,1e-4)) @ v.T

def extract(item):
    row, raw, mask = item
    valid = int(np.count_nonzero(mask))
    if not np.array_equal(mask.astype(bool), np.arange(len(mask)) < valid):
        raise ValueError('Noncontiguous valid mask')
    if valid < 80: return row, np.zeros((5, 72)), [0,0,0], np.zeros(0,dtype=bool)
    x = highpass(raw, valid)
    all_peaks = np.asarray(detect_r(x[[0,1,6,7,8,9,10,11]], valid), dtype=int)
    window_mask = (all_peaks >= 24) & (all_peaks - 6 <= valid)
    peaks = all_peaks[window_mask]
    # Preserve every valid P window. For early beats find a same-record window
    # away from all detected QRS peaks and from this beat's P window.
    offsets=[]
    for k in peaks:
        candidates=([k-42] if k>=42 else []) + list(range(0, valid-17))
        good=[s for s in candidates if s>=0 and s+18<=valid and
              (s+18<=k-24 or s>=k-6) and
              all(s+18<=q-2 or s>=q+3 for q in all_peaks)]
        if not good:
            raise ValueError(f'No safe matched offset window for row {row}, beat {k}')
        offsets.append(good[0])
    n = len(peaks)
    if n < 3: return row, np.zeros((5,72)), [n,0,0], window_mask
    all_rr = np.diff(all_peaks).astype(float)
    med = max(float(np.median(all_rr)), 1.)
    selected = np.flatnonzero(window_mask)
    lead = np.stack((x[1], x[1] - .5*x[0], x[6], x[7])) # II, aVF, V1, V2
    p = np.stack([lead[:, k-24:k-6] for k in peaks])
    off = np.stack([lead[:, s:s+18] for s in offsets])
    def beat_geom(windows):
        mats=np.stack([covariance(w) for w in windows])
        stable=np.r_[False, (all_rr >= .8*med) & (all_rr <= 1.2*med)][selected]
        out=[]; fallback=0
        for k, mat in enumerate(mats):
            ref=stable.copy(); ref[k]=False
            if ref.sum()<2:
                ref[:]=True; ref[k]=False; fallback += 1
            r=mats[ref].mean(axis=0); ev,u=np.linalg.eigh(r)
            ir=(u*(np.maximum(ev,1e-4)**-.5))@u.T
            z=ir@mat@ir; ev,u=np.linalg.eigh((z+z.T)*.5)
            ev=np.maximum(ev,1e-12)
            log=(u*np.log(ev))@u.T; eu=z-np.eye(4)
            template=np.median(windows[ref],axis=0)
            a=windows[k].ravel(); b=template.ravel()
            corr=float(np.dot(a-a.mean(),b-b.mean())/(np.linalg.norm(a-a.mean())*np.linalg.norm(b-b.mean())+1e-12))
            sign=float(np.sign(np.sum(a)*np.sum(b)))
            out.append(([np.linalg.norm(log),np.linalg.eigvalsh(log)[0],np.linalg.eigvalsh(log)[-1],np.std(np.linalg.eigvalsh(log))],
                        [np.linalg.norm(eu),np.linalg.eigvalsh(eu)[0],np.linalg.eigvalsh(eu)[-1],np.std(np.linalg.eigvalsh(eu))],corr,sign))
        return np.array([v[0] for v in out]),np.array([v[1] for v in out]),np.array([[v[2],v[3]] for v in out]),fallback
    ri,eu,shape,fb=beat_geom(p); ori,_,oshape,ofb=beat_geom(off)
    rr=all_rr/med; before=np.r_[1.,rr][selected]; after=np.r_[rr,1.][selected]
    width=[]
    for k in peaks:
        energy=np.mean(x[[0,1,6,7,8,9,10,11],max(0,k-6):min(valid,k+10)]**2,axis=0)
        width.append(float(np.sum(energy >= .2*np.max(energy))))
    rhythm=np.column_stack((before,after,(before+after)/2,np.asarray(width)))
    perm=np.random.default_rng(20261127+int(row)).permutation(n)
    if np.array_equal(perm,np.arange(n)): perm=np.roll(perm,1)
    def summarize(g,s,r):
        # Identical aggregate formulas, including same-beat geometry/rhythm interactions.
        features=np.column_stack((g,s,r,g[:,0]*r[:,0],g[:,0]*r[:,1]))
        return np.concatenate([stats(features[:,i]) for i in range(features.shape[1])])
    empty=np.zeros_like(ri); zeros=np.zeros_like(shape)
    arr=np.stack((summarize(empty,zeros,rhythm),summarize(eu,shape,rhythm),
                  summarize(ri[perm],shape[perm],rhythm),summarize(ori,oshape,rhythm),summarize(ri,shape,rhythm)))
    return row,arr,[n,fb,ofb],window_mask

def main():
    data=mt4.load_tv_data_with_4tasks(ROOT)
    assert len(data['rows'])==7112 and set(data['role'])=={'T','V'}
    with ProcessPoolExecutor(max_workers=12) as pool:
        result=list(pool.map(extract,zip(data['rows'],data['wave'],data['valid_mask']),chunksize=8))
    rows=np.array([r[0] for r in result]); feat=np.stack([r[1] for r in result]); counts=np.array([r[2] for r in result])
    masks=np.concatenate([r[3] for r in result]); offsets=np.cumsum([0]+[len(r[3]) for r in result])
    assert np.array_equal(rows,data['rows']) and feat.shape==(7112,5,72) and np.isfinite(feat).all()
    np.savez_compressed(OUT/'pwave_features.npz',rows=rows,features=feat,counts=counts,window_mask=masks,mask_offsets=offsets)
    receipt={'records':len(rows),'features_shape':list(feat.shape),'finite':True,'paired_window_counts_equal':True,
             'beats':int(counts[:,0].sum()),'fallback_p':int(counts[:,1].sum()),'fallback_offset':int(counts[:,2].sum()),
             'records_under_3_beats':int((counts[:,0]<3).sum()),'valid_window_fraction':float(masks.mean()) if len(masks) else None,
             'lead_order':['II','aVF=II-I/2','V1','V2']}
    (OUT/'feature_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
if __name__=='__main__': main()
