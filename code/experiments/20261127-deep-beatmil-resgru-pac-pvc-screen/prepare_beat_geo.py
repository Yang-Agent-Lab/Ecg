import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import sosfiltfilt

ROOT=Path('<SERVER_CODE_ROOT>')
OUT=ROOT/'.scratch/20261127-deep-beatmil-resgru-pac-pvc-screen'
C=ROOT/'.scratch/20261127-crossband-spd-and-geodesic-inflection-6seed'
J=ROOT/'.scratch/20261127-subband25-pure-metric-and-learnable-w-6seed'
N=ROOT/'.scratch/20261127-pac-dualwindow-beatmil-screen'
sys.path.insert(0,str(C))
import extract_features_batch_c as c

def extract(arg):
    i,wave,valid,peaks,mask=arg
    raw=np.asarray(wave[c.phcm.prior.SELECT,:valid],dtype=np.float64)
    filtered=[sosfiltfilt(s,raw,axis=-1) for s in c.SOSS[:2]]
    ok=mask & (peaks>=10) & (peaks+15<=valid)
    cov=[]
    for p in peaks[ok]:
        z=np.concatenate([c.win(f,int(p),-10,15) for f in filtered])
        a=c.shrink(z); a[:8,8:]=0; a[8:,:8]=0; cov.append(a)
    return i,ok,np.asarray(cov).reshape(-1,16,16)

def features(cov,w):
    n=len(cov); out=np.zeros((2,n,6),np.float64)
    if n<2: return out
    mats=w.T@cov@w+1e-6*np.eye(8)
    prev=[None,None]
    for k in range(n):
        ref=(mats.sum(axis=0)-mats[k])/(n-1)
        ir=c.symfun(ref,lambda x:x**-.5)
        z=c.sym(ir@mats[k]@ir); ev,u=np.linalg.eigh(z)
        assert np.all(ev>0)
        for j,vals in enumerate((np.log(ev),ev-1)):
            mat=(u*vals)@u.T
            out[j,k,:5]=[np.linalg.norm(mat,'fro'),vals.min(),vals.max(),vals.min()+vals.max(),np.log(ev.max()/ev.min())]
            if k: out[j,k,5]=np.linalg.norm(mat-prev[j],'fro')
            prev[j]=mat
    return out

def main():
    d=c.mt4.load_tv_data_with_4tasks(ROOT)
    assert len(d['rows'])==7112 and set(d['role']) <= {'T','V'}
    with np.load(N/'dual_windows_tv.npz') as a:
        assert np.array_equal(a['rows'],d['rows'])
        peaks=a['peaks'].copy(); mask=a['beat_mask'].copy()
    with np.load(J/'features_part1.npz') as a:
        assert np.array_equal(a['rows'],d['rows']) and np.array_equal(a['role'],d['role'])
        ws=a['projection_W'].copy(); folds=a['fold_names'].copy()
    lengths=np.sum(d['valid_mask'],axis=1).astype(int)
    with ProcessPoolExecutor(max_workers=12) as pool:
        records=list(pool.map(extract,((i,d['wave'][i],lengths[i],peaks[i],mask[i]) for i in range(len(mask))),chunksize=8))
    geo_valid=np.stack([r[1] for r in records]); result=np.zeros((2,3,len(mask),24,6),np.float32)
    for i,valid,cov in records:
        for f,w in enumerate(ws):
            v=features(cov,w)
            result[0,f,i,valid,:]=v[0]; result[1,f,i,valid,:]=v[1]
    # Compare identical peak positions, not just counts, against J's original extraction.
    with np.load(J/'development_beat_matrices.npz') as j:
        offsets=j['offsets']; saved=j['cov']; checked=0; maxerr=0.
        for i in range(len(mask)):
            if not mask[i].any() or not np.array_equal(mask[i],geo_valid[i]): continue
            original=c.extract_record((i,d['wave'][i],d['valid_mask'][i]))
            original_peaks=original[4]; js=saved[offsets[i]:offsets[i+1]]
            positions={int(p):k for k,p in enumerate(original_peaks)}
            selected=peaks[i,mask[i]]
            if not all(int(p) in positions for p in selected): continue
            expected=js[[positions[int(p)] for p in selected]]
            err=float(np.max(np.abs(records[i][2]-expected))); maxerr=max(maxerr,err); checked+=1
            if checked==20: break
    assert checked==20 and maxerr<1e-10 and np.isfinite(result).all()
    # Normalize each fold using only non-target source training beats.
    for f,held in enumerate(folds):
        train=(d['role']=='T') & (d['source']!=held)
        for method in range(2):
            a=result[method,f]; sample=a[train][geo_valid[train]]
            mean=sample.mean(0); std=sample.std(0); std=np.where(std<1e-8,1.,std)
            a[geo_valid]=(a[geo_valid]-mean)/std
    assert np.isfinite(result).all() and not np.any(result[:,:,~geo_valid,:])
    np.savez_compressed(OUT/'beat_geo_aligned.npz',rows=d['rows'],beat_mask=mask,geo_valid=geo_valid,beat_riem=result[0],beat_euc=result[1],fold_names=folds)
    receipt={'records':len(mask),'beats':int(mask.sum()),'valid_beats':int(geo_valid.sum()),'coverage':float(geo_valid.sum()/mask.sum()),'beat_mask_equal':True,'finite':True,'checked_records':checked,'max_batch_j_error':maxerr,'passed':True}
    (OUT/'geo_smoke.json').write_text(json.dumps(receipt,indent=2)+'\n'); print(json.dumps(receipt),flush=True)
if __name__=='__main__': main()
