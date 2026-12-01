"""Frozen W0 geometry derivatives; no labels and no fold-level threshold."""
import argparse, hashlib, json, multiprocessing, shutil, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import config as C
import riemann as R
from features import highpass, detect_r
import stable_features
from stable_features import covariance

COLUMNS=('d_airm','d_corr','d_logeuc','d_euclid_rel','amp_logtrace_var','d_q90','rr_rmssd')
_CTX=None

def robust_mean(covariances,tol=1e-7,maxiter=1000):
    """Continue the frozen mean only if its stationarity misses tol.

    The update is an AIRM exponential-map step with an Armijo decrease test.
    A failed line search or iteration cap is reported and never called success.
    """
    cs=np.asarray(covariances,dtype=float);m=R.mean_riemann(cs)
    def state(center):
        mi=R.invsqrtm(center); tangent=R.logm(mi@cs@mi).mean(0)
        return tangent,float(np.linalg.norm(tangent)),float(np.mean(R.distance_riemann(center,cs)**2))
    tangent,norm,obj=state(m);initial_norm=norm;initial_obj=obj;iterations=0;backtracks=0;status='converged' if norm<tol else 'max_iterations'
    for it in range(maxiter):
        if norm<tol:status='converged';break
        step=1.;ms=R.sqrtm(m);accepted=False
        for _ in range(60):
            candidate=ms@R.expm_sym(step*tangent)@ms;candidate=(candidate+candidate.T)/2
            next_t,next_norm,next_obj=state(candidate)
            if np.isfinite(next_obj) and next_obj<=obj-1e-4*step*2*norm*norm:
                accepted=True;break
            step*=.5;backtracks+=1
        if not accepted:status='line_search_failed';break
        m,tangent,norm,obj=candidate,next_t,next_norm,next_obj;iterations=it+1
    if norm<tol:status='converged'
    return m,{'status':status,'iterations':iterations,'backtracks':backtracks,'initial_residual':initial_norm,
              'final_residual':norm,'initial_objective':initial_obj,'final_objective':obj,'tol':tol,'maxiter':maxiter}

def feature_record(signal,valid):
    x=np.asarray(signal);valid=np.asarray(valid,dtype=bool);length=int(valid.sum())
    if x.shape!=(12,1000) or not np.array_equal(valid,np.arange(1000)<length):raise ValueError('invalid signal or non-prefix valid mask')
    filtered=highpass(x,length)[C.INDEP_IDX];peaks=detect_r(filtered,length)
    peaks=peaks[(peaks>=10)&(peaks+15<=length)]
    if len(peaks)<3:raise ValueError('fewer than three complete W0 beats')
    cov=np.stack([covariance(filtered[:,r-10:r+15]) for r in peaks]);center=R.mean_riemann(cov)
    residual=R.distance_riemann(center,cov)**2
    tangent=R.logm(R.invsqrtm(center)@cov@R.invsqrtm(center)).mean(0)
    convergence=float(np.linalg.norm(tangent))
    scales=np.sqrt(np.diagonal(cov,axis1=1,axis2=2));corr=cov/(scales[:,:,None]*scales[:,None,:])
    if np.any(np.linalg.eigvalsh(corr)<=0):raise ValueError('correlation matrix is not positive definite')
    mc=R.mean_riemann(corr); corr_tangent=R.logm(R.invsqrtm(mc)@corr@R.invsqrtm(mc)).mean(0)
    logc=R.logm(cov);mean_cov=cov.mean(0);denom=float(np.sum(mean_cov**2))
    if not denom>0:raise ValueError('nonpositive euclidean scale denominator')
    rri=np.diff(peaks)/100.;rmssd=float(np.sqrt(np.mean(np.diff(rri)**2)))
    values=np.asarray([np.log1p(residual.mean()),np.log1p(np.mean(R.distance_riemann(mc,corr)**2)),
      np.log1p(np.mean(np.sum((logc-logc.mean(0))**2,axis=(1,2)))),
      np.log1p(np.mean(np.sum((cov-mean_cov)**2,axis=(1,2)))/denom),
      np.log1p(np.var(np.log(np.trace(cov,axis1=1,axis2=2)))),np.log1p(np.quantile(residual,.9)),np.log1p(rmssd)])
    if not np.isfinite(values).all():raise ValueError('nonfinite new feature')
    return {'features':values,'peaks':peaks,'residual':residual,'center':center,'covariances':cov,
            'mean_residual':convergence,'corr_mean_residual':float(np.linalg.norm(corr_tangent))}

def _worker(i):
    signals,valid,old=_CTX
    try:
        x=feature_record(signals[i],valid[i]);err=abs(float(x['features'][0])-float(np.log1p(old[i,28])))
        x['old_d_abs_error']=err;x['index']=i
        if err>1e-8:raise ValueError(f'old d mismatch {err}')
        return x
    except Exception as e:return {'index':i,'failure':f'{type(e).__name__}: {e}'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int);a=p.parse_args()
    if not 1<=a.workers<=8:raise ValueError('workers must be 1-8')
    root=Path(a.data_root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);start=time.time()
    if sha(root/'provenance.json')!='472717a5bf751137ad13bdc3ab6e048af3ec90934287251e0515d951ab6bb566':raise ValueError('source provenance differs from frozen data')
    prov=json.loads((root/'provenance.json').read_text())
    for name in ('records.csv','signals.npy','valid_samples.npy','raw_geometry.npy'):
        if sha(root/name)!=prov['files_sha256'][name]:raise ValueError('input identity mismatch '+name)
    global _CTX;_CTX=tuple(np.load(root/f,mmap_mode='r') for f in ('signals.npy','valid_samples.npy','raw_geometry.npy'))
    n=len(_CTX[0]);n=min(n,a.limit) if a.limit else n
    if n!=8888 and not a.limit:raise ValueError('expected 8888 rows')
    features=np.full((n,7),np.nan);centers=np.full((n,8,8),np.nan);offsets=[0];residuals=[];peaks=[];covariances=[];fail=[];diagnostics=[]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for k,x in enumerate(pool.map(_worker,range(n),chunksize=4)):
            if 'failure' in x:
                fail.append(x); offsets.append(offsets[-1]);diagnostics.append({'index':k,'status':'failed','failure':x['failure']})
                if x['failure'].startswith('ValueError: old d mismatch'):raise ValueError(x['failure'])
            else:
                features[k]=x['features'];centers[k]=x['center'];residuals.extend(x['residual']);peaks.extend(x['peaks']);covariances.extend(x['covariances']);offsets.append(len(residuals))
                diagnostics.append({key:x[key] for key in ('index','mean_residual','corr_mean_residual','old_d_abs_error')})
            if (k+1)%250==0 or k+1==n:print(json.dumps({'processed':k+1,'total':n,'failed':len(fail)}),flush=True)
    if a.limit:
        import pandas as pd
        pd.read_csv(root/'records.csv').iloc[:n].to_csv(out/'records.csv',index=False)
    else:shutil.copyfile(root/'records.csv',out/'records.csv')
    for name,val in [('features',features),('centers',centers),('beat_offsets',np.asarray(offsets,dtype=np.int64)),('beat_residual',np.asarray(residuals,dtype=np.float64)),('beat_peaks',np.asarray(peaks,dtype=np.int64)),('beat_covariances',np.asarray(covariances,dtype=np.float64).reshape(-1,8,8))]:np.save(out/(name+'.npy'),val)
    (out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2));(out/'failures.json').write_text(json.dumps(fail,indent=2))
    residual_bad=sum(x.get('mean_residual',0)>=1e-7 or x.get('corr_mean_residual',0)>=1e-7 for x in diagnostics)
    grade='ENGINEERING_SMOKE' if a.limit else ('PARTIAL_NONCONVERGENCE_REVIEW_REQUIRED' if residual_bad else 'D_PROBE_FEATURES_SELF_CHECKED_REVIEW_PENDING')
    source_sha={'dprobe_features.py':sha(Path(__file__)),'stable_features.py':sha(Path(stable_features.__file__))};source_sha.update({f:sha(Path(__file__).with_name(f)) for f in ('riemann.py','features.py','config.py')})
    info={'grade':grade,'rows':n,'columns':COLUMNS,'source_provenance_sha256':sha(root/'provenance.json'),'failures':len(fail),'nonconverged_diagnostics_ge_1e-7':residual_bad,'max_old_d_abs_error':max((x.get('old_d_abs_error',0) for x in diagnostics),default=0),'elapsed_seconds':time.time()-start,'source_sha256':source_sha,'files_sha256':{f.name:sha(f) for f in out.iterdir() if f.is_file()},'serial_parallel_check':'pending'}
    (out/'provenance.json').write_text(json.dumps(info,indent=2,allow_nan=False));print(json.dumps(info),flush=True)
if __name__=='__main__':main()
