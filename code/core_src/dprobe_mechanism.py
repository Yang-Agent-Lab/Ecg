"""INCART annotation-aligned geometry and prespecified mechanism primitives.

The CLI operates on one explicitly named record only; it does not submit the
study's patient bootstrap or a formal mechanism queue.
"""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import config as C
import riemann as R
from features import highpass, detect_r
from stable_features import covariance
from dprobe_features import robust_mean

BEAT_SYMBOLS=set('NLRBAaJSVrFejnE/fQ?')
P_GRID=(0.,.1,.25,.5,.75,.9,1.)

class MeanConvergenceError(RuntimeError):
    def __init__(self,message,diagnostic):
        super().__init__(message);self.diagnostic=diagnostic

def residuals_for_peaks(signal,peaks):
    signal=np.asarray(signal);n=signal.shape[1]; filtered=highpass(signal,n)[C.INDEP_IDX]
    peaks=np.asarray(peaks,dtype=int);peaks=peaks[(peaks>=10)&(peaks+15<=n)]
    if len(peaks)<3:raise ValueError('fewer than three complete W0 beats')
    cov=np.stack([covariance(filtered[:,r-10:r+15]) for r in peaks]);center,diagnostic=robust_mean(cov)
    if diagnostic['status']!='converged':raise MeanConvergenceError('AIRM mean failed to converge',diagnostic)
    res=R.distance_riemann(center,cov)**2
    mi=R.invsqrtm(center);grad=float(np.linalg.norm(R.logm(mi@cov@mi).mean(0)))
    return {'peaks':peaks,'covariances':cov,'center':center,'residual':res,'d_raw':float(res.mean()),'mean_residual':grad,'mean_diagnostic':diagnostic}

def align_annotations(signal,positions,symbols,refine=True):
    """Map labels to annotation centers or an unlabeled ±50 ms local maximum."""
    positions=np.asarray(positions,dtype=int);symbols=np.asarray(symbols)
    if len(positions)!=len(symbols):raise ValueError('annotation positions and types differ')
    filtered=highpass(signal,signal.shape[1])[C.INDEP_IDX];amp=np.sum(np.abs(filtered),axis=0)
    chosen=[];labels=[]
    for pos,label in zip(positions,symbols):
        if str(label) not in BEAT_SYMBOLS:continue
        loc=int(pos)
        if refine:
            lo=max(0,loc-5);hi=min(len(amp),loc+6)
            if hi<=lo:continue
            loc=lo+int(np.argmax(amp[lo:hi]))
        if loc>=10 and loc+15<=len(amp):chosen.append(loc);labels.append(str(label))
    if len(chosen)!=len(set(chosen)):raise ValueError('annotation refinement collision')
    return np.asarray(chosen,dtype=int),np.asarray(labels)

def two_template_curve(normal,ventricular):
    """Exact two-template AIRM curve, including majority-class reversal."""
    delta=float(R.distance_riemann(normal,ventricular));out=[]
    for p in P_GRID:
        center=R.sqrtm(normal)@R.powm(R.invsqrtm(normal)@ventricular@R.invsqrtm(normal),p)@R.sqrtm(normal)
        n=float(R.distance_riemann(center,normal)**2);v=float(R.distance_riemann(center,ventricular)**2)
        out.append({'p':p,'delta2':delta**2,'normal_residual':n,'V_residual':v,'d_raw':(1-p)*n+p*v,'theory':p*(1-p)*delta**2})
    return out

def true_mixes(normal,ventricular,seed=42,k=20,repeats=20):
    """One patient's true N/V covariances; repeats do not create patients."""
    normal=np.asarray(normal);ventricular=np.asarray(ventricular);rng=np.random.default_rng(seed)
    if not len(normal) or not len(ventricular) or repeats>20 or k not in (5,10,20):raise ValueError('missing class or invalid fixed budget')
    n_pool=np.sort(rng.choice(len(normal),min(len(normal),128),replace=False));v_pool=np.sort(rng.choice(len(ventricular),min(len(ventricular),128),replace=False))
    normal=normal[n_pool];ventricular=ventricular[v_pool];result=[]
    for p in P_GRID:
        nv=int(round(p*k));nn=k-nv
        for rep in range(repeats):
            ni=rng.choice(len(normal),size=nn,replace=nn>len(normal));vi=rng.choice(len(ventricular),size=nv,replace=nv>len(ventricular))
            cov=np.concatenate((normal[ni],ventricular[vi]));center,diagnostic=robust_mean(cov)
            if diagnostic['status']!='converged':
                result.append({'status':'failed_nonconvergence','p':p,'actual_p':nv/k,'repeat':rep,'k':k,
                               'N_indices':n_pool[ni].tolist(),'V_indices':v_pool[vi].tolist(),'d_raw':None,'diagnostic':diagnostic})
                continue
            r=R.distance_riemann(center,cov)**2
            result.append({'status':'ok','p':p,'actual_p':nv/k,'repeat':rep,'k':k,'N_indices':n_pool[ni].tolist(),'V_indices':v_pool[vi].tolist(),'d_raw':float(r.mean()),'diagnostic':diagnostic})
    return result

def technical_probe(signal,valid_length,seed=42):
    """Fixed versus redetected peaks, common gain/noise and location jitter."""
    x=np.asarray(signal,dtype=float);rng=np.random.default_rng(seed);f=highpass(x,valid_length)[C.INDEP_IDX];peaks=detect_r(f,valid_length)
    base=residuals_for_peaks(x[:,:valid_length],peaks);results=[]
    for gain in (.5,1.,2.):
        y=x[:,:valid_length]*gain
        for mode in ('fixed','redetected'):
            pk=peaks if mode=='fixed' else detect_r(highpass(y,valid_length)[C.INDEP_IDX],valid_length)
            results.append({'kind':'common_gain','level':gain,'mode':mode,'d_raw':residuals_for_peaks(y,pk)['d_raw']})
    for kind in ('beat_gain','relative_lead_gain'):
        y=x[:,:valid_length].copy()
        if kind=='beat_gain':
            for j,r in enumerate(peaks):
                if r>=10 and r+15<=valid_length:y[:,r-10:r+15]*=(.5 if j%2==0 else 2.)
        else:y[C.INDEP_IDX,:]*=np.linspace(.5,2.,len(C.INDEP_IDX))[:,None]
        for mode in ('fixed','redetected'):
            pk=peaks if mode=='fixed' else detect_r(highpass(y,valid_length)[C.INDEP_IDX],valid_length)
            results.append({'kind':kind,'level':'prespecified_deterministic','mode':mode,'d_raw':residuals_for_peaks(y,pk)['d_raw']})
    power=float(np.mean(x[:,:valid_length]**2))
    for snr in (30,20,10):
        y=x[:,:valid_length]+rng.normal(0,np.sqrt(power/10**(snr/10)),size=(12,valid_length))
        for mode in ('fixed','redetected'):
            pk=peaks if mode=='fixed' else detect_r(highpass(y,valid_length)[C.INDEP_IDX],valid_length)
            results.append({'kind':'white_noise_snr_db','level':snr,'mode':mode,'d_raw':residuals_for_peaks(y,pk)['d_raw']})
    for shift in (-2,-1,1,2):results.append({'kind':'peak_jitter_samples','level':shift,'mode':'fixed','d_raw':residuals_for_peaks(x[:,:valid_length],peaks+shift)['d_raw']})
    return {'seed':seed,'base_d_raw':base['d_raw'],'infinite_snr_d_raw':base['d_raw'],'results':results}

def patient_bootstrap(patient_effects,seed=42,n_bootstrap=2000):
    """Effects are pre-aggregated one value per patient, not per beat/window."""
    x=np.asarray(patient_effects,dtype=float)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all():raise ValueError('at least two finite patient effects required')
    rng=np.random.default_rng(seed);draws=np.mean(x[rng.integers(0,len(x),size=(n_bootstrap,len(x)))],axis=1)
    return {'patients':len(x),'mean':float(x.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist(),'bootstrap':n_bootstrap,'seed':seed}

def patient_residual_summary(windows,seed=42):
    """Pool explicitly labeled N/V residuals within patient before bootstrap."""
    patients={};strata={}
    for w in windows:
        r=np.asarray(w['residual'],float);labels=np.asarray(w['labels']);pid=str(w['patient_number'])
        if r.shape!=labels.shape or not np.isfinite(r).all():raise ValueError('invalid beat residuals')
        group=patients.setdefault(pid,{'N':[],'V':[]})
        group['N'].extend(r[labels=='N']);group['V'].extend(r[labels=='V'])
        p=float(np.mean(labels=='V'));name=pvc_stratum(p);strata[name]=strata.get(name,0)+1
    effects=[];per_patient=[]
    for pid,g in sorted(patients.items()):
        if g['N'] and g['V']:
            effect=float(np.mean(g['V'])-np.mean(g['N']));effects.append(effect)
            per_patient.append({'patient_number':pid,'N_count':len(g['N']),'V_count':len(g['V']),'V_minus_N':effect})
    ci=patient_bootstrap(effects,seed=seed) if len(effects)>=2 else {'status':'NOT_EVALUABLE','patients':len(effects)}
    return {'window_count_by_p_stratum':strata,'patients_with_both_types':per_patient,'patient_bootstrap':ci,
            'sampling_unit':'patient','N_definition':'annotation N only','other_beats':'separate'}

def nonoverlap_window_starts(header):
    """Full 10 s windows; original annotation sampling stays at 257 Hz."""
    if header.fs!=257:raise ValueError('INCART header sampling differs')
    return range(0,header.sig_len-2570+1,2570)

def pvc_stratum(p):
    if p==0:return '0'
    if p<=.1:return '(0,.1]'
    if p<=.5:return '(.1,.5]'
    if p<1:return '(.5,1)'
    if p==1:return '1'
    raise ValueError('invalid PVC fraction')

def iter_record_windows(raw_root,record):
    """Yield every fixed nonoverlapping INCART window, both peak definitions.

    No fold labels, prediction, patient bootstrap, or global accumulator is
    computed here. Exceptions are retained as per-window failure records.
    """
    import wfdb
    stem=Path(raw_root)/record;h=wfdb.rdheader(str(stem));ann=wfdb.rdann(str(stem),'atr')
    patient=[int(m.group(1)) for c in h.comments if (m:=re.search(r'patient\s*(?:number|no\.?|#|id)?\s*[:#]?\s*(\d+)',c,re.I))]
    if len(set(patient))!=1 or h.n_sig!=12 or any(u.lower()!='mv' for u in h.units):raise ValueError('unverified INCART patient or physical metadata')
    order=[list(map(str.upper,h.sig_name)).index(n) for n in ['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']]
    samples=np.asarray(ann.sample);symbols=np.asarray(ann.symbol)
    for start in nonoverlap_window_starts(h):
        common={'record':record,'patient_number':patient[0],'window_start_original_samples':start}
        try:
            segment=wfdb.rdrecord(str(stem),sampfrom=start,sampto=start+2570)
            x=resample_poly(segment.p_signal.T[order],100,257,axis=1)
            keep=(samples>=start)&(samples<start+2570);pos=np.rint((samples[keep]-start)*100/257).astype(int)
            modes={}
            for mode in ('annotation_center','local_refined_50ms'):
                pk,labs=align_annotations(x,pos,symbols[keep],mode!='annotation_center');z=residuals_for_peaks(x,pk)
                if not np.array_equal(z['peaks'],pk):raise ValueError('peak and label alignment changed')
                modes[mode]={**z,'labels':labs,'p_stratum':pvc_stratum(float(np.mean(labs=='V')))}
            yield {**common,'status':'ok','modes':modes}
        except MeanConvergenceError as e:
            yield {**common,'status':'failed','failure':str(e),'diagnostic':e.diagnostic}
        except ValueError as e:
            if str(e)!='fewer than three complete W0 beats':raise
            yield {**common,'status':'failed','failure':str(e)}

def main():
    import wfdb
    p=argparse.ArgumentParser();p.add_argument('--raw-root',required=True);p.add_argument('--record',required=True);p.add_argument('--output',required=True);p.add_argument('--window-start',type=int,default=0);a=p.parse_args()
    root=Path(a.raw_root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    hdr=wfdb.rdheader(str(root/a.record));start=a.window_start
    if start not in nonoverlap_window_starts(hdr):raise ValueError('window start outside fixed nonoverlap grid')
    rec=wfdb.rdrecord(str(root/a.record),sampfrom=start,sampto=start+2570);ann=wfdb.rdann(str(root/a.record),'atr')
    if rec.fs!=257 or rec.n_sig!=12 or any(u.lower()!='mv' for u in rec.units):raise ValueError('unexpected physical metadata')
    target=['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6'];order=[list(map(str.upper,rec.sig_name)).index(n) for n in target]
    y=resample_poly(rec.p_signal.T[order,:],100,257,axis=1);raw=np.asarray(ann.sample);keep=(raw>=start)&(raw<start+2570)
    pos=np.rint((raw[keep]-start)*100/257).astype(int);sym=np.asarray(ann.symbol)[keep]
    patient=[int(m.group(1)) for c in hdr.comments if (m:=re.search(r'patient\s*(?:number|no\.?|#|id)?\s*[:#]?\s*(\d+)',c,re.I))]
    if len(set(patient))!=1:raise ValueError('patient group unknown')
    result={'record':a.record,'patient_number':patient[0],'window_start_original_samples':start,'window_seconds':10,'annotation_timing':'not manually calibrated','reference':'within-window self center','labels':'N and V exact; all other symbols separate','modes':{}}
    arrays={}
    for mode in ('annotation_center','local_refined_50ms'):
        peak,labels=align_annotations(y,pos,sym,refine=(mode!='annotation_center'));z=residuals_for_peaks(y,peak)
        if not np.array_equal(z['peaks'],peak):raise ValueError('peak and label alignment changed')
        arrays[mode+'_covariances']=z['covariances'];arrays[mode+'_residual']=z['residual'];arrays[mode+'_peaks']=peak;arrays[mode+'_labels']=labels
        n_v=int(np.sum(labels=='V'));fraction=n_v/len(peak)
        result['modes'][mode]={'n_beats':len(peak),'N':int(np.sum(labels=='N')),'V':n_v,'other':int(np.sum((labels!='N')&(labels!='V'))),'p_V_among_all_annotated_beats':fraction,'p_stratum':pvc_stratum(fraction),'d_raw':z['d_raw'],'mean_residual':z['mean_residual']}
    np.savez(out/'first_window.npz',**arrays);(out/'probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
