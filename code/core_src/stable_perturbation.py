"""Bounded W0 perturbation checks; shifts are in 100 Hz sampling points."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import config as C
import riemann as R
from features import detect_r, highpass
from stable_protocol import SOURCES, load_data, load_fold
from stable_association import _grade, _ols


def _candidate(x, peaks, offset):
    peaks=np.asarray(peaks)+offset; peaks=peaks[(peaks>=10)&(peaks+15<=x.shape[1])]
    if len(peaks)<3: raise ValueError('fewer than three complete windows')
    beats=np.stack([x[:,p-10:p+15] for p in peaks]); samples=np.concatenate(list(beats),axis=1)
    corr=np.corrcoef(samples); a=np.arctanh(np.clip(corr[0,1],-1+1e-7,1-1e-7)); b=np.arctanh(np.clip(corr[0,7],-1+1e-7,1-1e-7))
    cov=[]
    for beat in beats:
        s=np.cov(beat,bias=False); c=.95*s+.05*np.trace(s)/8*np.eye(8)
        if not np.isfinite(c).all() or np.linalg.eigvalsh(c).min()<=0: raise ValueError('invalid covariance')
        cov.append(c)
    cov=np.stack(cov); center=R.mean_riemann(cov); d=np.mean(R.distance_riemann(center,cov)**2)
    return np.array([a,b,np.log1p(d)])


def run(data,held,output,*,smoke=False,science_approved=False,smoke_groups=None):
    _grade(data,smoke,science_approved); f=load_fold(data,held); t=f['train_indices']; records=data['records']; source=records.source.to_numpy(); groups=records.patient_group.to_numpy()
    n=100 if smoke_groups is None else smoke_groups
    if n!=100 and (not smoke or not 1<=n<=100): raise ValueError('smaller sample only for smoke')
    rng=np.random.default_rng(42); idx=[]
    for s in SOURCES:
        part=t[source[t]==s]
        if not len(part): continue
        unique=np.unique(groups[part]); chosen=rng.permutation(unique)[:n]; idx.extend(part[np.isin(groups[part],chosen)].tolist())
    idx=np.asarray(sorted(idx),int); baseline=[]; shifted={-1:[],1:[]}; failures={-1:0,1:0}; original=[]; equivalence_differences=[]
    for i in idx:
        valid_mask=np.asarray(data['valid_samples'][i],dtype=bool); length=int(valid_mask.sum())
        if not np.array_equal(valid_mask,np.arange(len(valid_mask))<length): raise ValueError('valid samples are not a contiguous prefix')
        x=highpass(np.asarray(data['signals'][i]),length)[C.INDEP_IDX,:length]; peaks=detect_r(x,length)
        try: base=_candidate(x,peaks,0)
        except Exception: base=np.full(3,np.nan)
        baseline.append(base); original.append(np.asarray(data['transformed_geometry'][i])[[0,6,28]])
        for k in (-1,1):
            try:
                window_shift=_candidate(x,peaks,k); peak_shift=_candidate(x,peaks+k,0)
                shifted[k].append(window_shift); equivalence_differences.append(float(np.max(np.abs(window_shift-peak_shift))))
            except Exception: shifted[k].append(np.full(3,np.nan)); failures[k]+=1
    baseline=np.asarray(baseline); original=np.asarray(original); report={}
    for offset in (-1,1):
        altered=np.asarray(shifted[offset]); markers=[]
        for j,name in enumerate(('a','b','d')):
            valid=np.isfinite(baseline[:,j])&np.isfinite(altered[:,j]); corr=spearmanr(baseline[valid,j],altered[valid,j]).statistic if valid.sum()>2 else np.nan
            effects=[]
            for features in (baseline[:,j],altered[:,j]):
                use=(data['masks'][idx,0]==1)&np.isfinite(features)
                try: effects.append(_ols(features[use],data['labels'][idx,0][use],data['rr'][idx,0][use],source[idx][use],groups[idx][use],'A1')['beta'])
                except Exception: effects.append(None)
            markers.append({'marker':name,'n':int(valid.sum()),'median_absolute_change':float(np.median(np.abs(altered[valid,j]-baseline[valid,j]))) if valid.any() else None,'spearman':float(corr) if np.isfinite(corr) else None,'baseline_beta':effects[0],'perturbed_beta':effects[1],'direction_changed':bool(np.sign(effects[0])!=np.sign(effects[1])) if all(v is not None for v in effects) else None})
        report[str(offset)]={'markers':markers,'failure_count':failures[offset],'failure_rate':failures[offset]/len(idx) if len(idx) else None}
    valid=np.isfinite(baseline)&np.isfinite(original)
    if data['admission_grade']=='SCIENCE_READY' and (not valid.all() or np.max(np.abs(baseline-original))>1e-8):
        raise ValueError('SCIENCE_READY features disagree with perturbation definition; obtain data-owner helper')
    descriptors={'heart_rate_bpm':np.asarray(data['rr'])[idx,0],'rr_cv_dimensionless':np.asarray(data['rr'])[idx,3],
                 'qrs_duration_ms':np.asarray(data['morphology'])[idx,0],'lead_I_peak_to_peak_proxy':np.asarray(data['morphology'])[idx,1]}
    associations={}
    for j,name in enumerate(('a','b','d')):
        associations[name]={}
        for desc,vector in descriptors.items():
            keep=np.isfinite(baseline[:,j])&np.isfinite(vector)
            rho=spearmanr(baseline[keep,j],vector[keep]).statistic if keep.sum()>2 else np.nan
            associations[name][desc]={'n':int(keep.sum()),'missing':int((~np.isfinite(vector)).sum()),'spearman':float(rho) if np.isfinite(rho) else None}
    result={'held_source':held,'engineering_only':smoke,'n_records':len(idx),'subset_indices':idx.tolist(),'subset_uses_labels':False,'max_groups_per_training_source':n,'sampling_hz':100,'offset_units':'samples','W0_samples':[-10,15],'operations':['R_peak_shift','window_shift'],'equivalence':'same beat indices shifted by same offset; W0 windows are identical; not independent evidence','equivalence_max_abs_diff':max(equivalence_differences) if equivalence_differences else None,'baseline_cache_max_abs_diff':float(np.max(np.abs(baseline[valid]-original[valid]))) if valid.any() else None,'covariate_descriptives':associations,'qrs':'DWT proxy in ms; missing retained','lead_I_amplitude_unit':'unknown for legacy cache','quality':'not available','results':report}
    out=Path(output); out.mkdir(parents=True,exist_ok=False); (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)); print(json.dumps({'held':held,'n':len(idx),'baseline_cache_max_abs_diff':result['baseline_cache_max_abs_diff']}),flush=True); return result


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--source',choices=SOURCES,required=True); p.add_argument('--output',required=True); p.add_argument('--smoke',action='store_true'); p.add_argument('--smoke-groups',type=int); p.add_argument('--science-approved',action='store_true'); a=p.parse_args(); run(load_data(a.data,allow_legacy=a.smoke),a.source,a.output,smoke=a.smoke,science_approved=a.science_approved,smoke_groups=a.smoke_groups)
