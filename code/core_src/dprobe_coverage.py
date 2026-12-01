"""CPSC whole-record windows with frozen F10/C0/C3; no fitting or labels per beat."""
import argparse
import csv
import hashlib
import json
import time
import tarfile
import zipfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
import wfdb
import stable_models
import explore_models
from scipy.io import whosmat
from scipy.signal import resample_poly
from scipy.special import expit
from stable_features import extract_record
from stable_models import StableModel
from stable_protocol import load_data, load_fold
from stable_evaluate import score_metrics
from stable_train import tv_identity
from stable_association import _tv_identity

LEADS=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
TOL=1e-6


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def window_starts(n):
    if n<=1000:return [0]
    starts=list(range(0,n-999,1000));last=n-1000
    if starts[-1]!=last:starts.append(last)
    return starts


def read_raw(stem):
    record=wfdb.rdrecord(str(stem))
    if len(record.sig_name)!=12 or any(str(u).strip().lower()!='mv' for u in record.units):raise ValueError('invalid raw lead/unit identity')
    lookup={str(k).lower():i for i,k in enumerate(record.sig_name)}
    if len(lookup)!=12 or any(k.lower() not in lookup for k in LEADS):raise ValueError('lead names mismatch')
    x=record.p_signal.T[[lookup[k.lower()] for k in LEADS]]
    if not np.isfinite(x).all():raise ValueError('raw nonfinite waveform')
    ratio=Fraction(100,1)/Fraction(record.fs).limit_denominator(1000)
    if ratio!=1:x=resample_poly(x,ratio.numerator,ratio.denominator,axis=-1)
    return x.astype(np.float32),float(record.sig_len/record.fs)


def one_window(signal,start):
    length=min(1000,signal.shape[1]-start); x=np.zeros((12,1000),np.float32);x[:,:length]=signal[:,start:start+length]
    valid=np.arange(1000)<length
    return x,valid


def _lr_score(entry,feat):
    x=np.r_[feat['rr'],feat['morphology'], ([np.log1p(feat['raw_geometry'][28])] if entry['geometry_indices'] else [])].astype(float)
    tr=entry['preprocessing'];fill=np.asarray(tr['fill']); missing=(~np.isfinite(x)).astype(float)
    z=np.r_[np.where(np.isfinite(x),x,fill),missing];z=(z-np.asarray(tr['mean']))/np.asarray(tr['sd'])
    return float(expit(z @ np.asarray(entry['coef'])[0]+entry['intercept'][0]))


class FrozenF10:
    def __init__(self,path,device):
        self.device=device;self.checkpoint=torch.load(path,map_location=device,weights_only=False)
        self.model=StableModel('F10').to(device);self.model.load_state_dict(self.checkpoint['model_state']);self.model.eval()
    def score(self,x,valid,feat):
        c=self.checkpoint;device=self.device
        signal=torch.tensor(x[None],device=device);mean=torch.tensor(c['signal_mean'],dtype=torch.float32,device=device)[None,:,None];std=torch.tensor(c['signal_std'],dtype=torch.float32,device=device)[None,:,None]
        rr=np.asarray(feat['rr'],float);rr=(np.where(np.isfinite(rr),rr,c['extra_fill'])-c['extra_mean'])/c['extra_std']
        d={'x':(signal-mean)/std,'valid_samples':torch.tensor(valid[None],device=device),
           'window_masks':torch.tensor(feat['window_masks'][None],device=device),'rr':torch.tensor(rr[None],dtype=torch.float32,device=device)}
        with torch.no_grad():return torch.sigmoid(self.model(d))[0].cpu().numpy()

    def score_cached_batch(self,data,indices):
        c=self.checkpoint;device=self.device
        signal=torch.tensor(np.array(data['signals'][indices],dtype=np.float32,copy=True),device=device)
        mean=torch.tensor(c['signal_mean'],dtype=torch.float32,device=device)[None,:,None];std=torch.tensor(c['signal_std'],dtype=torch.float32,device=device)[None,:,None]
        rr=np.asarray(data['rr'][indices],float);rr=(np.where(np.isfinite(rr),rr,c['extra_fill'])-c['extra_mean'])/c['extra_std']
        d={'x':(signal-mean)/std,'valid_samples':torch.tensor(np.array(data['valid_samples'][indices],copy=True),device=device),
           'window_masks':torch.tensor(np.array(data['window_masks'][indices],copy=True),device=device),'rr':torch.tensor(rr,dtype=torch.float32,device=device)}
        with torch.no_grad():return torch.sigmoid(self.model(d)).cpu().numpy()


def _write(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def length_matched_sensitivity(aggregates, thresholds):
    """One fixed seed-42 within-class match across three window-count strata."""
    def stratum(row):
        return 'one_window' if row['window_count']==1 else 'two_windows' if row['window_count']==2 else 'three_or_more'
    strata=('one_window','two_windows','three_or_more'); rng=np.random.default_rng(42)
    pools={(label,s):[r for r in aggregates if r['weak_label_mask']==1 and r['weak_record_label']==label
                      and stratum(r)==s and all(r[m+'_'+a] is not None for m in ('F10','C0','C3') for a in ('first','mean','max','q90'))]
           for label in (0,1) for s in strata}
    counts={f'{label}:{s}':len(pools[label,s]) for label in (0,1) for s in strata}
    if any(not v for v in pools.values()):
        return {'status':'NOT_EVALUABLE_MISSING_CLASS_IN_STRATUM','seed':42,'pool_counts':counts},[],[]
    chosen=[]
    for label in (0,1):
        take=min(len(pools[label,s]) for s in strata)
        for s in strata:
            pool=pools[label,s]
            for j in rng.choice(len(pool),size=take,replace=False):
                row=pool[int(j)];chosen.append((row,s,label,take/len(pool)))
    membership=[{'row_index':r['row_index'],'stratum':s,'weak_record_label':label,'inclusion_probability':prob,
                 'aggregation_status':r['aggregation_status'],'seed':42} for r,s,label,prob in chosen]
    metrics=[]
    for s in (*strata,'all_matched'):
        selected=[r for r,group,_,_ in chosen if s=='all_matched' or group==s]
        y=np.asarray([r['weak_record_label'] for r in selected])
        for method in ('F10','C0','C3'):
            for agg in ('first','mean','max','q90'):
                p=np.asarray([r[method+'_'+agg] for r in selected]); th=thresholds[method]
                for rule in ('f1','spec95'):
                    result=score_metrics(y,p,th[rule],th.get('threshold_status',{}).get(rule),th.get('threshold_reason',{}).get(rule))
                    metrics.append({'stratum':s,'method':method,'aggregation':agg,'threshold_rule':rule,
                                    'partial_records':sum(r['aggregation_status']!='complete' for r in selected),**result})
    return {'status':'completed','seed':42,'pool_counts':counts,'n_matched':len(chosen),
            'rule':'within each weak-label class sample equal count from each window-count stratum; no threshold tuning'},membership,metrics


def run(data_path,stage_path,a_root,q_root,out,*,device='cuda:0',phase='first',first_receipt=None,limit=None,archives=()):
    begin=time.perf_counter();data=load_data(data_path);stage=Path(stage_path);out=Path(out)
    if data['admission_grade']!='SCIENCE_READY':raise ValueError('admitted three-source data required')
    fold=load_fold(data,'CPSC');indices=np.asarray(fold['evaluation_indices']);records=data['records']
    if len(indices)!=2991:raise ValueError('expected fixed CPSC cohort of 2991')
    if phase not in ('first','full','smoke'):raise ValueError('unknown phase')
    if limit is not None and not 1<=limit<=len(indices):raise ValueError('invalid engineering smoke limit')
    if phase=='smoke' and (limit is None or limit>4):raise ValueError('window smoke requires an explicit limit at most 4')
    if phase=='full' and limit is not None:raise ValueError('full analysis cannot use a smoke limit')
    if phase=='full':
        if not first_receipt or limit is not None:raise ValueError('full run requires complete first-window receipt')
        first=json.loads(Path(first_receipt).read_text())
        if first.get('status')!='FIRST_WINDOW_PASS' or first.get('verified')!=2991 or first.get('data_provenance_sha256')!=sha(Path(data_path)/'provenance.json') or first.get('source_sha256')!=sha(__file__):
            raise ValueError('first-window receipt does not cover this exact input/source')
    out.mkdir(parents=True,exist_ok=False)
    fit_root=stage.parent/'stage-CPSCfit-20261106-r1';lrfit=json.loads((fit_root/'E2_fit'/'fit.json').read_text())
    if sha(fit_root/'E2_fit'/'fit.json')!=(fit_root/'E2_fit'/'fit.sha256').read_text().strip():raise ValueError('frozen LR identity mismatch')
    f10path=fit_root/'neural'/'F10'/'best.pt';f10result=json.loads((fit_root/'neural'/'F10'/'result.json').read_text())
    if sha(f10path)!=f10result['checkpoint_sha256']:raise ValueError('frozen F10 checkpoint mismatch')
    if tv_identity(data,fold['train_indices'],fold['inner_val_indices'])!=f10result['tv_identity']:raise ValueError('frozen T/V identity mismatch')
    if _tv_identity(data,fold['train_indices'],fold['inner_val_indices'])!=lrfit['tv_identity']:raise ValueError('frozen LR T/V identity mismatch')
    if lrfit['subsets']['C0']['geometry_indices']!=[] or lrfit['subsets']['C3']['geometry_indices']!=[28]:raise ValueError('frozen C0/C3 definition mismatch')
    model=FrozenF10(f10path,device)
    contract=model.checkpoint.get('fit_contract',{})
    if contract.get('tv_identity')!=f10result['tv_identity'] or contract.get('thresholds')!=f10result['thresholds']:
        raise ValueError('frozen F10 contract mismatch')
    for module in (stable_models,explore_models):
        if contract.get('source_sha256',{}).get(Path(module.__file__).name)!=sha(module.__file__):raise ValueError('frozen F10 source mismatch')
    saved={}
    for name,path in [('F10',stage/'held-CPSC-evaluate'/'F10'/'E_predictions.npz'),('C0',stage/'analysis'/'E2_CPSC'/'C0_E.npz'),('C3',stage/'analysis'/'E2_CPSC'/'C3_E.npz')]:
        with np.load(path,allow_pickle=False) as f:
            ix=np.asarray(f['indices']);scores=np.asarray(f['scores'])
            if not np.array_equal(ix,indices):raise ValueError('frozen E order mismatch '+name)
            saved[name]=(dict(zip(map(int,ix),range(len(ix)))),scores)
    frozen_prediction_sha={name:sha(path) for name,path in [('F10',stage/'held-CPSC-evaluate'/'F10'/'E_predictions.npz'),('C0',stage/'analysis'/'E2_CPSC'/'C0_E.npz'),('C3',stage/'analysis'/'E2_CPSC'/'C3_E.npz')]}
    if phase=='full' and (first.get('f10_checkpoint_sha256')!=sha(f10path) or first.get('lr_fit_sha256')!=sha(fit_root/'E2_fit'/'fit.json') or first.get('frozen_prediction_sha256')!=frozen_prediction_sha):
        raise ValueError('frozen models or first predictions changed after first-window receipt')
    rows=[];failed=[];passed=0; audit=[];f10_batches={}
    if limit is None: selected=indices
    else:
        # Engineering smoke explicitly samples both raw naming families without labels.
        ids=records.iloc[indices]['record_id'].astype(str).to_numpy()
        a=indices[np.char.startswith(ids.astype(str),'A')];q=indices[np.char.startswith(ids.astype(str),'Q')]
        na=(limit+1)//2;selected=np.r_[a[:na],q[:limit-na]]
    for index in selected:
        row=records.iloc[index];rid=str(row.record_id); rawroot=Path(a_root) if rid.startswith('A') else Path(q_root) if rid.startswith('Q') else None
        base={'row_index':int(index),'record_id':rid,'patient_group':str(row.patient_group),'weak_record_label':int(data['labels'][index,0]),
              'weak_label_mask':int(data['masks'][index,0]),'beat_truth':'unknown'}
        try:
            if rawroot is None:raise ValueError('unknown CPSC source')
            stem=rawroot/rid/rid
            if sha(str(stem)+'.hea')!=str(row.header_sha256):raise ValueError('raw header SHA mismatch')
            if str(row.source_identity_evidence)!='restored_file_sha256:'+sha(str(stem)+'.mat'):raise ValueError('raw signal SHA mismatch')
            signal,duration=read_raw(stem)
            mat=whosmat(str(stem)+'.mat');extras=[p.suffix for p in stem.parent.iterdir() if p.name.startswith(rid+'.') and p.suffix not in ('.mat','.hea')]
            comments=[line for line in Path(str(stem)+'.hea').read_text(errors='replace').splitlines() if line.startswith('#')]
            comment_keys=sorted({line[1:].split(':',1)[0].strip() if ':' in line else 'unstructured' for line in comments})
            audit.append({'row_index':int(index),'mat_variables':'|'.join(name for name,*_ in mat),'other_suffixes':'|'.join(sorted(extras)),
                          'header_comments_present':len(comments),'header_comment_keys':'|'.join(comment_keys),
                          'header_annotation_keyword_present':any(any(k in line.lower() for k in ('annotation','beat','rpeak','r-peak')) for line in comments),
                          'beat_annotation_status':'unknown_unless_independently_verified'})
            starts=window_starts(signal.shape[1]); starts=starts[:1] if phase=='first' else starts
            first_ok=False
            for number,start in enumerate(starts):
                entry={**base,'window_index':number,'window_start':start,'raw_duration_seconds':duration,'window_count':len(window_starts(signal.shape[1])),'status':'failed'}
                try:
                    x,valid=one_window(signal,start);entry['valid_frames']=int(valid.sum());feat=extract_record(x,valid)
                    scores={'F10':None if number==0 else model.score(x,valid,feat),'C0':_lr_score(lrfit['subsets']['C0'],feat),'C3':_lr_score(lrfit['subsets']['C3'],feat)}
                    if number==0:
                        if not np.array_equal(x,np.asarray(data['signals'][[index]])[0]) or not np.array_equal(valid,np.asarray(data['valid_samples'][index])):raise ValueError('first waveform or valid mask mismatch')
                        for key in ('rr','morphology','raw_geometry','window_masks'):
                            if not np.allclose(np.asarray(feat[key]),np.asarray(data[key][index]),rtol=TOL,atol=TOL,equal_nan=True):raise ValueError('first feature mismatch '+key)
                        if not np.array_equal(np.asarray(feat['rr']),np.asarray(data['rr'][index]),equal_nan=True) or not np.array_equal(feat['window_masks'],data['window_masks'][index]):raise ValueError('F10 first inputs not bitwise equal')
                        position=saved['F10'][0][int(index)];batch=position//128
                        if batch not in f10_batches:
                            batch_indices=indices[batch*128:(batch+1)*128]
                            predicted=model.score_cached_batch(data,batch_indices)
                            if not np.array_equal(predicted,saved['F10'][1][batch*128:batch*128+len(batch_indices)]):raise ValueError('F10 original-batch predictions not bitwise equal')
                            f10_batches[batch]=predicted
                        scores['F10']=f10_batches[batch][position%128]
                        for name,score in scores.items():
                            mapping,old=saved[name]
                            if int(index) not in mapping:raise ValueError('first score index missing '+name)
                            reference=old[mapping[int(index)]]; compare=score if name=='F10' else np.asarray(score)
                            if not np.allclose(compare,reference,rtol=TOL,atol=TOL,equal_nan=False):raise ValueError('first frozen score mismatch '+name)
                        first_ok=True
                    entry.update(status='ok',valid_frames=int(valid.sum()),F10=float(scores['F10'][0]),C0=scores['C0'],C3=scores['C3'],
                                 F10_all=json.dumps(scores['F10'].tolist()),complete_beats=int(feat['complete_beats']),morphology_failure=feat['morphology_failure'])
                except Exception as exc:
                    entry.update(reason=f'{type(exc).__name__}: {exc}');failed.append(entry)
                rows.append(entry)
            if first_ok:passed+=1
        except Exception as exc:
            failed.append({**base,'status':'failed','reason':f'{type(exc).__name__}: {exc}'})
            rows.append({**base,'window_index':0,'window_start':0,'status':'failed','reason':f'{type(exc).__name__}: {exc}'})
        if (len(audit)%100==0 and len(audit)) or len(audit)==len(selected):print(json.dumps({'phase':phase,'processed':len(audit),'first_passed':passed,'failures':len(failed)}),flush=True)
    _write(out/'windows.csv',rows);_write(out/'failures.csv',failed);_write(out/'raw_annotation_inventory.csv',audit)
    if phase in ('full','smoke'):
        by_record=defaultdict(list)
        for row in rows:by_record[row['row_index']].append(row)
        aggregates=[]
        for index in selected:
            windows=by_record[int(index)]; good=[r for r in windows if r['status']=='ok'];first=next((r for r in good if r['window_index']==0),None)
            meta=records.iloc[index];item={'row_index':int(index),'record_id':str(meta.record_id),'patient_group':str(meta.patient_group),
                'weak_record_label':int(data['labels'][index,0]),'weak_label_mask':int(data['masks'][index,0]),'beat_truth':'unknown',
                'raw_duration_seconds':windows[0].get('raw_duration_seconds'),
                'window_count':len(windows),'window_success':len(good),'window_failures':len(windows)-len(good),
                'aggregation_status':'complete' if len(good)==len(windows) and first else 'partial'}
            for method in ('F10','C0','C3'):
                values=np.asarray([r[method] for r in good],float)
                item[method+'_first']=first[method] if first else None
                for agg,fun in (('mean',np.mean),('max',np.max),('q90',lambda v:np.quantile(v,.9))):
                    item[method+'_'+agg]=float(fun(values)) if len(values) else None
            aggregates.append(item)
        _write(out/'record_aggregates.csv',aggregates)
        metrics=[];strata=[]
        thresholds={'F10':f10result['thresholds'][0], 'C0':lrfit['subsets']['C0']['thresholds'], 'C3':lrfit['subsets']['C3']['thresholds']}
        for method in ('F10','C0','C3'):
            for agg in ('first','mean','max','q90'):
                eligible=[r for r in aggregates if r['weak_label_mask']==1 and r[method+'_'+agg] is not None]
                y=np.array([r['weak_record_label'] for r in eligible]);p=np.array([r[method+'_'+agg] for r in eligible])
                for rule in ('f1','spec95'):
                    t=thresholds[method];m=score_metrics(y,p,t[rule],t.get('threshold_status',{}).get(rule),t.get('threshold_reason',{}).get(rule))
                    metrics.append({'method':method,'aggregation':agg,'threshold_rule':rule,'partial_records':sum(r['aggregation_status']!='complete' for r in eligible),**m})
                for label,condition in (('one_window',lambda r:r['window_count']==1),('two_windows',lambda r:r['window_count']==2),('three_or_more',lambda r:r['window_count']>=3),
                                        ('duration_le_10s',lambda r:r['raw_duration_seconds'] is not None and r['raw_duration_seconds']<=10),
                                        ('duration_10_to_30s',lambda r:r['raw_duration_seconds'] is not None and 10<r['raw_duration_seconds']<=30),
                                        ('duration_gt_30s',lambda r:r['raw_duration_seconds'] is not None and r['raw_duration_seconds']>30)):
                    subset=[r for r in eligible if condition(r)];neg=[r for r in subset if r['weak_record_label']==0];threshold=thresholds[method]['f1']
                    strata.append({'method':method,'aggregation':agg,'window_count_stratum':label,'n':len(subset),'n_negative':len(neg),
                                   'false_positives_at_frozen_f1':sum(r[method+'_'+agg]>=threshold for r in neg) if threshold is not None else None,
                                   'threshold':threshold,'weak_record_label_only':True})
        _write(out/'aggregation_metrics.csv',metrics);_write(out/'window_count_strata.csv',strata)
        matching,matched_records,matched_metrics=length_matched_sensitivity(aggregates,thresholds)
        (out/'matched_sensitivity.json').write_text(json.dumps(matching,indent=2,allow_nan=False))
        _write(out/'matched_records.csv',matched_records);_write(out/'matched_metrics.csv',matched_metrics)
        rng=np.random.default_rng(42);review=[]
        for label,wanted in ((1,20),(0,10)):
            pool=[r for r in aggregates if r['weak_label_mask']==1 and r['weak_record_label']==label and r['window_count']>1]
            count=min(wanted,len(pool));chosen=rng.choice(len(pool),size=count,replace=False) if count else []
            for j in chosen:
                r=pool[int(j)];review.append({'row_index':r['row_index'],'record_id':r['record_id'],'stratum':'long_PVC_positive' if label else 'long_negative',
                    'pool_size':len(pool),'sample_size':count,'inclusion_probability':count/len(pool),'seed':42,'beat_truth':'unknown'})
        _write(out/'probability_review_sample.csv',review)
        candidates=[r for r in aggregates if r['F10_first'] is not None and r['F10_max'] is not None]
        candidates.sort(key=lambda r:(-abs(r['F10_max']-r['F10_first']),r['row_index']))
        _write(out/'disagreement_exploratory.csv',[{'row_index':r['row_index'],'record_id':r['record_id'],'F10_first':r['F10_first'],
               'F10_max':r['F10_max'],'selection':'largest_absolute_max_minus_first','beat_truth':'unknown'} for r in candidates[:30]])
    archive_audit=[]
    for path in archives:
        path=Path(path)
        try:
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as z: names=z.namelist()
            elif tarfile.is_tarfile(path):
                with tarfile.open(path) as t: names=t.getnames()
            else:raise ValueError('unrecognized archive')
            matches=[name for name in names if Path(name).suffix.lower() in ('.atr','.ann','.qrs','.ecg')]
            archive_audit.append({'path':str(path),'sha256':sha(path),'entry_count':len(names),'candidate_annotation_paths':matches,'status':'INSPECTED; annotation content requires independent verification'})
        except Exception as exc:archive_audit.append({'path':str(path),'status':'FAILED','reason':f'{type(exc).__name__}: {exc}'})
    summary={'phase':phase,'status':('FIRST_WINDOW_PASS' if phase=='first' and len(selected)==2991 and passed==2991 and not failed else
                                     'SMOKE_FIRST_WINDOW_PASS' if phase=='first' and limit is not None and passed==len(selected) and not failed else
                                     'FIRST_WINDOW_INCOMPLETE' if phase=='first' else
                                     'SMOKE_WINDOWS_COMPLETE' if phase=='smoke' and passed==len(selected) and not failed else
                                     'completed' if phase=='full' and passed==2991 and not failed else 'partial'),
             'engineering_smoke':limit is not None,'selected':len(selected),'verified':passed,'failures':len(failed),
             'data_provenance_sha256':sha(Path(data_path)/'provenance.json'),'source_sha256':sha(__file__),
             'f10_checkpoint_sha256':sha(f10path),'lr_fit_sha256':sha(fit_root/'E2_fit'/'fit.json'),
             'frozen_prediction_sha256':frozen_prediction_sha,
             'archive_audit':archive_audit if archives else 'unknown_archive_not_supplied',
             'first_tolerance_atol':TOL,'first_tolerance_rtol':TOL,'first_waveform':'bitwise',
             'F10_first_rule':'bitwise raw-window/RR/window-mask match to cache; then recompute with original 128-record batch and require bitwise saved scores',
             'beat_truth':'unknown','true_CPSC_PVC_coverage':'unknown','elapsed_seconds':time.perf_counter()-begin}
    (out/'receipt.json').write_text(json.dumps(summary,indent=2,allow_nan=False));return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--stage',required=True);p.add_argument('--a-root',required=True);p.add_argument('--q-root',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--phase',choices=('first','full','smoke'),default='first');p.add_argument('--first-receipt');p.add_argument('--limit',type=int);p.add_argument('--archive',action='append',default=[])
    a=p.parse_args();result=run(a.data,a.stage,a.a_root,a.q_root,a.out,device=a.device,phase=a.phase,first_receipt=a.first_receipt,limit=a.limit,archives=a.archive)
    print(json.dumps(result),flush=True)
    if result['status'] not in ('FIRST_WINDOW_PASS','SMOKE_FIRST_WINDOW_PASS','SMOKE_WINDOWS_COMPLETE','completed'):raise SystemExit(1)
