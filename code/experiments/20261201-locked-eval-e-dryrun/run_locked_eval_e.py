#!/usr/bin/env python3
"""Incomplete, fail-closed development selection preflight; no inference yet."""
import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

BASE = Path('<SERVER_DATA_ROOT>')
DATA = BASE / '01_core_datasets/data-science-three-source-20261106-v1'
SPLITS = Path('<SERVER_CODE_ROOT>/execution/pvc-sourcewise-development-20261116-v1/splits')
PREP = BASE / '06_locked_eval_e/prep'
SHEET = PREP / '20261201-locked-eval-e-sealed-prediction-sheet.md'
STAGE3 = PREP / 'stage3_freeze/frozen_stage3_params.pt'
TEMPERATURES = PREP / 'dryrun/bigru_baseline_temperatures.json'
HA = ('dual_no_riem_sham','unified_strong_base_disagree_arb','unified_euc_matched','unified_riem_shuffled')
JA = ('riem_base_riem_local','euc_base_riem_local','euc_base_euc_local','riem_base_euc_local')
CONFIG = {HA[1]:('h_riem','e_riem'), HA[2]:('h_euc','e_euc'), HA[3]:('h_riem','e_shuf'),
          JA[0]:('fixed_w_riem_ref','e_riem'), JA[1]:('fixed_w_euc_exact','e_riem'),
          JA[2]:('fixed_w_euc_exact','e_euc'), JA[3]:('fixed_w_riem_ref','e_euc')}

def frozen_forward(param, x, features):
    import numpy as np
    from scipy.special import expit
    z = x @ param['base_coef'] + param['base_intercept']
    gate = np.column_stack((np.ones(len(x)),np.abs(expit(x[:,0])-expit(x[:,1])),4*expit(z)*(1-expit(z))))
    scaled = (features-param['scaler_mean'])/param['scaler_scale']
    return expit((z+expit(gate@param['gamma'])*param['bound']*np.tanh((scaled@param['beta'])/param['bound']))/param['temperature'])

def sham_forward(param, fm, gru):
    import numpy as np
    from scipy.special import expit, logit
    lg = lambda p: logit(np.clip(p,1e-12,1-1e-12))
    return expit(((1-param['weight_bigru'])*lg(fm)+param['weight_bigru']*lg(gru))/param['temperature'])

def stage3_forward(bundle, stage1, stage2, features, sources):
    import numpy as np
    from scipy.special import logit
    sources=np.asarray(sources); n=len(sources)
    output={a:np.full((6,n,4),np.nan) for a in (*HA,*JA)}
    logodds=lambda p:logit(np.clip(p,1e-12,1-1e-12))
    for held in ('PTB-XL','Chapman-Ningbo','CPSC'):
        ix=np.flatnonzero(sources==held)
        for si,seed in enumerate(range(101,107)):
            pp=bundle['parameters'][held][str(seed)]
            fm=stage1['fm_ft_mt4_only'][si,ix]
            output[HA[0]][si,ix]=sham_forward(pp[HA[0]],fm,stage2['bigru_mt4_base'][si,ix])
            riem=stage2['bigru_mt4_3axis_riem_raw'][si,ix].copy()
            euc=stage2['bigru_mt4_3axis_euc_raw'][si,ix].copy()
            riem[:,0]=stage2['crossband_intra_only'][si,ix]
            euc[:,0]=stage2['crossband_euc_whitened'][si,ix]
            bases={'h_riem':riem,'h_euc':euc}
            for name in ('fixed_w_riem_ref','fixed_w_euc_exact'):
                tmp=stage2['bigru_mt4_3axis_riem_raw'][si,ix].copy()
                tmp[:,0]=stage2[name][si,ix]; bases[name]=tmp
            for arm,(base,local) in CONFIG.items():
                x=np.stack((logodds(fm),logodds(bases[base])),axis=-1)
                for task in range(4):
                    output[arm][si,ix,task]=frozen_forward(pp[arm][task],x[:,task,:],features[local][ix])
    assert all(np.isfinite(a).all() for a in output.values())
    return output

def live_inference(rows, records):
    """Run the frozen models on selected records. Statistical evaluation is separate."""
    import numpy as np
    import torch
    import eval_models_gpu as models
    import eval_features_core_cpu as core
    import eval_mech_and_airm_cpu as mechanism
    rows = np.asarray(rows,dtype=np.int64)
    sources = np.asarray([records[int(i)]['source'] for i in rows])
    signals = np.load(DATA/'signals.npy',mmap_mode='r',allow_pickle=False)[rows]
    masks = np.load(DATA/'valid_samples.npy',mmap_mode='r',allow_pickle=False)[rows]
    bundle = torch.load(STAGE3,map_location='cpu',weights_only=False)
    device = torch.device('cuda:0')
    stage1 = models.run_stage1_gpu(signals,masks,sources,device)
    features = core.extract_core_features_cpu(signals,masks,rows,sources,bundle['projection_W'],bundle['projection_fold_names'])
    mech = mechanism.extract_mech_metrics_cpu(signals,masks)
    e8 = mechanism.run_e8_airm_perturbation_cpu(signals,masks,rows)
    model_features = {}
    for arm, key in (('bigru_mt4_3axis_riem_raw','axis3_riem'),('bigru_mt4_3axis_euc_raw','axis3_euc')):
        model_features[arm] = {s:features[key] for s in ('PTB-XL','Chapman-Ningbo','CPSC')}
    for key in ('crossband_intra_only','crossband_euc_whitened','fixed_w_riem_ref','fixed_w_euc_exact'):
        model_features[key] = {s:features[key] for s in ('PTB-XL','Chapman-Ningbo','CPSC')}
    stage2 = models.run_stage2_heads(stage1,model_features,sources,device)
    probabilities = stage3_forward(bundle,stage1,stage2,features,sources)
    return probabilities,mech,e8,bundle

def bootstrap_group_weights(sources, patient_groups, n_draws=10000, seed=20261201):
    """Return shared source-stratified cluster resampling multiplicities per row."""
    import numpy as np
    sources=np.asarray(sources); patient_groups=np.asarray(patient_groups)
    if len(sources)!=len(patient_groups): raise ValueError('group length mismatch')
    rng=np.random.default_rng(seed)
    result=np.zeros((n_draws,len(sources)),dtype=np.int32)
    for source in np.unique(sources):
        ix=np.flatnonzero(sources==source)
        groups,group_index=np.unique(patient_groups[ix],return_inverse=True)
        sampled=rng.integers(len(groups),size=(n_draws,len(groups)))
        counts=np.zeros((n_draws,len(groups)),dtype=np.int32)
        np.add.at(counts,(np.arange(n_draws)[:,None],sampled),1)
        result[:,ix]=counts[:,group_index]
    return result

def weighted_ap_draws(y, p, mask, weights, batch=256):
    """AP with group weights, handling tied scores as one threshold."""
    import numpy as np
    y=np.asarray(y,dtype=bool); p=np.asarray(p); mask=np.asarray(mask,dtype=bool)
    if y.shape!=p.shape or y.shape!=mask.shape: raise ValueError('AP input shape mismatch')
    order=np.argsort(-p[mask],kind='stable'); yy=y[mask][order]; pp=p[mask][order]
    ends=np.r_[np.flatnonzero(pp[:-1]!=pp[1:]),len(pp)-1] if len(pp) else np.array([],dtype=int)
    out=np.full(len(weights),np.nan)
    if not len(ends): return out
    for start in range(0,len(weights),batch):
        w=np.asarray(weights[start:start+batch,mask][:,order],dtype=float)
        positives=np.cumsum(w*yy,axis=1)[:,ends]; totals=np.cumsum(w,axis=1)[:,ends]
        denom=positives[:,-1]; increments=np.diff(np.c_[np.zeros(len(w)),positives],axis=1)
        precision=np.divide(positives,totals,out=np.zeros_like(positives),where=totals>0)
        out[start:start+len(w)]=np.divide(np.sum(precision*increments,axis=1),denom,out=np.full(len(w),np.nan),where=denom>0)
    return out

def paired_summary(point, draws):
    import numpy as np
    d=np.asarray(draws,dtype=float); d=d[np.isfinite(d)]
    if not len(d): return {'point_diff':float(point),'ci95_low':None,'ci95_high':None,'p_value_two_sided':None,'n_valid_draws':0}
    lo,hi=np.quantile(d,[.025,.975]); p=min(1.,2*min(np.mean(d<=0),np.mean(d>=0)))
    return {'point_diff':float(point),'ci95_low':float(lo),'ci95_high':float(hi),'p_value_two_sided':float(p),'n_valid_draws':len(d)}

def validate_development_predictions(rows, probabilities, labels, valid_mask, pooled):
    """Compare exclusively selected V predictions with historical H and J outputs."""
    import numpy as np
    from sklearn.metrics import average_precision_score
    scratch=BASE/'03_core_batches_scratch'
    h=scratch/'20261127-dual-engine-unified-081-074-6seed'
    j=scratch/'20261127-subband25-pure-metric-and-learnable-w-6seed'
    href=json.loads((h/'summary_20261127_dual_engine_unified.json').read_text())['arms']
    jref=json.loads((j/'part1_dual_2x2_summary.json').read_text())['arms']
    tasks=('PVC','PAC','AF','RBBB'); errors={}; caveats={}
    with np.load(h/'target_predictions.npz',allow_pickle=False) as hr, np.load(j/'part1_dual_2x2_predictions.npz',allow_pickle=False) as jr:
        for cache in (hr,jr):
            rr=cache['rows']; assert len(rr)==len(set(rr.tolist())) and set(rr)==set(rows)
        for arm in (*HA,*JA):
            cache=hr if arm in HA else jr
            lookup={int(row):i for i,row in enumerate(cache['rows'])}
            ix=np.array([lookup[int(row)] for row in rows])
            ref=cache[arm][:,ix,:]; pred=probabilities[arm]
            if not np.isfinite(pred).all(): raise ValueError('nonfinite prediction '+arm)
            seederr=float(np.max(np.abs(pred-ref)))
            meanerr=float(np.max(np.abs(pred.mean(0)-ref.mean(0))))
            aps=[]; task_caveats={}
            for k in range(4):
                select=pooled & valid_mask[:,k].astype(bool)
                y=labels[select,k]; current=pred[:,select,k].mean(0); reference=ref[:,select,k].mean(0)
                ap=float(average_precision_score(y,current)); ref_ap=float(average_precision_score(y,reference)); aps.append(ap)
                if abs(ap-ref_ap)>=1e-6:
                    positives=np.flatnonzero(y==1); negatives=np.flatnonzero(y==0)
                    changes=int(np.count_nonzero(np.sign(reference[positives,None]-reference[None,negatives]) != np.sign(current[positives,None]-current[None,negatives])))
                    corrected=current.copy(); groups=[]; selected_rows=rows[select]
                    values,counts=np.unique(reference,return_counts=True)
                    for value in values[counts>1]:
                        ids=np.flatnonzero(reference==value)
                        spread=float(np.ptp(current[ids]))
                        if spread==0: continue
                        distance=float(np.max(np.abs(current[ids]-value)))
                        if len(np.unique(y[ids]))!=1 or spread>=1e-12 or distance>=1e-6:
                            raise ValueError('historical tie split exceeds diagnostic limits')
                        corrected[ids]=np.mean(current[ids])
                        groups.append({'rows':selected_rows[ids].tolist(),'label':int(y[ids[0]]),'historical_score':float(value),'current_spread':spread,'max_distance_from_historical':distance})
                    corrected_error=abs(float(average_precision_score(y,corrected))-ref_ap)
                    if changes or not groups or corrected_error>=1e-12: raise ValueError('AP tie diagnostic failed')
                    task_caveats[tasks[k]]={'pos_neg_rank_inversions':changes,'split_ties':groups,'tie_corrected_ap_error':corrected_error,'raw_ap_error':abs(ap-ref_ap)}
            hist=[href[arm]['metrics'][t]['AP'] for t in tasks] if arm in HA else jref[arm]['ensemble']
            aperr=float(np.max(np.abs(np.array(aps)-hist)))
            errors[arm]={'seed_max_abs_error':seederr,'mean_max_abs_error':meanerr,'ap_max_abs_error':aperr,'ap':aps,'ap_reference':hist}
            if task_caveats: caveats[arm]=task_caveats
            print('VALIDATION '+arm+' '+json.dumps(errors[arm],allow_nan=False),flush=True)
        failed=[arm for arm,err in errors.items() if max(err['seed_max_abs_error'],err['mean_max_abs_error'])>=1e-6]
        if failed: raise ValueError('development probability validation failed: '+', '.join(failed))
        for arm,err in errors.items():
            if err['ap_max_abs_error']>=1e-6 and arm not in caveats: raise ValueError('unexplained AP validation failure: '+arm)
    return errors,caveats

def cohort_ap(probabilities, labels, valid_mask, cohorts):
    """Four-task and equal-weight macro AP, with invalid tasks explicitly null."""
    import numpy as np
    from sklearn.metrics import average_precision_score
    tasks=('PVC','PAC','AF','RBBB'); result={}
    for cohort, selection in cohorts.items():
        selection=np.asarray(selection,dtype=bool); result[cohort]={}
        for arm,p in probabilities.items():
            mean=np.mean(p,axis=0); values={}
            for k,name in enumerate(tasks):
                ix=selection & valid_mask[:,k].astype(bool)
                vals=labels[ix,k]
                values[name]=float(average_precision_score(vals,mean[ix,k])) if len(vals) and np.any(vals==1) else None
            valid=[v for v in values.values() if v is not None]
            values['macro_ap']=float(np.mean(valid)) if len(valid)==4 else None
            result[cohort][arm]=values
    return result

def paired_ap_comparison(y, mask, p_a, p_b, weights):
    """Compute point and source-stratified paired cluster bootstrap AP difference."""
    import numpy as np
    one=np.ones((1,len(y)),dtype=np.int32)
    point_a=weighted_ap_draws(y,p_a,mask,one)[0]
    point_b=weighted_ap_draws(y,p_b,mask,one)[0]
    if not np.isfinite(point_a) or not np.isfinite(point_b):
        return {'point_diff':None,'ci95_low':None,'ci95_high':None,'p_value_two_sided':None,'n_valid_draws':0}
    a=weighted_ap_draws(y,p_a,mask,weights)
    b=weighted_ap_draws(y,p_b,mask,weights)
    return paired_summary(point_a-point_b,a-b)

def sealed_ap_comparisons(probabilities, labels, valid_mask, weights):
    """Patient-paired PVC comparisons underlying sealed predictions E-1, E-2, E-4 and E-6."""
    p={arm:value.mean(0) for arm,value in probabilities.items()}
    y=labels[:,0]; mask=valid_mask[:,0].astype(bool)
    pairs={'E-1':(JA[1],JA[2]),'E-2':(JA[0],JA[3]),
           'E-4_PVC':(HA[1],HA[0]),'E-6':(HA[1],HA[3])}
    return {key:paired_ap_comparison(y,mask,p[a][:,0],p[b][:,0],weights)
            for key,(a,b) in pairs.items()}

def frozen_workpoint(bundle, arm, task, threshold_name, probabilities, labels, valid_mask, sources):
    """Evaluate per-held-source frozen thresholds without fitting target records."""
    import numpy as np
    k=('PVC','PAC','AF','RBBB').index(task)
    score=probabilities[arm].mean(0)[:,k]; sources=np.asarray(sources)
    threshold=np.empty(len(score),float)
    for held in ('PTB-XL','Chapman-Ningbo','CPSC'):
        threshold[sources==held]=bundle['thresholds'][held][arm]['mean'][task][threshold_name]
    good=valid_mask[:,k].astype(bool); truth=labels[:,k].astype(bool); pred=score>=threshold
    tp=int(np.sum(good & truth & pred)); fp=int(np.sum(good & ~truth & pred))
    tn=int(np.sum(good & ~truth & ~pred)); fn=int(np.sum(good & truth & ~pred))
    return {'TP':tp,'FP':fp,'TN':tn,'FN':fn,'specificity':tn/(tn+fp) if tn+fp else None,
            'recall':tp/(tp+fn) if tp+fn else None,'precision':tp/(tp+fp) if tp+fp else None,
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}

def mechanism_strata(bundle, mechanism, probabilities, labels, valid_mask, sources, weights):
    """Summarize paired PVC log-loss improvement by frozen source-specific tertiles."""
    import numpy as np
    sources=np.asarray(sources); y=labels[:,0]
    local=probabilities[JA[1]].mean(0)[:,0]
    control=probabilities[JA[2]].mean(0)[:,0]
    local=np.clip(local,1e-12,1-1e-12); control=np.clip(control,1e-12,1-1e-12)
    improvement=y*np.log(local/control)+(1-y)*np.log((1-local)/(1-control))
    output={}
    for metric in ('comm_p90','comm_norm_p90','radius_p90'):
        values=np.asarray(mechanism[metric]); valid=np.asarray(mechanism['valid_comm'],bool)&np.isfinite(values)&valid_mask[:,0].astype(bool)
        strata=np.full(len(y),-1,dtype=int)
        for held in ('PTB-XL','Chapman-Ningbo','CPSC'):
            select=(sources==held)&valid
            cuts=np.asarray(bundle['tertiles'][held][metric]['cutpoints'])
            strata[select]=np.searchsorted(cuts,values[select],side='right')
        masks=[strata==i for i in range(3)]
        means=[float(improvement[m].mean()) if m.any() else None for m in masks]
        if means[0] is None or means[2] is None:
            comparison={'point_diff':None,'ci95_low':None,'ci95_high':None,'p_value_two_sided':None,'n_valid_draws':0}
        else:
            draw_means=[]
            for sel in (masks[0],masks[2]):
                ww=weights[:,sel]; denom=ww.sum(axis=1)
                draw_means.append(np.divide(ww@improvement[sel],denom,out=np.full(len(weights),np.nan),where=denom>0))
            comparison=paired_summary(means[2]-means[0],draw_means[1]-draw_means[0])
        output[metric]={'n':[int(m.sum()) for m in masks],'nll_improvement_mean':means,'high_minus_low':comparison}
    return output

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def macro_comparison(probabilities, labels, valid_mask, weights, arm_a, arm_b):
    import numpy as np
    a=probabilities[arm_a].mean(0); b=probabilities[arm_b].mean(0)
    draws=[]; points=[]
    for k in range(4):
        mask=valid_mask[:,k].astype(bool)
        one=np.ones((1,len(labels)),dtype=np.int32)
        points.append(weighted_ap_draws(labels[:,k],a[:,k],mask,one)[0]-weighted_ap_draws(labels[:,k],b[:,k],mask,one)[0])
        draws.append(weighted_ap_draws(labels[:,k],a[:,k],mask,weights)-weighted_ap_draws(labels[:,k],b[:,k],mask,weights))
    return paired_summary(np.mean(points),np.mean(draws,axis=0))

def direction(result):
    if result['point_diff'] is None or result['ci95_low'] is None: return 'unconfirmed'
    if result['point_diff'] <= 0: return 'direction_failed'
    return 'confirmed' if result['ci95_low'] > 0 else 'unconfirmed'

def evaluate(probabilities, labels, masks, sources, sites, groups, mechanism, e8, bundle):
    import numpy as np
    p={arm:value.mean(0) for arm,value in probabilities.items()}
    all4=np.ones(len(labels),dtype=bool)
    cohorts={'all4':all4,'pooled_3main':sites!='cpsc_supplemental',
             'PTB-XL':sites=='ptb_xl','Chapman-Ningbo':sites=='chapman_ningbo',
             'cpsc_public':sites=='cpsc_public','cpsc_supplemental':sites=='cpsc_supplemental'}
    weights=bootstrap_group_weights(sources,groups)
    pair=lambda a,b,sel=all4: paired_ap_comparison(labels[:,0],masks[:,0].astype(bool)&sel,p[a][:,0],p[b][:,0],weights)
    comparisons=sealed_ap_comparisons(probabilities,labels,masks,weights)
    e1=comparisons['E-1']; e2=comparisons['E-2']
    base1=pair(JA[0],JA[1]); base2=pair(JA[3],JA[2])
    local1=e1; local2=e2
    bmean=np.mean([base1['point_diff'],base2['point_diff']]); lmean=np.mean([local1['point_diff'],local2['point_diff']])
    macro=macro_comparison(probabilities,labels,masks,weights,HA[1],HA[0])
    cohort_pairs={name:pair(JA[1],JA[2],selection) for name,selection in cohorts.items()}
    main_names=('PTB-XL','Chapman-Ningbo','cpsc_public')
    positive=sum(cohort_pairs[n]['point_diff'] is not None and cohort_pairs[n]['point_diff']>0 for n in main_names)
    positive4=positive+int(cohort_pairs['cpsc_supplemental']['point_diff'] is not None and cohort_pairs['cpsc_supplemental']['point_diff']>0)
    work={}
    for name in ('all4','pooled_3main'):
        ix=cohorts[name]
        work[name]={arm:frozen_workpoint(bundle,arm,'PVC','tau_sp95_v',{arm:probabilities[arm][:,ix,:]},labels[ix],masks[ix],sources[ix]) for arm in (HA[1],HA[0])}
    e7=work['all4'][HA[1]]
    verdicts={
       'E-1':{'comparison':e1,'verdict':direction(e1)},
       'E-2':{'comparison':e2,'verdict':direction(e2) if direction(e1)=='confirmed' else 'not_upgraded', 'conditional_on_E1':True},
       'E-3':{'base_differences':[base1,base2],'local_differences':[local1,local2], 'base_mean':float(bmean),'local_mean':float(lmean),'bases_within_half_pp':bool(abs(base1['point_diff'])<=.005 and abs(base2['point_diff'])<=.005),'verdict':'local_dominates' if lmean>bmean else 'claim_abandoned'},
       'E-4':{'PVC':comparisons['E-4_PVC'],'macro':macro,'PVC_verdict':'direction_failed' if comparisons['E-4_PVC']['point_diff']<=0 else 'positive','macro_verdict':'direction_failed' if macro['point_diff']<=0 else 'positive'},
       'E-5':{'cohorts':cohort_pairs,'positive_three_main':int(positive),'positive_four':int(positive4),'main_criterion':bool(positive>=2 and cohort_pairs['all4']['point_diff']>0),'universal_four':bool(positive4==4)},
       'E-6':{'comparison':comparisons['E-6'],'verdict':direction(comparisons['E-6'])},
       'E-7':{'workpoints':work,'verdict':'confirmed' if e7['specificity'] is not None and e7['recall'] is not None and e7['specificity']>=.93 and e7['recall']>=.85 else 'failed'},
       'E-8':{'statistics':e8,'verdict':'confirmed' if e8['passes_le_1e8'] else 'failed'}}
    hybrid={k:v.copy() for k,v in probabilities.items()}
    hybrid['af_local_off']=probabilities[HA[1]].copy()
    hybrid['af_local_off'][:,:,2]=probabilities[HA[0]][:,:,2]
    af=hybrid['af_local_off'].mean(0)[:,2]
    hybrid_comparisons={}
    for arm in (HA[1],HA[0],HA[2]):
        hybrid_comparisons[arm]={'AF':paired_ap_comparison(labels[:,2],masks[:,2].astype(bool),af,p[arm][:,2],weights),
                                 'macro':macro_comparison(hybrid,labels,masks,weights,'af_local_off',arm)}
    pac={arm:{threshold:frozen_workpoint(bundle,arm,'PAC',threshold,probabilities,labels,masks,sources) for threshold in ('tau_sp98_v','tau_f1_source_equal_v')} for arm in (HA[1],HA[0])}
    addenda={'AF_local_off':{'ap':cohort_ap(hybrid,labels,masks,{'all4':all4})['all4']['af_local_off'], 'comparisons':hybrid_comparisons},'PAC_workpoints':pac}
    strata=mechanism_strata(bundle,mechanism,probabilities,labels,masks,sources,weights)
    comm=strata['comm_p90']['nll_improvement_mean']
    norm=strata['comm_norm_p90']['nll_improvement_mean']
    if any(x is None for x in (comm[0],comm[2],*norm)):
        exp1={'comm_p90_high_gt_low':None,'comm_norm_p90_strictly_monotonic_increasing':None,'e_exp_1_direction_consistent':None}
    else:
        high_gt_low=bool(comm[2]>comm[0])
        monotonic=bool(norm[0]<norm[1]<norm[2])
        exp1={'comm_p90_high_gt_low':high_gt_low,'comm_norm_p90_strictly_monotonic_increasing':monotonic,'e_exp_1_direction_consistent':bool(high_gt_low and not monotonic)}
    verdicts['E-Exp-1']=exp1
    return verdicts,strata,addenda,cohort_ap(probabilities,labels,masks,cohorts)

def select_split_records(records, split_name):
    if split_name not in ('V','E'): raise ValueError('invalid split')
    selected=[]
    for source in ('PTB-XL','Chapman-Ningbo','CPSC'):
        split=json.loads((SPLITS/(source+'.json')).read_text())['splits']
        sets={name:set(split[name]['row_indices']) for name in ('T','V','E')}
        for name in sets:
            if len(sets[name])!=len(split[name]['row_indices']): raise ValueError('duplicate split rows')
        if any(sets[a]&sets[b] for a,b in (('T','V'),('T','E'),('V','E'))): raise ValueError('overlapping split rows')
        for name in ('T','V','E'):
            for i in sets[name]:
                r=records[i]
                if r['source']!=source or int(r['row_index'])!=i or 'georgia' in str(r).lower(): raise ValueError('invalid source or row')
        key='source_identity_evidence' if source=='CPSC' else 'patient_group'
        groups={name:{records[i][key] for i in sets[name]} for name in sets}
        if any(not x for x in groups['T']|groups['V']|groups['E']): raise ValueError('missing group identity')
        overlap=groups['E'] & (groups['T']|groups['V'])
        if overlap: raise ValueError(f'{source} locked group overlap: {len(overlap)}')
        selected.extend(split[split_name]['row_indices'])
    for name,expected in (('V',1764),('E',1776)):
        allrows=[i for s in ('PTB-XL','Chapman-Ningbo','CPSC') for i in json.loads((SPLITS/(s+'.json')).read_text())['splits'][name]['row_indices']]
        if len(allrows)!=expected or len(set(allrows))!=expected: raise ValueError('unexpected split size '+name)
    return selected

def verify_manifest():
    import build_dependency_manifest as dependency
    path=PREP/'dryrun/frozen_dependency_manifest.json'
    obj=json.loads(path.read_text())
    entries=obj['files']; paths=[x['path'] for x in entries]
    if obj['weight_count']!=270 or obj['entry_count']!=len(entries) or len(set(paths))!=len(paths): raise ValueError('invalid dependency manifest')
    if set(paths)!={str(p) for p in dependency.dependencies()}: raise ValueError('manifest dependency set differs')
    for entry in entries:
        p=Path(entry['path'])
        if p.stat().st_size!=entry['size_bytes'] or sha256(p)!=entry['sha256']: raise ValueError('dependency mismatch: '+str(p))
    return {'sha256':sha256(path),'entry_count':len(entries)}

def save_new(path, writer):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd, temp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            writer(f); f.flush(); os.fsync(f.fileno())
        os.link(temp,path)
    finally:
        os.unlink(temp)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('dev_dryrun', 'locked_e_final'), default='dev_dryrun')
    p.add_argument('--confirm-locked-e-authorized', action='store_true')
    args = p.parse_args()
    if args.mode == 'locked_e_final':
        if not args.confirm_locked_e_authorized:
            raise SystemExit('Refusing locked_e_final without --confirm-locked-e-authorized')
    final=args.mode=='locked_e_final'
    out=(BASE/'06_locked_eval_e/results_final') if final else PREP/'dryrun/v3'
    receipt_path=out/('locked_e_final_receipt.json' if final else 'dryrun_dev_receipt.json')
    prediction_path=out/('locked_e_final_predictions.npz' if final else 'dryrun_dev_predictions.npz')
    if receipt_path.exists() or prediction_path.exists(): raise FileExistsError('output exists; refusing overwrite')
    manifest=verify_manifest()
    assert sha256(SHEET) == '6a9105943f6937fa7507f6928f869e8107ac4f249c940b9b85b8513313b4224e'
    assert sha256(STAGE3) == '0125a0770159a7ef170d26147ce4bfff331e82c4e30c393aa8cd6171383ed7c4'
    assert sha256(TEMPERATURES) == 'd46ce83cec2a54a23213915365c3f3a17908cea1a3d1924192162d36101dab61'
    with (DATA / 'records.csv').open(newline='') as f:
        records = list(csv.DictReader(f))
    chosen=select_split_records(records,'E' if final else 'V')
    import numpy as np
    rows=np.asarray(chosen,dtype=np.int64)
    sources=np.asarray([records[i]['source'] for i in rows])
    def group_for(record):
        if record['source']=='CPSC':
            prefix='restored_file_sha256:'
            evidence=record['source_identity_evidence']
            if not evidence.startswith(prefix) or not evidence[len(prefix):]: raise ValueError('invalid CPSC group provenance')
            return evidence[len(prefix):]
        return record['patient_group']
    groups=np.asarray([group_for(records[i]) for i in rows])
    if any(not g for g in groups): raise ValueError('missing patient group')
    def site_for(record):
        source=record['source']; rid=record['record_id']
        if source=='PTB-XL': return 'ptb_xl'
        if source=='Chapman-Ningbo': return 'chapman_ningbo'
        if source=='CPSC' and rid[0] in 'AQ' and rid[1:].isdigit(): return 'cpsc_public' if rid[0]=='A' else 'cpsc_supplemental'
        raise ValueError('invalid source or record ID')
    sites=np.asarray([site_for(records[i]) for i in rows])
    labels=np.load(DATA/'labels.npy',mmap_mode='r',allow_pickle=False)[rows]
    masks=np.load(DATA/'masks.npy',mmap_mode='r',allow_pickle=False)[rows]
    if labels.shape!=(len(rows),4) or masks.shape!=(len(rows),4): raise ValueError('unexpected four-task shape')
    print(f'Selected {len(rows)} {"E" if final else "V"} records; starting live inference.',flush=True)
    probabilities,mechanism,e8,bundle=live_inference(rows,records)
    if not all(np.isfinite(x).all() for x in probabilities.values()): raise ValueError('nonfinite predictions')
    validation,caveats=({}, {}) if final else validate_development_predictions(rows,probabilities,labels,masks,sites!='cpsc_supplemental')
    print('Probability checks complete; computing exploratory paired statistics.',flush=True)
    verdicts,strata,addenda,cohort_metrics=evaluate(probabilities,labels,masks,sources,sites,groups,mechanism,e8,bundle)
    artifacts=[Path(__file__),Path(__file__).with_name('eval_models_gpu.py'),Path(__file__).with_name('eval_features_core_cpu.py'),Path(__file__).with_name('eval_mech_and_airm_cpu.py'),STAGE3,TEMPERATURES,SHEET]
    receipt={'status':'failed_preregistered_ap_threshold' if caveats else 'completed','validation_status':('not_applicable' if final else ('failed_preregistered_ap_threshold_documented_tie_split' if caveats else 'passed')), 'mode':args.mode,'n_records':len(rows),'locked_e_accessed':final,'georgia_accessed':False,
             'bootstrap_p_value_definition':'nominal_two_sided_cluster_bootstrap_p_not_permutation_test',
             'cpsc_e_vs_tv_source_identity_overlap':0, 'cpsc_group_provenance':'CPSC has no hospital patient_id in records.csv; uses source_identity_evidence (restored signal file SHA-256, 2,927 unique groups across CPSC metadata) matching historical batches to deduplicate identical waveforms rather than proving multi-visit same-patient linkage', 'dependency_manifest':manifest,
             'prediction_validation':validation,'validation_caveats':caveats,'sealed_verdicts':verdicts,'exploratory_mechanism_strata':strata,'exploratory_addenda':addenda,
             'cohort_metrics':cohort_metrics,'sha256':{str(path):sha256(path) for path in artifacts}}
    save_new(prediction_path,lambda f: np.savez_compressed(f,rows=rows,**probabilities))
    receipt_bytes=json.dumps(receipt,indent=2,allow_nan=False).encode('utf-8')
    save_new(receipt_path,lambda f: f.write(receipt_bytes))
    print('Evaluation status: '+receipt['status'],flush=True)

if __name__ == '__main__':
    main()
