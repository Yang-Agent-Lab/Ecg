"""E2 eight fixed PVC-only logistic subsets, with T/V/E separation."""
import argparse
import hashlib
import itertools
import json
import warnings
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from scipy.special import expit
from stable_protocol import SOURCES, load_data, load_fold
from stable_evaluate import choose_thresholds, score_metrics, paired_bootstrap
from stable_association import _grade, _tv_fold, _tv_identity, _eval_fold, _read_frozen

SUBSETS={'C0':(), 'C1':(0,), 'C2':(6,), 'C3':(28,), 'C4':(0,6), 'C5':(0,28), 'C6':(6,28), 'C7':(0,6,28)}
PAIRS=[(f'C{i}','C0') for i in range(1,8)]+[('C7','C4'),('C7','C5'),('C7','C6')]
CS=(.1,1.,10.)


def _overall_status(subsets, comparisons, required_valid):
    if set(subsets) != set(SUBSETS) or any(x.get('status') != 'completed' for x in subsets.values()):
        return 'partial'
    if set(comparisons) != {a+'-'+b for a,b in PAIRS}:
        return 'partial'
    for pair in comparisons.values():
        targets=pair.get('targets', [])
        if (pair.get('requested_valid_draws') != required_valid or len(targets)!=1
                or targets[0].get('target') != 'PVC' or targets[0].get('status') != 'OK'
                or targets[0].get('valid_draws',0) < required_valid):
            return 'partial'
    return 'completed'


def _transform(x,t):
    fit=x[t]; finite=np.isfinite(fit); count=finite.sum(axis=0)
    fill=np.divide(np.where(finite,fit,0).sum(axis=0),count,out=np.zeros(x.shape[1]),where=count>0)
    missing=(~np.isfinite(x)).astype(float); values=np.where(np.isfinite(x),x,fill)
    z=np.concatenate([values,missing],axis=1); mean=z[t].mean(axis=0); sd=z[t].std(axis=0); sd[sd==0]=1
    return (z-mean)/sd, {'fill':fill.tolist(),'mean':mean.tolist(),'sd':sd.tolist(),'all_missing_T':np.flatnonzero(count==0).tolist()}


def _thresholds(y,m,p):
    n=len(y); labels=np.zeros((n,4)); masks=np.zeros((n,4)); scores=np.zeros((n,4)); labels[:,0]=y; masks[:,0]=m; scores[:,0]=p
    return choose_thresholds(labels,masks,scores)[0]


def fit_only(data,held,output,*,smoke=False,science_approved=False,smoke_bounded=False):
    if not smoke and not science_approved: raise ValueError('CEO approval required for formal fit')
    if smoke_bounded and not smoke: raise ValueError('bounded candidates only for smoke')
    t,v=_tv_fold(data,held); identity=_tv_identity(data,t,v); out=Path(output); out.mkdir(parents=True,exist_ok=False)
    y=np.asarray(data['labels'])[:,0]; mask=np.asarray(data['masks'])[:,0].astype(bool); geo=np.asarray(data['transformed_geometry']); rr=np.asarray(data['rr']); morph=np.asarray(data['morphology'])
    if rr.shape[1]!=7 or morph.shape[1]!=25: raise ValueError('unexpected base input shape')
    base=np.concatenate([rr,morph],axis=1); train=t[mask[t]]; validation=v[mask[v]]; results={}; count=0
    subset_items=list(SUBSETS.items())[:1] if smoke_bounded else SUBSETS.items()
    for name,columns in subset_items:
        x=np.concatenate([base,geo[:,columns]],axis=1) if columns else base; z,transform=_transform(x,t)
        entry={'status':'FIT_FAILED','geometry_indices':list(columns),'input_columns':[f'rr_{i}' for i in range(7)]+[f'morphology_{i}' for i in range(25)]+[f'geometry_{i}' for i in columns], 'missing_indicators':'one per input column, appended in identical order', 'preprocessing':transform,'candidates':[]}
        if len(np.unique(y[train]))<2 or len(np.unique(y[validation]))<2:
            entry['reason']='T_OR_V_NO_TWO_CLASS_SUPPORT'; results[name]=entry; continue
        best=None
        for c in ((1.0,) if smoke_bounded else CS):
            count+=1
            try:
                model=LogisticRegression(C=c,penalty='l2',class_weight=None,max_iter=1000,random_state=42)
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning); model.fit(z[train],y[train])
                pv=model.predict_proba(z[v])[:,1]; auc=float(roc_auc_score(y[validation],pv[mask[v]]))
                entry['candidates'].append({'C':c,'V_auc':auc,'status':'OK'})
                if best is None or auc>best[0]: best=(auc,c,model,pv)
            except Exception as exc: entry['candidates'].append({'C':c,'status':'failed','reason':f'{type(exc).__name__}: {exc}'})
        if best is None: entry['reason']='NO_EVALUABLE_CANDIDATE'; results[name]=entry; continue
        _,c,model,pv=best; thresholds=_thresholds(y[v],mask[v],pv)
        path=out/(name+'_V.npz'); np.savez_compressed(path,indices=v,record_keys=np.asarray(data['records'].iloc[v].cache_key.astype(str)),labels=y[v,None],masks=mask[v,None].astype(int),scores=pv[:,None],target_order=np.array(['PVC']))
        entry.update(status='FIT_COMPLETE',chosen_C=c,coef=model.coef_.tolist(),intercept=model.intercept_.tolist(),classes=model.classes_.tolist(),thresholds=thresholds,V_predictions_file=path.name,V_predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        results[name]=entry
    complete=(len(results)==8 and count==24 and all(r['status']=='FIT_COMPLETE' and len(r['candidates'])==3 and all(c['status']=='OK' for c in r['candidates']) for r in results.values()))
    bounded_ok=smoke_bounded and count==1 and results.get('C0',{}).get('status')=='FIT_COMPLETE'
    result={'kind':'E2_fit_only','status':('SMOKE_PARTIAL_EVALUATION_PENDING' if bounded_ok else 'FIT_FAILED') if smoke_bounded else ('FIT_COMPLETE_EVALUATION_PENDING' if complete else 'FIT_FAILED'),'evaluation_status':'PENDING_DATA','E_predictions':None,'E_pairs':None,'S_star':'PENDING_DATA','held_source':held,'engineering_only':smoke,'cohort_id':data['cohort_id'],'tv_identity':identity,'candidate_fit_count':count,'subsets':results,'target_order':['PVC'],'validation_selection':'PVC AUROC; ties smaller C'}
    raw=json.dumps(result,indent=2,allow_nan=False).encode(); (out/'fit.json').write_bytes(raw); (out/'fit.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n'); return result


def evaluate_only(data,fit_dir,output,*,smoke=False,science_approved=False,smoke_bootstraps=None):
    fit=_read_frozen(fit_dir)
    if fit.get('kind')!='E2_fit_only' or fit.get('status')!='FIT_COMPLETE_EVALUATION_PENDING' or fit.get('held_source')!='CPSC': raise ValueError('invalid frozen E2 fit')
    if bool(fit['engineering_only'])!=bool(smoke) or (not smoke and not science_approved): raise ValueError('smoke mismatch or CEO approval missing')
    ev=_eval_fold(data,fit['tv_identity']); boot=2000 if smoke_bootstraps is None else smoke_bootstraps
    if boot!=2000 and (not smoke or not 1<=boot<=2000): raise ValueError('short bootstrap only for smoke')
    y=np.asarray(data['labels'])[:,0]; m=np.asarray(data['masks'])[:,0].astype(bool); groups=data['records'].patient_group.to_numpy(); base=np.concatenate([np.asarray(data['rr']),np.asarray(data['morphology'])],axis=1); geo=np.asarray(data['transformed_geometry'])
    out=Path(output); out.mkdir(parents=True,exist_ok=False); results={}; predictions={}
    for name,columns in SUBSETS.items():
        entry=fit['subsets'][name]
        if entry['geometry_indices']!=list(columns) or entry['classes']!=[0,1]: raise ValueError('frozen model definition mismatch')
        path=Path(fit_dir)/entry['V_predictions_file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['V_predictions_sha256']: raise ValueError('V prediction identity mismatch')
        x=np.concatenate([base[ev],geo[ev][:,columns]],axis=1) if columns else base[ev]; transform=entry['preprocessing']
        fill=np.asarray(transform['fill']); missing=(~np.isfinite(x)).astype(float); z=np.concatenate([np.where(np.isfinite(x),x,fill),missing],axis=1); z=(z-np.asarray(transform['mean']))/np.asarray(transform['sd'])
        p=expit(z @ np.asarray(entry['coef'])[0]+entry['intercept'][0]); thresholds=entry['thresholds']; use=m[ev]
        metrics={k:score_metrics(y[ev][use],p[use],thresholds[k],thresholds['threshold_status'][k],thresholds['threshold_reason'][k]) for k in ('f1','spec95')}
        pred={'indices':ev,'labels':y[ev,None],'masks':m[ev,None].astype(int),'scores':p[:,None],'target_order':np.array(['PVC'])}; predictions[name]=pred
        np.savez_compressed(out/(name+'_E.npz'),**pred,record_keys=np.asarray(data['records'].iloc[ev].cache_key.astype(str)),threshold_f1=thresholds['f1'],threshold_spec95=thresholds['spec95'])
        results[name]={'status':'completed','metrics':metrics,'chosen_C':entry['chosen_C'],'thresholds':thresholds}
    group_origins=set(data['records'].iloc[ev]['patient_id_provenance'].astype(str))
    unit='record_group' if group_origins=={'record_id_only'} else 'patient_group_or_mixed_as_documented'
    pairs={a+'-'+b:paired_bootstrap(predictions[a],predictions[b],groups[ev],unit,seed=42,valid_replicates=boot,max_draws=20000) for a,b in PAIRS}
    result={'kind':'E2_evaluate_only','status':_overall_status(results,pairs,boot),'held_source':'CPSC','evaluation_role':'development_heldout','engineering_only':smoke,'cohort_id':data['cohort_id'],'admission_grade':data['admission_grade'],'fit_sha256':(Path(fit_dir)/'fit.sha256').read_text().strip(),'tv_identity':fit['tv_identity'],'subsets':results,'pairs':pairs,'S_star':'PENDING_THREE_FOLDS'}
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)); return result


def run(data,held,output,*,smoke=False,science_approved=False,smoke_bootstraps=None):
    _grade(data,smoke,science_approved); f=load_fold(data,held); t=f['train_indices']; v=f['inner_val_indices']; e=f['evaluation_indices']
    out=Path(output); out.mkdir(parents=True,exist_ok=False); boot=2000 if smoke_bootstraps is None else smoke_bootstraps
    if boot!=2000 and (not smoke or not 1<=boot<=2000): raise ValueError('short bootstrap only for smoke')
    y=np.asarray(data['labels'])[:,0]; m=np.asarray(data['masks'])[:,0].astype(bool); groups=data['records'].patient_group.to_numpy(); source=data['records'].source.to_numpy(); geo=np.asarray(data['transformed_geometry']); rr=np.asarray(data['rr']); morph=np.asarray(data['morphology'])
    if rr.shape[1]!=7 or morph.shape[1]!=25: raise ValueError('unexpected base feature shape')
    base=np.concatenate([rr,morph],axis=1); results={}; predictions={}; candidate_fits=0
    for key,columns in SUBSETS.items():
        x=np.concatenate([base,geo[:,columns]],axis=1) if columns else base
        z,transform=_transform(x,t); train=t[m[t]]; validation=v[m[v]]; eval_observed=e[m[e]]
        edge_nodes=set()
        if 0 in columns: edge_nodes.update(('I','II'))
        if 6 in columns: edge_nodes.update(('I','V6'))
        lead_basis=['I','II','V1','V2','V3','V4','V5','V6']
        entry={'subset':list(columns),'candidates':[],'status':'failed','base_description':'RR and morphology proxies; not comprehensive clinical measurements',
               'base_feature_definitions':{'rr':'six RR statistics plus missing flag','qrs':'NeuroKit2 DWT onset-to-offset median; ms, missing on failure','morphology':'per lead median peak-to-peak amplitude, absolute window area and R/S ratio; proxies','amplitude_physical_unit':'unknown for legacy cache','qrs_missing_T':int(np.count_nonzero(~np.isfinite(morph[t,0])))},
               'input_leads':lead_basis,'selected_edge_nodes':sorted(edge_nodes),'selected_edges':(['I-II'] if 0 in columns else [])+(['I-V6'] if 6 in columns else []),'global_features':['log1p beat covariance AIRM dispersion'] if 28 in columns else [],'required_leads_for_all_features':lead_basis}
        if len(np.unique(y[train]))<2 or len(np.unique(y[validation]))<2:
            entry['reason']='T_OR_V_NO_TWO_CLASS_SUPPORT'; results[key]=entry; continue
        best=None
        for c in CS:
            candidate_fits+=1
            try:
                model=LogisticRegression(C=c,penalty='l2',class_weight=None,max_iter=1000,random_state=42)
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning); model.fit(z[train],y[train])
                pv=model.predict_proba(z[v])[:,1]
                auc=float(roc_auc_score(y[validation],pv[m[v]])); entry['candidates'].append({'C':c,'V_auc':auc,'status':'OK'})
                if best is None or auc>best[0]: best=(auc,c,model,pv)
            except Exception as exc: entry['candidates'].append({'C':c,'status':'failed','reason':f'{type(exc).__name__}: {exc}'})
        if best is None: entry['reason']='NO_EVALUABLE_CANDIDATE'; results[key]=entry; continue
        _,c,model,pv=best; threshold=_thresholds(y[v],m[v],pv); pe=model.predict_proba(z[e])[:,1]
        metrics={k:score_metrics(y[eval_observed],pe[m[e]],threshold[k],threshold['threshold_status'][k],threshold['threshold_reason'][k]) for k in ('f1','spec95')}
        pred={'indices':e,'labels':y[e,None],'masks':m[e,None].astype(int),'scores':pe[:,None],'target_order':np.array(['PVC'])}
        predictions[key]=pred
        np.savez_compressed(out/(key+'_E.npz'),**pred,threshold_f1=threshold['f1'],threshold_spec95=threshold['spec95'])
        np.savez_compressed(out/(key+'_V.npz'),indices=v,labels=y[v,None],masks=m[v,None].astype(int),scores=pv[:,None],target_order=np.array(['PVC']))
        entry.update(status='completed',chosen_C=c,thresholds=threshold,metrics=metrics,preprocessing=transform,n_train=int(len(train)),n_val=int(len(validation)),n_eval=int(len(eval_observed)),eval_positive=int(y[eval_observed].sum()),eval_support='LOW_POSITIVE_SUPPORT_LT30' if y[eval_observed].sum()<30 else 'AT_LEAST_30_NOT_SUFFICIENCY_CLAIM')
        results[key]=entry
    comparisons={}
    unit='patient_group' if held=='PTB-XL' else 'record_group'
    for a,b in PAIRS:
        if a not in predictions or b not in predictions: comparisons[a+'-'+b]={'status':'NOT_EVALUABLE_MISSING_MODEL'}; continue
        comparisons[a+'-'+b]=paired_bootstrap(predictions[a],predictions[b],groups[e],unit,seed=42,valid_replicates=boot,max_draws=20000)
    result={'status':_overall_status(results,comparisons,boot),'engineering_only':smoke,'cohort_id':data['cohort_id'],'admission_grade':data['admission_grade'],'held_source':held,'target_order':['PVC'],'candidate_fit_count':candidate_fits,'subsets':results,'pairs':comparisons,'validation_selection':'PVC AUROC; ties smaller C','evaluation_thresholds':'fixed from V','source':held}
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)); print(json.dumps({'fold':held,'subsets':len(results),'completed':sum(r['status']=='completed' for r in results.values()),'fits':candidate_fits,'pairs':len(comparisons),'smoke':smoke}),flush=True); return result


def choose_across_folds(results):
    if len(results)!=3 or {r['held_source'] for r in results}!=set(SOURCES): raise ValueError('three development sources required')
    if len({r['cohort_id'] for r in results})!=1 or len({r['admission_grade'] for r in results})!=1 or len({r['engineering_only'] for r in results})!=1: raise ValueError('fold provenance mismatch')
    provenance={'cohort_id':results[0]['cohort_id'],'admission_grade':results[0]['admission_grade'],'engineering_only':results[0]['engineering_only']}
    rows=[]
    for name,features in SUBSETS.items():
        vals=[r['subsets'][name].get('metrics',{}).get('f1',{}) for r in results]
        if not all(v.get('auroc') is not None and v.get('ap') is not None for v in vals): continue
        leads=set()
        if 0 in features: leads.update(('I','II'))
        if 6 in features: leads.update(('I','V6'))
        if 28 in features: leads.update(('I','II','V1','V2','V3','V4','V5','V6'))
        rows.append({'subset':name,'auroc':float(np.mean([v['auroc'] for v in vals])),'ap':float(np.mean([v['ap'] for v in vals])),'marker_count':len(features),'candidate_leads':len(leads),'required_leads':8})
    if not rows: return {'status':'NOT_EVALUABLE','choices':[],**provenance}
    best_auc=max(r['auroc'] for r in rows); best_ap=max(r['ap'] for r in rows)
    eligible=[r for r in rows if r['auroc']>=best_auc-.005 and r['ap']>=best_ap-.02]
    if eligible:
        eligible.sort(key=lambda r:(r['marker_count'],r['required_leads'],-r['auroc'],-r['ap'],r['subset']))
        return {'status':'tolerance','choices':[eligible[0]],'all':rows,**provenance}
    pareto=[r for r in rows if not any(o['auroc']>=r['auroc'] and o['ap']>=r['ap'] and (o['auroc']>r['auroc'] or o['ap']>r['ap']) for o in rows)]
    pareto.sort(key=lambda r:(-r['auroc'],-r['ap'],r['marker_count'],r['subset']))
    return {'status':'pareto_max_two','choices':pareto[:2],'all':rows,**provenance}


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--source',choices=SOURCES,required=True); p.add_argument('--output',required=True); p.add_argument('--smoke',action='store_true'); p.add_argument('--smoke-bounded',action='store_true'); p.add_argument('--smoke-bootstraps',type=int); p.add_argument('--science-approved',action='store_true'); modes=p.add_mutually_exclusive_group(); modes.add_argument('--fit-only',action='store_true'); modes.add_argument('--evaluate-only',action='store_true'); p.add_argument('--fit-dir'); a=p.parse_args()
    if a.smoke_bounded and not (a.smoke and a.fit_only): p.error('--smoke-bounded requires --smoke --fit-only')
    if a.fit_only:
        from stable_protocol import load_training_data
        fit_only(load_training_data(a.data,a.source),a.source,a.output,smoke=a.smoke,science_approved=a.science_approved,smoke_bounded=a.smoke_bounded)
    elif a.evaluate_only:
        if a.source!='CPSC' or not a.fit_dir: p.error('evaluate-only requires CPSC and --fit-dir')
        evaluate_only(load_data(a.data),a.fit_dir,a.output,smoke=a.smoke,science_approved=a.science_approved,smoke_bootstraps=a.smoke_bootstraps)
    else: run(load_data(a.data,allow_legacy=a.smoke),a.source,a.output,smoke=a.smoke,science_approved=a.science_approved,smoke_bootstraps=a.smoke_bootstraps)
