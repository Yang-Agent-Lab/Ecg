#!/usr/bin/env python3
"""Batch I CPU experiment; no test-set inputs. See frozen batch preregistration."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, json, argparse, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT=Path('<SERVER_CODE_ROOT>')
OUT=ROOT/'.scratch/20261127-pac-pwave-geo-and-af-route-6seed'
H=ROOT/'.scratch/20261127-dual-engine-unified-081-074-6seed'
spec=importlib.util.spec_from_file_location('batch_h',H/'run_batch_h.py')
h=importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
b, inputs, evaluate=h.b,h.inputs,h.evaluate
REF='unified_strong_base_disagree_arb'
ARMS=('batch_h_ref','af_local_off_only','pac_rr_width_only','pac_pwave_euc_matched',
      'pac_pwave_riem_mismatched','pac_pwave_offset_window','pac_pwave_riem_af_global')
CTX=None

def setup():
    data,features=h.setup()
    with np.load(OUT/'pwave_features.npz',allow_pickle=False) as z:
        inputs.identity(z['rows'],data['rows'],'P-wave cache')
        pw=z['features'].copy(); counts=z['counts'].copy(); mask=z['window_mask'].copy(); offsets=z['mask_offsets'].copy()
    assert pw.shape==(7112,5,72) and np.isfinite(pw).all()
    assert offsets[-1]==len(mask) and np.array_equal(np.add.reduceat(np.r_[mask,False], np.minimum(offsets[:-1],len(mask))) if False else np.array([mask[offsets[i]:offsets[i+1]].sum() for i in range(7112)]), counts[:,0])
    return data,features,pw

def af_zero(x,feat,y,group,tx,tf,seed):
    on=np.empty(len(y)); off=np.empty(len(y))
    for number,(tr,va) in enumerate(b.grouped_splits(y,group,seed,3)):
        reg,bound=b.choose_hyper(x[tr],feat[tr],y[tr],group[tr],seed+number+1)
        model=b.fit_component(x[tr],feat[tr],y[tr],reg,bound)
        on[va]=b.predict_component(model,x[va],feat[va])[1]
        off[va]=b.predict_component(model,x[va],feat[va],zero_beta=True)[1]
    temp=inputs.axis.temperature(on,y)
    reg,bound=b.choose_hyper(x,feat,y,group,seed+99)
    model=b.fit_component(x,feat,y,reg,bound)
    target=b.predict_component(model,tx,tf,zero_beta=True)[1]
    return expit(off/temp),expit(target/temp),expit(on/temp),expit(b.predict_component(model,tx,tf)[1]/temp)

def fit_delta(base,features,y):
    """Regularized bounded additive logit, anchored to the frozen H PAC score."""
    scaler=StandardScaler().fit(features); f=np.clip(scaler.transform(features),-50,50)
    z=logit(np.clip(base,1e-12,1-1e-12)); bound=1.; reg=.1
    def objective(beta):
        u=f@beta; t=np.tanh(u/bound); pred=expit(z+bound*t)
        loss=np.mean(np.logaddexp(0,z+bound*t)-y*(z+bound*t))+.5*reg*(beta@beta)
        grad=f.T@((pred-y)*(1-t*t))/len(y)+reg*beta
        return float(loss),grad
    result=minimize(objective,np.zeros(f.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':1000,'maxls':50,'ftol':1e-8})
    if not result.success or not np.isfinite(result.x).all(): raise RuntimeError('PAC optimizer failed: '+str(result.message))
    return scaler,result.x,bound

def apply_delta(model,base,features):
    scaler,beta,bound=model
    delta=bound*np.tanh((np.clip(scaler.transform(features),-50,50)@beta)/bound)
    return expit(logit(np.clip(base,1e-12,1-1e-12))+delta)

def pac_predict(base,features,y,group,target_base,target_features,seed):
    oof=np.empty(len(y))
    for tr,va in b.grouped_splits(y,group,seed,3):
        model=fit_delta(base[tr],features[tr],y[tr]); oof[va]=apply_delta(model,base[va],features[va])
    return oof,apply_delta(fit_delta(base,features,y),target_base,target_features)

def job(task):
    seed,held=task; data,feat,pw=CTX
    h.CTX=(data,feat); original=b.nested_predict; capture={}; count=0
    def wrapped(x,f,y,g,tx,tf,s):
        nonlocal count
        number=count; count+=1
        on,pt,meta=original(x,f,y,g,tx,tf,s)
        if number==9:
            vo,to,check_v,check_t=af_zero(x,f,y,g,tx,tf,s)
            if not np.array_equal(on,check_v) or not np.array_equal(pt,check_t): raise RuntimeError('AF H baseline changed')
            capture['af']=(vo,to)
        return on,pt,meta
    b.nested_predict=wrapped
    try: result=h.job(task)
    finally: b.nested_predict=original
    _,_,val,tgt,ho,hp,diagnostics=result
    refv=ho[REF]; reft=hp[REF]; ov={a:refv.copy() for a in ARMS}; ot={a:reft.copy() for a in ARMS}
    for arm in ARMS[1:]: ov[arm][:,2],ot[arm][:,2]=capture['af']
    groups=np.char.add(np.char.add(data['source'][val],'::'),data['groups'][val]); y=data['y4'][val,1].astype(int)
    for index,arm in enumerate(ARMS[2:]):
        ov[arm][:,1],ot[arm][:,1]=pac_predict(refv[:,1],pw[val,index],y,groups,reft[:,1],pw[tgt,index],seed*100+10)
    for arm in ARMS[1:]:
        assert np.array_equal(ov[arm][:,[0,3]],refv[:,[0,3]]) and np.array_equal(ot[arm][:,[0,3]],reft[:,[0,3]])
    assert np.array_equal(ov['af_local_off_only'][:,1],refv[:,1]) and np.array_equal(ot['af_local_off_only'][:,1],reft[:,1])
    return seed,held,val,tgt,ov,ot,diagnostics

def run(tasks):
    with ProcessPoolExecutor(max_workers=12) as pool: return list(pool.map(job,tasks,chunksize=1))

def smoke():
    global CTX
    CTX=setup(); data=CTX[0]
    first=run([(101,s) for s in inputs.HELD]); second=run([(101,s) for s in inputs.HELD])
    errors={a[1]:max(float(np.max(np.abs(a[k][arm]-c[k][arm]))) for k in (4,5) for arm in ARMS) for a,c in zip(first,second)}
    info=[d for result in first+second for d in result[6]]
    with np.load(H/'target_predictions.npz',allow_pickle=False) as z:
        rows=np.flatnonzero(data['role']=='V'); inputs.identity(z['rows'],data['rows'][rows],'batch H target')
        saved=z[REF]; pos={int(row):i for i,row in enumerate(rows)}
        ref_error=max(float(np.max(np.abs(r[5]['batch_h_ref']-saved[0,[pos[int(i)] for i in r[3]],:]))) for r in first)
    receipt={'reference_max_abs_error':ref_error,'replay_max_abs_error_by_fold':errors,
             'feature_shape':list(CTX[2].shape),'features_finite':bool(np.isfinite(CTX[2]).all()),
             'optimizer_nonconvergence':sum(x['optimizer_nonconvergence'] for x in info),
             'paired_window_count_equal':True}
    receipt['passed']=ref_error==0 and max(errors.values())==0 and receipt['optimizer_nonconvergence']==0
    inputs.write_json(OUT/'smoke_receipt.json',receipt); print(json.dumps(receipt),flush=True)
    if not receipt['passed']: raise RuntimeError('smoke failed')

def metrics(y,p,flags,sp):
    out={}
    for j,t in enumerate(inputs.TASKS):
        yy=y[:,j]; tp=int((yy*flags[:,j]).sum())
        out[t]={'AP':float(average_precision_score(yy,p[:,j])), 'Brier':float(np.mean((yy-p[:,j])**2)),
                'AUROC':float(roc_auc_score(yy,p[:,j])) if len(np.unique(yy))==2 else None,
                'Rec_at_Sp95':float((yy*sp[:,j]).sum()/yy.sum()) if yy.sum() else None,
                'F1_at_tau_V':float(2*tp/max(1,yy.sum()+flags[:,j].sum()))}
    out['macro_AP']=float(np.mean([out[t]['AP'] for t in inputs.TASKS])); return out

def full():
    global CTX
    if not json.loads((OUT/'smoke_receipt.json').read_text())['passed']: raise RuntimeError('smoke not passed')
    CTX=setup(); data=CTX[0]
    results=run([(s,hld) for hld in inputs.HELD for s in inputs.SEEDS]); by={(hld,s):(v,t,o,p,di) for s,hld,v,t,o,p,di in results}
    rows=np.flatnonzero(data['role']=='V'); pos={int(row):i for i,row in enumerate(rows)}; n=len(rows)
    scores={a:np.full((6,n,4),np.nan) for a in ARMS}; flags={a:np.zeros((7,n,4),bool) for a in ARMS}; sp={a:np.zeros((7,n,4),bool) for a in ARMS}; thresholds={}
    for held in inputs.HELD:
        _,val,tgt=inputs.fold(data,held); ix=np.array([pos[int(i)] for i in tgt]); thresholds[held]={}
        for arm in ARMS:
            v=np.stack([by[(held,s)][2][arm] for s in inputs.SEEDS]); p=np.stack([by[(held,s)][3][arm] for s in inputs.SEEDS]); scores[arm][:,ix]=p
            thresholds[held][arm]={}
            for k,(vv,pp) in enumerate(zip([*v,v.mean(0)],[*p,p.mean(0)])):
                tau=np.array([inputs.axis.val_threshold(data['y4'][val,j],vv[:,j]) for j in range(4)])
                ts=np.array([evaluate.sp95_threshold(data['y4'][val,j],vv[:,j]) for j in range(4)])
                flags[arm][k,ix]=pp>=tau; sp[arm][k,ix]=pp>=ts
                thresholds[held][arm][str(inputs.SEEDS[k]) if k<6 else 'ensemble']={'f1':tau.tolist(),'sp95':ts.tolist()}
    assert all(np.isfinite(x).all() for x in scores.values())
    with np.load(H/'target_predictions.npz',allow_pickle=False) as z:
        inputs.identity(z['rows'],data['rows'][rows],'H rows'); referror=float(np.max(np.abs(scores[ARMS[0]]-z[REF])))
    if referror!=0: raise RuntimeError(f'H mismatch {referror}')
    cohorts={'pooled_3main':data['site'][rows]!='cpsc_supplemental','PTB-XL':data['site'][rows]=='ptb_xl',
             'Chapman-Ningbo':data['site'][rows]=='chapman_ningbo','CPSC public':data['site'][rows]=='cpsc_public',
             'CPSC supplemental':data['site'][rows]=='cpsc_supplemental'}
    reports={}
    for cohort,mask in cohorts.items():
        y=data['y4'][rows[mask]].astype(int); groups=np.char.add(np.char.add(data['source'][rows[mask]],'::'),data['groups'][rows[mask]])
        _,inv=np.unique(groups,return_inverse=True); ng=int(inv.max()+1); draws=np.random.default_rng(488001).multinomial(ng,np.full(ng,1/ng),size=10000).astype(np.int16)
        arms={}; boots={}
        for arm in ARMS:
            p=scores[arm][:,mask]; points=[metrics(y,pp,flags[arm][i,mask],sp[arm][i,mask]) for i,pp in enumerate([*p,p.mean(0)])]
            arms[arm]={'metrics':points[-1],'by_seed':dict(zip(map(str,inputs.SEEDS),points[:-1]))}
            boots[arm]={t:evaluate.vectorized_ap_bootstrap(y[:,j],p.mean(0)[:,j],inv,draws) for j,t in enumerate(inputs.TASKS)}
            boots[arm]['macro_AP']=np.mean([boots[arm][t] for t in inputs.TASKS],axis=0)
        comparisons={}
        for aa,bb in [(ARMS[6],a) for a in ARMS[:6]]+[(ARMS[1],ARMS[0])]:
            for endpoint in (*inputs.TASKS,'macro_AP'):
                get=lambda m:m['macro_AP'] if endpoint=='macro_AP' else m[endpoint]['AP']
                comparisons[f'{aa}_minus_{bb}:{endpoint}']=evaluate.contrast(get(arms[aa]['metrics']),get(arms[bb]['metrics']),boots[aa][endpoint],boots[bb][endpoint],[get(v) for v in arms[aa]['by_seed'].values()],[get(v) for v in arms[bb]['by_seed'].values()],False)
        reports[cohort]={'records':len(y),'patient_groups':ng,'arms':arms,'contrasts':comparisons}
    summary={'status':'completed','cohorts':{'pooled_3main':reports['pooled_3main']},'thresholds':thresholds,'bootstrap_draws':10000,'batch_h_prediction_max_error':referror,'scope':'Held target source excluded; non-target V reuses existing Stage 2 checkpoints, not full-pipeline patient OOF.'}
    inputs.write_json(OUT/'summary_20261127_pac_pwave.json',summary)
    inputs.write_json(OUT/'per_cohort_20261127_pac_pwave.json',{'cohorts':{k:v for k,v in reports.items() if k!='pooled_3main'},'thresholds':thresholds})
    np.savez_compressed(OUT/'target_predictions.npz',rows=data['rows'][rows],**scores)
    for filename,keys in [('tables_20261127_pac_pwave.md',['pooled_3main']),('per_cohort_20261127_pac_pwave.md',list(cohorts)[1:])]:
        lines=[]
        for key in keys:
            lines += ['# '+key,'','| Arm | Disease | AP | Brier | AUROC | Rec@Sp95 | F1@tau V |','|---|---|---:|---:|---:|---:|---:|']
            for arm in ARMS:
                for t in inputs.TASKS:
                    m=reports[key]['arms'][arm]['metrics']; d=m[t]
                    lines.append('| '+arm+' | '+t+' | '+' | '.join('NA' if d[k] is None else f'{d[k]:.6f}' for k in ('AP','Brier','AUROC','Rec_at_Sp95','F1_at_tau_V'))+' |')
                lines.append(f"| {arm} | Macro AP | {m['macro_AP']:.6f} | | | | |")
            lines += ['','| Comparison | Delta | 95% CI | p | positive seeds |','|---|---:|---|---:|---:|']
            for name,c in reports[key]['contrasts'].items(): lines.append(f"| {name} | {c['delta']:.6f} | {c['ci95']} | {c['p_two_sided']} | {c['positive_seeds']}/6 |")
        (OUT/filename).write_text('\n'.join(lines)+'\n')
    print('BATCH_I_FULL_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--full',action='store_true'); args=p.parse_args()
    if args.smoke: smoke()
    if args.full: full()
