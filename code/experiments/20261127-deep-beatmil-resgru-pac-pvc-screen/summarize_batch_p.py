import os,sys,json,csv,hashlib,importlib.util
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
import train_batch_p as train
ROOT=train.ROOT; OUT=train.OUT; N=train.N
os.chdir(ROOT)
H=ROOT/'.scratch/20261127-dual-engine-unified-081-074-6seed'
spec=importlib.util.spec_from_file_location('batch_h',H/'run_batch_h.py'); h=importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
ARMS=train.ARMS; TASKS=('PVC','PAC','AF','RBBB')

def metrics(y,mask,p):
    result={}
    for j,t in enumerate(TASKS):
        v=mask[:,j]>0; yy=y[v,j]; pp=p[v,j]; both=len(np.unique(yy))==2
        result[t]={'AP':float(average_precision_score(yy,pp)) if both else None,'AUROC':float(roc_auc_score(yy,pp)) if both else None,'Brier':float(brier_score_loss(yy,pp)) if len(yy) else None}
    vals=[result[t]['AP'] for t in TASKS]; result['macro_AP']=float(np.mean(vals)) if all(x is not None for x in vals) else None
    return result

def main():
    d,_=train.setup(); ids=np.flatnonzero(d['role']=='V'); rows=d['rows'][ids]; pos={int(x):i for i,x in enumerate(ids)}
    with np.load(OUT/'preds_seed101.npz') as z:
        assert np.array_equal(z['rows'],rows); ps={a:z[a].copy() for a in ARMS}; vp={k:z[k].copy() for k in z.files if '__' in k}
    with np.load(N/'preds_seed101.npz') as z:
        assert np.array_equal(z['rows'],rows); ps['batch_n_ref']=z['dual_window_aligned'].copy()
    with np.load(H/'target_predictions.npz') as z:
        assert np.array_equal(z['rows'],rows); hp=z['unified_strong_base_disagree_arb'][0].copy()
    ps['batch_h_ref']=hp; fused=np.full_like(hp,np.nan); weights={}; choices={}
    h.CTX=h.setup()
    for held in train.base.HELD:
        _,_,va,te,ov,pt,_=h.job((101,held)); assert np.array_equal(vp[held+'__rows'],d['rows'][va])
        assert np.max(np.abs(pt['unified_strong_base_disagree_arb']-hp[[pos[int(i)] for i in te]]))<1e-6
        scores={a:train.base.score(d['y4'][va],d['m4'][va],vp[held+'__'+a]) for a in ARMS}; best=max(scores,key=scores.get); choices[held]=best; weights[held]=[]
        for j in range(4):
            valid=d['m4'][va,j]>0; yy=d['y4'][va,j][valid]; ph=ov['unified_strong_base_disagree_arb'][valid,j]; pn=vp[held+'__'+best][valid,j]
            def loss(w):
                p=np.clip((1-w)*ph+w*pn,1e-7,1-1e-7); return -np.mean(yy*np.log(p)+(1-yy)*np.log(1-p))
            w=float(minimize_scalar(loss,bounds=(0,1),method='bounded').x) if len(np.unique(yy))==2 else 0.
            weights[held].append(w); ix=[pos[int(i)] for i in te]; fused[ix,j]=(1-w)*hp[ix,j]+w*ps[best][ix,j]
    assert np.isfinite(fused).all(); ps['batch_h_plus_deep_validation_weighted']=fused
    sys.path.insert(0,str(ROOT/'.scratch/20261126-dual-engine-4disease-fusion-6seed-v2')); import evaluate
    cohorts={'pooled_3main':d['site'][ids]!='cpsc_supplemental','PTB-XL':d['site'][ids]=='ptb_xl','Chapman-Ningbo':d['site'][ids]=='chapman_ningbo','CPSC public':d['site'][ids]=='cpsc_public','CPSC supplemental':d['site'][ids]=='cpsc_supplemental'}
    report={}
    for name,sel in cohorts.items():
        ix=ids[sel]; y=d['y4'][ix].astype(int); mask=d['m4'][ix]; groups=np.char.add(np.char.add(d['source'][ix],'::'),d['groups'][ix]); _,inv=np.unique(groups,return_inverse=True); ng=int(inv.max()+1)
        draws=np.random.default_rng(488001).multinomial(ng,np.full(ng,1/ng),size=10000).astype(np.int16); entry={}; boot={}
        for arm,p in ps.items():
            p=p[sel]; entry[arm]=metrics(y,mask,p); boot[arm]={}
            for j,t in enumerate(TASKS):
                v=mask[:,j]>0; boot[arm][t]=evaluate.vectorized_ap_bootstrap(y[v,j],p[v,j],inv[v],draws) if len(np.unique(y[v,j]))==2 else None
        comparisons={}
        for arm in ARMS:
            comparisons[arm]={}
            for t in TASKS:
                x=boot[arm][t]; b=boot['batch_n_ref'][t]
                if x is None or b is None: comparisons[arm][t]=None; continue
                delta=x-b; delta=delta[np.isfinite(delta)]
                comparisons[arm][t]={'delta':entry[arm][t]['AP']-entry['batch_n_ref'][t]['AP'],'ci95':np.quantile(delta,[.025,.975]).tolist() if len(delta) else None,'valid_draws':len(delta)}
        report[name]={'records':len(ix),'patient_groups':ng,'metrics':entry,'paired_bootstrap_vs_batch_n':comparisons}
    (OUT/'summary_batch_p.json').write_text(json.dumps({'cohorts':report,'bootstrap_draws':10000,'chosen_by_non_target_v':choices,'fusion_weights':weights,'fusion_protocol':'non-target V exploratory; H validation predictions are not full pipeline out-of-fold'},indent=2)+'\n')
    lines=[]
    for name,r in report.items():
        lines+=['# '+name,'','| 模型 | PVC AP | PAC AP | AF AP | RBBB AP | 宏 AP |','|---|---:|---:|---:|---:|---:|']
        for arm,m in r['metrics'].items():
            values=[m[t]['AP'] for t in TASKS]+[m['macro_AP']]; lines.append('| '+arm+' | '+' | '.join('NA' if x is None else f'{x:.6f}' for x in values)+' |')
        lines.append('')
    (OUT/'tables_batch_p.md').write_text('\n'.join(lines)+'\n')
    def write_csv(name,entries,fields):
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(entries)
    pooled=report['pooled_3main']['metrics']; result=[]
    for arm in ARMS:
        for t in TASKS: result.append({'model':arm,'seed':'101','disease':t,**pooled[arm][t]})
    write_csv('verify_results.csv',result,['model','seed','disease','AP','AUROC','Brier'])
    (OUT/'verify_metadata.json').write_text(json.dumps({'seeds':[101],'script_sha256':hashlib.sha256((OUT/'train_batch_p.py').read_bytes()).hexdigest(),'data_version':'frozen T/V'},indent=2)+'\n')
    for f,held in enumerate(train.base.HELD):
        paths={}
        for label,selection in [('train',(d['source']!=held)&(d['role']=='T')),('validation',(d['source']!=held)&(d['role']=='V')),('held_validation',(d['source']==held)&(d['role']=='V'))]:
            ix=np.flatnonzero(selection); name=f'fold_{f}_{label}.csv'; paths[label]=name
            write_csv(name,[{'id':str(d['rows'][i]),'group':str(d['source'][i])+'::'+str(d['groups'][i])} for i in ix],['id','group'])
        spec={'logs':[str(OUT/'.runs/batch-p-deep-beatmil-seed101/run.log')],'success_patterns':['BATCH_P_FULL_COMPLETE'],'splits':paths,'id_column':'id','group_column':'group','metadata':'verify_metadata.json','results_table':'verify_results.csv','models':list(ARMS),'metrics':['AP','Brier','AUROC'],'results_dir':'.','min_seeds':1}
        (OUT/f'verify_spec_fold_{f}.json').write_text(json.dumps(spec,indent=2)+'\n')
    print('BATCH_P_SUMMARY_COMPLETE',flush=True)
if __name__=='__main__': main()
