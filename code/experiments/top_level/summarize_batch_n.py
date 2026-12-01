#!/usr/bin/env python3
"""Summarize paired seed-101 development predictions, preserving missing metrics."""
import csv, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
import train_batch_n as train

ROOT=train.ROOT; OUT=train.OUT; ARMS=train.ARMS; HELD=train.HELD
sys.path.insert(0,str(ROOT/'.scratch/20261126-dual-engine-4disease-fusion-6seed-v2'))
import evaluate
TASKS=('PVC','PAC','AF','RBBB')

def metrics(y,mask,p):
    result={}
    for j,t in enumerate(TASKS):
        valid=mask[:,j]>0; yy=y[valid,j]; pp=p[valid,j]
        both=len(np.unique(yy))==2
        result[t]={'AP':float(average_precision_score(yy,pp)) if both else None,
                   'AUROC':float(roc_auc_score(yy,pp)) if both else None,
                   'Brier':float(brier_score_loss(yy,pp)) if len(yy) else None}
    aps=[result[t]['AP'] for t in TASKS]
    result['macro_AP']=float(np.mean(aps)) if all(x is not None for x in aps) else None
    return result

def main():
    d,_=train.setup(); ids=np.flatnonzero(d['role']=='V'); rows=d['rows'][ids]
    with np.load(OUT/'preds_seed101.npz') as z:
        assert np.array_equal(rows,z['rows']); predictions={arm:z[arm].copy() for arm in ARMS}
    hpath=ROOT/'.scratch/20261127-dual-engine-unified-081-074-6seed/target_predictions.npz'
    with np.load(hpath) as z:
        assert np.array_equal(rows,z['rows']); h=z['unified_strong_base_disagree_arb'][0]
    predictions['equal_weight_batch_h_reference']=(h+predictions['dual_window_aligned'])/2
    thresholds=json.loads((OUT/'thresholds_seed101.json').read_text())
    cohorts={'pooled_3main':d['site'][ids]!='cpsc_supplemental','PTB-XL':d['site'][ids]=='ptb_xl',
      'Chapman-Ningbo':d['site'][ids]=='chapman_ningbo','CPSC public':d['site'][ids]=='cpsc_public',
      'CPSC supplemental':d['site'][ids]=='cpsc_supplemental'}
    report={}
    for name,select in cohorts.items():
        ix=ids[select]; y=d['y4'][ix].astype(int); valid=d['m4'][ix]
        group=np.char.add(np.char.add(d['source'][ix],'::'),d['groups'][ix]); _,inv=np.unique(group,return_inverse=True)
        ng=int(inv.max()+1); draws=np.random.default_rng(488001).multinomial(ng,np.full(ng,1/ng),size=10000).astype(np.int16)
        arms={}; boots={}
        for arm,pall in predictions.items():
            p=pall[select]; arms[arm]={'metrics':metrics(y,valid,p)}; boots[arm]={}
            for j,t in enumerate(TASKS):
                v=valid[:,j]>0
                boots[arm][t]=evaluate.vectorized_ap_bootstrap(y[v,j],p[v,j],inv[v],draws) if len(np.unique(y[v,j]))==2 else None
            alarms=np.zeros(len(ix),bool)
            if arm in ARMS:
                for held in HELD:
                    sel=d['source'][ix]==held; tau=thresholds[held][arm][1]
                    if tau is not None: alarms[sel]=p[sel,1]>=tau
                af=(y[:,2]==1)&(y[:,0]==0)&(y[:,1]==0)&(valid[:,1]>0)&(valid[:,2]>0)&(valid[:,0]>0)
                pvc=(y[:,0]==1)&(y[:,2]==0)&(y[:,1]==0)&(valid[:,1]>0)&(valid[:,2]>0)&(valid[:,0]>0)
                arms[arm]['PAC_false_alarm_AF_only']={'n':int(af.sum()),'rate':float(alarms[af].mean()) if af.any() else None}
                arms[arm]['PAC_false_alarm_PVC_only']={'n':int(pvc.sum()),'rate':float(alarms[pvc].mean()) if pvc.any() else None}
        contrasts={}
        for arm in ARMS[:-1]:
            a=arms[ARMS[-1]]['metrics']['PAC']['AP']; b=arms[arm]['metrics']['PAC']['AP']
            x=boots[ARMS[-1]]['PAC']; z=boots[arm]['PAC']
            if a is None or b is None or x is None or z is None: contrasts[arm]=None; continue
            delta=x-z; delta=delta[np.isfinite(delta)]
            contrasts[arm]={'delta':a-b,'ci95':np.quantile(delta,[.025,.975]).tolist() if len(delta) else None,
                'p_two_sided':float(min(1,2*min((delta<=0).sum()+1,(delta>=0).sum()+1)/(len(delta)+1))) if len(delta) else None,
                'valid_draws':len(delta)}
        report[name]={'records':len(ix),'patient_groups':ng,'arms':arms,'candidate_minus_control_PAC':contrasts}
    (OUT/'summary_20261127_beatmil_screen.json').write_text(json.dumps({'cohorts':{'pooled_3main':report['pooled_3main']},'bootstrap_draws':10000,'seed':101,'thresholds':thresholds},indent=2)+'\n')
    (OUT/'per_cohort_20261127_beatmil_screen.json').write_text(json.dumps({'cohorts':{k:v for k,v in report.items() if k!='pooled_3main'}},indent=2)+'\n')
    for filename,names in [('tables_20261127_beatmil_screen.md',['pooled_3main']),('per_cohort_20261127_beatmil_screen.md',list(cohorts)[1:])]:
        lines=[]
        for name in names:
            lines += ['# '+name,'','| arm | PVC AP | PAC AP | AF AP | RBBB AP | macro AP |','|---|---:|---:|---:|---:|---:|']
            for arm,entry in report[name]['arms'].items():
                m=entry['metrics']; values=[m[t]['AP'] for t in TASKS]+[m['macro_AP']]
                lines.append('| '+arm+' | '+' | '.join('NA' if x is None else f'{x:.6f}' for x in values)+' |')
        (OUT/filename).write_text('\n'.join(lines)+'\n')
    # R1-R8 input files: explicit seed count is exploratory (one seed).
    results=[]
    for arm,entry in report['pooled_3main']['arms'].items():
        if arm not in ARMS: continue
        for disease in TASKS:
            m=entry['metrics'][disease]; results.append({'model':arm,'seed':'101','disease':disease,'AP':m['AP'],'Brier':m['Brier'],'AUROC':m['AUROC']})
    def write_csv(name,entries,fields):
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(entries)
    write_csv('verify_results.csv',results,['model','seed','disease','AP','Brier','AUROC'])
    for role in ('T','V'):
        idx=np.flatnonzero(d['role']==role)
        write_csv('split_'+role+'.csv',[{'id':str(d['rows'][i]),'group':str(d['source'][i])+'::'+str(d['groups'][i])} for i in idx],['id','group'])
    (OUT/'verify_metadata.json').write_text(json.dumps({'seeds':[101],'script_sha256':hashlib.sha256((OUT/'train_batch_n.py').read_bytes()).hexdigest(),'data_version':'frozen T/V','run_time':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
    spec={'logs':[str(ROOT/'.runs/batch-n-dualwindow-seed101/run.log')],'success_patterns':['BATCH_N_FULL_COMPLETE'],'splits':{'train':'split_T.csv','validation':'split_V.csv'},'id_column':'id','group_column':'group','metadata':'verify_metadata.json','results_table':'verify_results.csv','models':list(ARMS),'metrics':['AP','Brier','AUROC'],'results_dir':'.','min_seeds':1}
    (OUT/'verify_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    for number,held in enumerate(HELD):
        names={}
        for label,selection in [('train',(d['source']!=held)&(d['role']=='T')),('validation',(d['source']!=held)&(d['role']=='V')),('held_validation',(d['source']==held)&(d['role']=='V'))]:
            index=np.flatnonzero(selection); name=f'fold_{number}_{label}.csv'; names[label]=name
            write_csv(name,[{'id':str(d['rows'][i]),'group':str(d['source'][i])+'::'+str(d['groups'][i])} for i in index],['id','group'])
        folded=dict(spec); folded['splits']=names
        (OUT/f'verify_spec_fold_{number}.json').write_text(json.dumps(folded,indent=2)+'\n')
    print('BATCH_N_SUMMARY_COMPLETE',flush=True)

if __name__=='__main__': main()
