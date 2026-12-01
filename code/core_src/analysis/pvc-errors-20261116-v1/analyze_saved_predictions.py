import csv, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'reports/analysis/pvc-errors-20261116-v1'
BASE = ROOT/'experiments/pvc-ten-model-comparison-20261115-v1'
MOD = ROOT/'execution/pvc-inception-modules-20261115-v1'
AXIS = ROOT/'execution/pvc-inception-axis-vha-20261115-v1'
dirs = {'inception': BASE/'formal-v1/inception_alternate', 'mamba': BASE/'formal-v1/mamba_default'}
dirs.update({n: MOD/'formal-v1'/n for n in ['dsc','sparse','memory','dsc_sparse','dsc_memory']})
dirs.update({n: AXIS/'formal-v1'/n for n in ['axis','vha','axis_vha']})
logs = {BASE: BASE/'formal-v1.log', MOD: MOD/'formal-v1.log', AXIS: AXIS/'formal.log'}
inputs = [BASE/'formal-v1/selected_10.csv', BASE/'frozen-input-v2/records.csv', BASE/'frozen-input-v2/receipt.json', MOD/'EXECUTION_CONTRACT.md', AXIS/'EXECUTION_CONTRACT.md', BASE/'configs.json', MOD/'configs.json', AXIS/'configs.json', *logs.values()]
for d in dirs.values(): inputs.extend([d/'result.json',d/'predictions_T.csv',d/'predictions_V.csv'])
OUT.mkdir(parents=True, exist_ok=True)
def save(name, rows): pd.DataFrame(rows).to_csv(OUT/name,index=False)
records=pd.read_csv(BASE/'frozen-input-v2/records.csv')
assert not records.cache_key.duplicated().any()
results={n:json.loads((d/'result.json').read_text()) for n,d in dirs.items()}
pred={}; metrics=[]; ranks=[]; top=[]; history=[]; comparisons=[]; change=[]; pair_auc=[]; negative=[]; summary=[]
for split, expected in [('T',(2413,2082,124)),('V',(587,521,28))]:
    rr=records[records.split==split].set_index('cache_key')
    assert (len(rr),rr.patient_group.nunique(),int(rr.label.sum()))==expected
    for n,d in dirs.items():
        p=pd.read_csv(d/f'predictions_{split}.csv').set_index('cache_key')
        assert not p.index.duplicated().any() and set(p.index)==set(rr.index)
        p=p.loc[rr.index]; assert np.array_equal(p.label.to_numpy(),rr.label.to_numpy())
        y=p.label.to_numpy().astype(int); s=p.score.to_numpy(); assert np.isfinite(s).all() and ((s>=0)&(s<=1)).all()
        pred[n,split]=p
        pos=y==1; neg=~pos; guess=s>=.5; tp=int((guess&pos).sum()); fp=int((guess&neg).sum()); fn=int((~guess&pos).sum()); tn=int((~guess&neg).sum())
        ap=average_precision_score(y,s); auc=roc_auc_score(y,s)
        if split=='V':
            for k,v in [('AP',ap),('AUROC',auc),('Brier',brier_score_loss(y,s))]: assert abs(results[n][k]-v)<1e-10, (n,k,results[n][k],v)
        metrics.append(dict(model=n,split=split,n=len(y),groups=rr.patient_group.nunique(),positive=int(pos.sum()),AP=ap,AUROC=auc,Brier=brier_score_loss(y,s),F1=f1_score(y,guess,zero_division=0),precision=precision_score(y,guess,zero_division=0),recall=recall_score(y,guess,zero_division=0),TP=tp,FP=fp,FN=fn,TN=tn,**{k:results[n].get(k) for k in ['fit_seconds','prediction_seconds','best_epoch','epochs','parameter_count']}))
        if split!='V': continue
        unique=np.unique(s)[::-1]; cumulative=0; cumulative_pos=0; contributions={}
        for value in unique:
            m=s==value; cumulative+=int(m.sum()); cumulative_pos+=int((m&pos).sum())
            contributions[value]=cumulative_pos/cumulative/int(pos.sum())
        assert abs(sum(contributions[x] for x in s[pos])-ap)<1e-12
        pair=(s[pos,None]>s[neg][None,:]).astype(float)+.5*(s[pos,None]==s[neg][None,:]); assert abs(pair.mean()-auc)<1e-12
        for i in np.flatnonzero(pos):
            higher=s>s[i]; tie=s==s[i]
            ranks.append(dict(model=n,cache_key=p.index[i],score=s[i],rank_min=int(higher.sum())+1,rank_max=int(higher.sum()+tie.sum()),negative_strictly_ahead=int((higher&neg).sum()),negative_tied=int((tie&neg).sum()),AP_contribution=contributions[s[i]]))
        for i in np.flatnonzero(neg):
            negative.append(dict(model=n,cache_key=p.index[i],score=s[i],positive_strictly_behind=int((s[pos]<s[i]).sum()),positive_tied=int((s[pos]==s[i]).sum())))
        for k in (10,28,50):
            boundary=np.sort(s)[::-1][k-1]; above=s>boundary; tied=s==boundary; slots=k-int(above.sum()); a=int((above&pos).sum()); pt=int((tied&pos).sum()); nt=int((tied&neg).sum())
            low=a+max(0,slots-nt); high=a+min(slots,pt)
            top.append(dict(model=n,k=k,positive_min=low,positive_max=high,negative_min=k-high,negative_max=k-low,boundary_tie_count=int(tied.sum()),boundary_slots=slots,boundary_score=boundary))
for ref in dirs:
    for cand in dirs:
        if ref==cand: continue
        a=pred[ref,'V']; b=pred[cand,'V']; y=a.label.to_numpy().astype(int); x=a.score.to_numpy(); z=b.score.to_numpy(); ids=a.index.to_numpy()
        for label,kind in [(0,'FP'),(1,'FN')]:
            group=y==label; ae=group & ((x>=.5) if label==0 else (x<.5)); be=group & ((z>=.5) if label==0 else (z<.5))
            repaired=ae&~be; added=~ae&be; both=ae&be
            assert be.sum()==ae.sum()-repaired.sum()+added.sum()
            comparisons.append(dict(reference=ref,candidate=cand,error=kind,reference_errors=int(ae.sum()),candidate_errors=int(be.sum()),shared=int(both.sum()),repaired=int(repaired.sum()),added=int(added.sum())))
            for i in np.flatnonzero(repaired|added): change.append(dict(reference=ref,candidate=cand,error=kind,change='repaired' if repaired[i] else 'added',cache_key=ids[i]))
        p=y==1; q=y==0
        def pairscore(s): return (s[p,None]>s[q][None,:]).astype(float)+.5*(s[p,None]==s[q][None,:])
        delta=pairscore(z)-pairscore(x)
        pair_auc.append(dict(reference=ref,candidate=cand,pairs=delta.size,improved=int((delta>0).sum()),worsened=int((delta<0).sum()),unchanged=int((delta==0).sum()),net_pair_credit=float(delta.sum()),auc_change=float(delta.mean())))
for base,log in logs.items():
    pending=[]
    for line in log.read_text().splitlines():
        try: obj=json.loads(line)
        except ValueError: continue
        if obj.get('event')=='epoch_end': pending.append(obj)
        elif 'model' in obj and 'AP' in obj:
            name=obj['model']; variant=obj.get('variant'); key=name if base!=BASE else (name if (name,variant) in [('inception','alternate'),('mamba','default')] else None)
            if key in dirs:
                assert len(pending)==results[key]['epochs'], (key,len(pending))
                for row in pending: history.append(dict(model=key,**row))
                best=results[key]['best_epoch']; assert abs(pending[best-1]['val_ap']-results[key]['AP'])<1e-10
                summary.append(dict(model=key,best_epoch=best,actual_epochs=len(pending),best_val_ap=pending[best-1]['val_ap'],last_val_ap=pending[-1]['val_ap'],last_minus_best=pending[-1]['val_ap']-pending[best-1]['val_ap'],first_train_loss=pending[0]['train_loss'],last_train_loss=pending[-1]['train_loss'],val_auroc_per_epoch='NA'))
            pending=[]
assert len(summary)==10
rankdf=pd.DataFrame(ranks); pivot=rankdf.pivot(index='cache_key',columns='model',values='AP_contribution');
for n in dirs: pivot[n+'_delta_vs_inception']=pivot[n]-pivot['inception']
pivot.to_csv(OUT/'positive_ap_contribution_comparison.csv')
for name,rows in [('metrics.csv',metrics),('positive_rank.csv',ranks),('negative_rank.csv',negative),('top_k.csv',top),('error_comparisons.csv',comparisons),('record_error_changes.csv',change),('auc_pair_changes.csv',pair_auc),('epoch_history.csv',history),('epoch_summary.csv',summary)]: save(name,rows)
manifest={'root':str(ROOT),'files':[{ 'path':str(p.relative_to(ROOT)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest(), 'bytes':p.stat().st_size} for p in inputs], 'schema':{'prediction':['cache_key','label','score'],'records':list(records.columns),'epoch':['event','epoch','train_loss','val_ap','lr']},'alignment':'unique cache_key, exact set and labels across each model versus frozen split; T 2413/2082/124; V 587/521/28','self_checks':'AP tied-group contribution sum and sklearn; AUROC pair half-ties and sklearn; V AP/AUROC/Brier equal saved result; all directed FP/FN accounting identities; log best AP and epoch count','top_k':'tie boundary positive count min/max; no ID tie-break','co_labels_quality':'NA: no such columns in frozen records; no new extraction','scope':'saved predictions and logs only; V selection set; single seed'}
(OUT/'input_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('completed',len(metrics),'split/model metrics;',len(ranks),'positive ranks;',len(comparisons),'error comparisons;',len(history),'epoch rows')
