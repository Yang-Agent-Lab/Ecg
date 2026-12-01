import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import json, importlib.util
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
R=Path('<SERVER_DATA_ROOT>/07_paper_supplements_dev/part_b_af_pac_radius_cases')
spec=importlib.util.spec_from_file_location('b3',R/'run_b3_af_pac_cases.py'); b3=importlib.util.module_from_spec(spec); spec.loader.exec_module(b3)
data=b3.load_data(); a=np.load(R/'batch_h_val_and_tgt_preds.npz',allow_pickle=False)
for k in ('rows','role','source','site','groups','y4'): assert np.array_equal(data[k],a[k]), k
assert len(data['rows'])==7112 and set(data['role']) <= {'T','V'}
helds=('PTB-XL','Chapman-Ningbo','CPSC'); tasks=('PVC','PAC','AF','RBBB'); raw=('dual_no_riem_sham','unified_strong_base_disagree_arb','unified_euc_matched'); adapted='unified_disease_adapted_af_global'; arms=(*raw,adapted)
vrows=np.flatnonzero(a['role']=='V'); position={int(x):i for i,x in enumerate(vrows)}; n=len(vrows)
pred={arm:np.full((n,4),np.nan) for arm in arms}; flag={arm:np.zeros((n,4),bool) for arm in arms}; spflag={arm:np.zeros((n,4),bool) for arm in arms}; pac={}; thresholds={}
def cut(y,p):
 pr,re,t=precision_recall_curve(y,p); f=np.divide(2*pr[:-1]*re[:-1],pr[:-1]+re[:-1],out=np.zeros_like(t),where=(pr[:-1]+re[:-1])>0); return float(t[np.argmax(f)])
def sp95(y,p):
 q=np.sort(p[y==0]); return float(np.nextafter(q[len(q)-int(.05*len(q))-1],np.inf))
def stats(y,q):
 tp=int(np.sum(q & (y==1))); fp=int(np.sum(q & (y==0))); fn=int(np.sum(~q & (y==1))); tn=int(np.sum(~q & (y==0)))
 return {'n':int(len(y)),'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,'Precision':tp/(tp+fp) if tp+fp else 0.,'Recall':tp/(tp+fn) if tp+fn else 0.,'Specificity':tn/(tn+fp) if tn+fp else 0.,'TP':tp,'FP':fp,'FN':fn,'TN':tn}
for held in helds:
 val=a[f'101__{held}__val_idx']; tgt=a[f'101__{held}__tgt_idx']; assert np.all(a['role'][val]=='V') and np.all(a['role'][tgt]=='V') and not set(a['source'][val]) & set(a['source'][tgt]); ix=np.array([position[int(i)] for i in tgt]); thresholds[held]={}
 for arm in arms:
  orig=arm if arm!=adapted else raw[1]; pv=np.mean([a[f'{s}__{held}__{orig}__oof'] for s in range(101,107)],axis=0); pt=np.mean([a[f'{s}__{held}__{orig}__pred'] for s in range(101,107)],axis=0)
  if arm==adapted:
   pv[:,2]=np.mean([a[f'{s}__{held}__{raw[0]}__oof'][:,2] for s in range(101,107)],axis=0); pt[:,2]=np.mean([a[f'{s}__{held}__{raw[0]}__pred'][:,2] for s in range(101,107)],axis=0)
  pred[arm][ix]=pt
  for j in range(4): flag[arm][ix,j]=pt[:,j]>=cut(a['y4'][val,j],pv[:,j]); spflag[arm][ix,j]=pt[:,j]>=sp95(a['y4'][val,j],pv[:,j])
  if arm not in raw[:2]: continue
  y=a['y4'][val,1]; p=pv[:,1]; sources=a['source'][val]; ss=np.unique(sources); assert len(ss)==2
  candidates=np.unique(p); scores=np.array([np.mean([stats(y[sources==s],p[sources==s]>=t)['F1'] for s in ss]) for t in candidates]); ts={'pooled_val_max_f1':cut(y,p),'source_equal_macro_f1':float(candidates[np.argmax(scores)]),'mean_source_tau':float(np.mean([cut(y[sources==s],p[sources==s]) for s in ss])),'fixed_sp95':float(np.quantile(p[y==0],.95)),'fixed_sp98':float(np.quantile(p[y==0],.98))}; thresholds[held][arm]=ts
  for name,t in ts.items():
   key=(arm,name); pac.setdefault(key,np.zeros(n,bool)); pac[key][ix]=pt[:,1]>=t
assert all(np.isfinite(v).all() for v in pred.values())
def boot_ap(y,p,inv,draws):
 order=np.argsort(-p,kind='stable'); yy=y[order]; inv=inv[order]; ps=p[order]; ends=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1]; result=[]
 for start in range(0,len(draws),128):
  w=draws[start:start+128,inv]; cp=np.cumsum(w*yy,axis=1)[:,ends]; ct=np.cumsum(w,axis=1)[:,ends]; inc=np.diff(np.concatenate([np.zeros((len(w),1)),cp],axis=1),axis=1); denom=cp[:,-1]; ap=np.divide(np.sum(np.divide(cp,ct,out=np.zeros_like(cp,dtype=float),where=ct>0)*inc,axis=1),denom,out=np.full(len(w),np.nan),where=denom>0); result.extend(ap)
 return np.asarray(result)
out={'status':'completed','bootstrap_draws':10000,'bootstrap_seed':488001,'bootstrap_method':'paired patient-group bootstrap stratified within source; percentile 95% CI; two-sided p = min(1, 2*(min(count(delta<=0),count(delta>=0))+1)/(valid+1)); thresholds fixed from non-target V','limitation':'Non-target V reuses existing Stage 2 checkpoints and calibration; not full-pipeline patient-level out-of-fold.','thresholds':thresholds,'cohorts':{},'pac':{}}
lines=['# AF disease-adapted and PAC workpoints','','Non-target V reuses existing Stage 2 checkpoints and calibration; this is not full-pipeline patient-level out-of-fold.','','## Disease-adapted metrics']
for cohort,mask in [('pooled_3main',a['site'][vrows]!='cpsc_supplemental'),('all_4cohorts',np.ones(n,bool))]:
 y=a['y4'][vrows][mask]; src=a['source'][vrows][mask]; gr=a['groups'][vrows][mask]; _,inv=np.unique(np.char.add(np.char.add(src,'::'),gr),return_inverse=True); ng=inv.max()+1; assert len(y)==(1556 if cohort=='pooled_3main' else 1764); assert cohort!='pooled_3main' or ng==1484
 rng=np.random.default_rng(488001); draws=np.zeros((10000,ng),dtype=np.int16)
 for s in np.unique(src):
  ids=np.unique(inv[src==s]); draws[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=10000)
 co={'records':len(y),'patient_groups':int(ng),'metrics':{},'contrasts':{}}; boots={}
 for arm in arms:
  p=pred[arm][mask]; mets={}; bs=[]
  for j,t in enumerate(tasks):
   yy=y[:,j]; q=flag[arm][mask,j]; sq=spflag[arm][mask,j]; mets[t]={'AP':float(average_precision_score(yy,p[:,j])),'F1_at_tau_V':stats(yy,q)['F1'],'Rec_at_Sp95':float(np.sum(yy*sq)/np.sum(yy)),'AUROC':float(roc_auc_score(yy,p[:,j])),'Brier':float(np.mean((yy-p[:,j])**2))}; bs.append(boot_ap(yy,p[:,j],inv,draws))
  mets['macro_AP']=float(np.mean([mets[t]['AP'] for t in tasks])); boots[arm]=np.stack(bs); co['metrics'][arm]=mets
 lines += [f'\n### {cohort} (n={len(y)}, patient groups={ng})','','| Arm | Disease | AP | F1@τV | Rec@Sp95 | AUROC | Brier |','|---|---|---:|---:|---:|---:|---:|']
 for arm in arms:
  for t in tasks:
   m=co['metrics'][arm][t]; lines.append('| '+arm+' | '+t+' | '+' | '.join(f'{m[k]:.6f}' for k in ('AP','F1_at_tau_V','Rec_at_Sp95','AUROC','Brier'))+' |')
  lines.append(f"| {arm} | Macro AP | {co['metrics'][arm]['macro_AP']:.6f} | — | — | — | — |")
 lines+=['','| Comparison | Endpoint | AP difference | 95% CI | two-sided p | valid draws |','|---|---|---:|---|---:|---:|']
 for control in (raw[1],raw[0],raw[2]):
  name=adapted+' - '+control; co['contrasts'][name]={}
  for j,t in enumerate((*tasks,'macro_AP')):
   aa=boots[adapted][j] if j<4 else np.mean(boots[adapted],axis=0); bb=boots[control][j] if j<4 else np.mean(boots[control],axis=0); d=aa-bb; d=d[np.isfinite(d)]; m=co['metrics']; delta=(m[adapted][t]['AP']-m[control][t]['AP']) if j<4 else (m[adapted][t]-m[control][t]); ci=np.quantile(d,[.025,.975]); p=min(1.,2*(min(np.sum(d<=0),np.sum(d>=0))+1)/(len(d)+1)); co['contrasts'][name][t]={'delta':float(delta),'ci95':ci.tolist(),'p_two_sided':float(p),'valid_draws':len(d)}; lines.append(f'| {name} | {t} | {delta:.6f} | [{ci[0]:.6f}, {ci[1]:.6f}] | {p:.6f} | {len(d)} |')
 out['cohorts'][cohort]=co
lines += ['','## PAC workpoints','','| Population | Arm | Strategy | n | F1 | Precision | Recall | Specificity | TP | FP | FN |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
main=a['site'][vrows]!='cpsc_supplemental'; site=a['site'][vrows]; populations=[('pooled_3main',main)]+[(str(s),main & (site==s)) for s in np.unique(site[main])]
for name,mask in populations:
 out['pac'][name]={}
 for (arm,strategy),q in pac.items():
  m=stats(a['y4'][vrows][mask,1],q[mask]); out['pac'][name].setdefault(arm,{})[strategy]=m; lines.append(f"| {name} | {arm} | {strategy} | {m['n']} | {m['F1']:.6f} | {m['Precision']:.6f} | {m['Recall']:.6f} | {m['Specificity']:.6f} | {m['TP']} | {m['FP']} | {m['FN']} |")
for p in (R/'summary_af_pac_final.json',R/'tables_af_pac_final.md'):
 if p.exists(): raise FileExistsError(p)
(R/'summary_af_pac_final.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n'); (R/'tables_af_pac_final.md').write_text('\n'.join(lines)+'\n'); print('COMPLETE',flush=True)
