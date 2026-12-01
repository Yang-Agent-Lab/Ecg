import csv,json,numpy as np
from pathlib import Path
from sklearn.metrics import average_precision_score
b=Path('<SERVER_DATA_ROOT>'); d=b/'01_core_datasets/data-science-three-source-20261106-v1'; sp=Path('<SERVER_CODE_ROOT>/execution/pvc-sourcewise-development-20261116-v1/splits'); f=b/'03_core_batches_scratch/20261127-subband25-pure-metric-and-learnable-w-6seed'
with (d/'records.csv').open() as h: records=list(csv.DictReader(h))
with np.load(b/'06_locked_eval_e/prep/dryrun/dryrun_dev_diagnostic_predictions.npz') as z, np.load(f/'part1_dual_2x2_predictions.npz') as q:
 rows=z['rows']; allowed=set().union(*(set(json.loads((sp/(s+'.json')).read_text())['splits']['V']['row_indices']) for s in ('PTB-XL','Chapman-Ningbo','CPSC'))); assert set(rows)==allowed
 ix=np.array([i for i,k in enumerate(rows) if records[int(k)]['source']!='CPSC' or records[int(k)]['record_id'].startswith('A')]); rr=rows[ix]; lookup={int(x):i for i,x in enumerate(q['rows'])}
 a=q['euc_base_euc_local'][:,[lookup[int(x)] for x in rr],0].mean(0); c=z['euc_base_euc_local'][:,ix,0].mean(0); y=np.load(d/'labels.npy',mmap_mode='r')[rr,0]; m=np.load(d/'masks.npy',mmap_mode='r')[rr,0].astype(bool); rr=rr[m];y=y[m];a=a[m];c=c[m]
 oa=np.argsort(-a,kind='stable');oc=np.argsort(-c,kind='stable'); changed=np.flatnonzero(oa!=oc); mism=np.flatnonzero(y[oa]!=y[oc]); print('dtype',a.dtype,c.dtype,'labels',np.unique(y,return_counts=True),'order_changes',len(changed),'label_changes',len(mism),'ties',len(a)-len(np.unique(a)),len(c)-len(np.unique(c)))
 for k in changed[:20]: print('rank',int(k),'historical',int(rr[oa[k]]),int(y[oa[k]]),repr(float(a[oa[k]])),repr(float(c[oa[k]])),'live',int(rr[oc[k]]),int(y[oc[k]]),repr(float(a[oc[k]])),repr(float(c[oc[k]])))
 print('AP',average_precision_score(y,a),average_precision_score(y,c),'manual',np.mean(np.cumsum(y[oa])[y[oa]==1]/(np.flatnonzero(y[oa]==1)+1)),np.mean(np.cumsum(y[oc])[y[oc]==1]/(np.flatnonzero(y[oc]==1)+1)))
 for name,scores in [('historical',a),('current',c)]:
  vals,counts=np.unique(scores,return_counts=True)
  for val in vals[counts>1]:
   idx=np.flatnonzero(scores==val)
   print('tie',name,'score',repr(float(val)),'rows',rr[idx].tolist(),'labels',y[idx].tolist(),'other_scores',(c if name=='historical' else a)[idx].tolist())
 pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
 reference_relation=np.sign(a[pos,None]-a[None,neg]); current_relation=np.sign(c[pos,None]-c[None,neg])
 print('positive_negative_relation_changes',int(np.count_nonzero(reference_relation!=current_relation)))
 corrected=c.copy(); split_groups=[]
 for value in np.unique(a):
  ids=np.flatnonzero(a==value)
  if len(ids)<2 or np.ptp(c[ids])==0: continue
  corrected[ids]=np.mean(c[ids]); split_groups.append({'rows':rr[ids].tolist(),'labels':y[ids].tolist(),'historical_score':float(value),'current_score_range':float(np.ptp(c[ids])),'max_distance_from_historical':float(np.max(np.abs(c[ids]-value))),'same_label':bool(len(np.unique(y[ids]))==1)})
 corrected_ap=float(average_precision_score(y,corrected)); reference_ap=float(average_precision_score(y,a))
 print('split_groups',json.dumps(split_groups),'corrected_ap',repr(corrected_ap),'reference_ap',repr(reference_ap),'corrected_error',repr(abs(corrected_ap-reference_ap)))
