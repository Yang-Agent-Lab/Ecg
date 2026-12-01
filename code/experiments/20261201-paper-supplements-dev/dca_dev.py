import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import json
import numpy as np
R=Path('<SERVER_DATA_ROOT>')
O=R/'07_paper_supplements_dev'
B=R/'03_core_batches_scratch'
cache=np.load(R/'05_wuke_step1_cpu_check/dev7112_commutator_cache.npz')
rows=cache['rows']; role=cache['role']; assert len(rows)==7112 and len(np.unique(rows))==7112 and set(role)<={'T','V'}
ref=np.load(B/'20261127-deepecg-ssl-zero-overlap-screen/stage1_predictions.npz')
vr=ref['val_rows']; y=ref['y_val'][:,0].astype(int); mask=ref['pooled_3main_mask'].astype(bool)
ix={int(r):i for i,r in enumerate(rows)}
assert len(vr)==1764 and mask.sum()==1556 and all(int(r) in ix and role[ix[int(r)]]=='V' for r in vr)
assert set(np.unique(y))<={0,1}
h=np.load(B/'20261127-dual-engine-unified-081-074-6seed/target_predictions.npz')
assert np.array_equal(h['rows'],vr)
arms=('unified_strong_base_disagree_arb','dual_no_riem_sham','unified_euc_matched')
out={'status':'partial','scope':'development validation only','n_development':len(rows),'n_evaluation':len(vr),'sections':{'radius':{'status':'not_run'},'perturbation':{'status':'not_run'},'case_studies':{'status':'not_run'},'inference_timing':{'status':'not_run'}},'dca_calibration':{}}
for pop,select in [('main_3',mask),('all_4',np.ones(len(y),bool))]:
 yy=y[select]; n=len(yy); th=np.arange(1,51)/100
 result={'n':n,'positives':int(yy.sum()),'thresholds':th.tolist(),'treat_all':(yy.mean()-(1-yy.mean())*th/(1-th)).tolist(),'treat_none':[0.]*len(th),'arms':{}}
 for arm in arms:
  p=h[arm].mean(axis=0)[:,0][select]; assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
  net=[float(((p>=t)&(yy==1)).sum()/n-((p>=t)&(yy==0)).sum()/n*t/(1-t)) for t in th]
  bins=[]; ece=0.
  for i in range(10):
   sel=(p>=i/10)&(p<((i+1)/10) if i<9 else p<=1)
   count=int(sel.sum())
   if count:
    conf=float(p[sel].mean()); freq=float(yy[sel].mean()); ece+=count/n*abs(conf-freq)
   else: conf=freq=None
   bins.append({'lower':i/10,'upper':(i+1)/10,'n':count,'mean_probability':conf,'observed_fraction':freq})
  result['arms'][arm]={'net_benefit':net,'calibration_bins':bins,'brier':float(np.mean((p-yy)**2)),'ece':float(ece)}
 out['dca_calibration'][pop]=result
out['sections']['dca_calibration']={'status':'completed','note':'Development evaluation predictions; 10 equal-width bins.'}
(O/'summary_paper_supplements_dev.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
print('DCA and calibration completed',flush=True)
