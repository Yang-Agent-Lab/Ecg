#!/usr/bin/env python3
"""Read-only development-set audit and verification inputs for Batch J."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import csv, json, sys, hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

ROOT=Path('<SERVER_CODE_ROOT>')
S=ROOT/'.scratch'; OUT=S/'20261127-subband25-pure-metric-and-learnable-w-6seed'
for p in sorted(S.glob('*')):
    if p.is_dir(): sys.path.append(str(p))
sys.path.extend((str(S),str(ROOT/'releases/stable-geometry-continuation-20261106-r1')))
import mt4_stage2_riemann_concat_and_mlp_6seed_20261124 as stage
HELD=('PTB-XL','Chapman-Ningbo','CPSC')
SITES=('ptb_xl','chapman_ningbo','cpsc_public')
SEEDS=range(101,107)
ARMS=('fixed_w_riem_ref','fixed_w_euc_exact','learnable_w_riem','learnable_w_euc','swap_riemW_eucMetric','swap_eucW_riemMetric')

def read(seed,held,arm):
    folder='training' if arm.startswith('fixed_') else 'part2_training'
    with np.load(OUT/folder/f'seed{seed}'/f'{held}__{arm}.npz',allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}

def main():
    data=stage.mt4.load_tv_data_with_4tasks(ROOT)
    assert len(data['rows'])==7112 and set(data['role']) <= {'T','V'}
    with np.load(OUT/'features_part1.npz',allow_pickle=False) as z: ws=z['projection_W'].copy()
    shifts=[]; chunks={a:[] for a in ARMS}; labels=[]; groups=[]; rows=[]
    for f,(held,site) in enumerate(zip(HELD,SITES)):
        idx=np.flatnonzero((data['source']==held)&(data['role']=='V')); sub=data['site'][idx]==site
        chosen=idx[sub]; labels.append(data['y'][chosen].astype(int)); groups.extend(site+'::'+str(g) for g in data['groups'][chosen])
        for arm in ARMS:
            preds=[]
            for seed in SEEDS:
                z=read(seed,held,arm)
                assert np.array_equal(z['tgt_idx'],idx)
                assert np.all(data['source'][z['val_idx']] != held) and np.all(data['role'][z['val_idx']]=='V')
                p=z['tgt_probs_cal'][sub]; assert np.isfinite(p).all(); preds.append(p)
                if arm.startswith('learnable_'):
                    w=z['w']; orth=float(np.linalg.norm(w.T@w-np.eye(8)))
                    delta=float(np.linalg.norm(w@w.T-ws[f]@ws[f].T))
                    assert orth < 1e-5
                    shifts.append({'held':held,'seed':seed,'arm':arm,'subspace_fro':delta,'orthogonality_fro':orth,
                                   'best_epoch':int(z['best_ep']),'regularizer':float(z['reg']),
                                   'candidate_val_ap':z['candidate_val_ap'].tolist()})
            chunks[arm].append(np.stack(preds))
    y=np.concatenate(labels); groups=np.asarray(groups); assert len(y)==1556 and len(np.unique(groups))==1484
    p={a:np.concatenate(chunks[a],axis=1) for a in ARMS}
    _,gi=np.unique(groups,return_inverse=True); ng=int(gi.max()+1)
    draws=np.random.default_rng(20261127).multinomial(ng,np.full(ng,1/ng),size=10000)
    boot={a:stage.vectorized_ap_bootstrap(y,p[a].mean(0),gi,draws) for a in ARMS}
    ap={a:float(average_precision_score(y,p[a].mean(0))) for a in ARMS}
    pairs=(('learnable_w_riem','fixed_w_riem_ref'),('learnable_w_riem','learnable_w_euc'),
           ('learnable_w_riem','swap_riemW_eucMetric'),('learnable_w_euc','swap_eucW_riemMetric'),
           ('swap_riemW_eucMetric','fixed_w_euc_exact'),('swap_eucW_riemMetric','fixed_w_riem_ref'))
    contrasts={}
    for a,b in pairs:
        d=boot[a]-boot[b]; d=d[np.isfinite(d)]
        ds=[float(average_precision_score(y,x)-average_precision_score(y,z)) for x,z in zip(p[a],p[b])]
        contrasts[a+'_minus_'+b]={'delta':ap[a]-ap[b],'ci95':np.quantile(d,[.025,.975]).tolist(),
          'p_two_sided':min(1.,float(2*min((np.sum(d<=0)+1)/(len(d)+1),(np.sum(d>=0)+1)/(len(d)+1)))),
          'seed_deltas':ds,'positive':sum(x>0 for x in ds),'negative':sum(x<0 for x in ds),'ties':sum(x==0 for x in ds),
          'prediction_max_abs_diff':float(np.max(np.abs(p[a]-p[b])))}
    for arm in ARMS:
        for k,seed in enumerate(SEEDS): rows.append({'model':arm,'seed':seed,'ap':float(average_precision_score(y,p[arm][k]))})
    with (OUT/'audit_per_seed.csv').open('w',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=['model','seed','ap']); wr.writeheader(); wr.writerows(rows)
    # R2 checks one explicit LOSO fold; the other two folds are separately audited above.
    fold=HELD[0]
    for role,ids in {'train':np.flatnonzero((data['source']!=fold)&(data['role']=='T')),
                     'validation':np.flatnonzero((data['source']!=fold)&(data['role']=='V')),
                     'held_validation':np.flatnonzero((data['source']==fold)&(data['role']=='V'))}.items():
        with (OUT/('audit_split_'+role+'.csv')).open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=['id','group']); wr.writeheader()
            for i in ids: wr.writerow({'id':int(data['rows'][i]), 'group':str(data['source'][i])+'::'+str(data['groups'][i])})
    script=OUT/'run_batch_j_part2.py'
    meta={'seeds':list(SEEDS),'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),
          'data_version':'frozen development T/V, 7112 records; locked sets excluded',
          'run_time':datetime.now(timezone.utc).isoformat(),'training_batch_size':256,
          'baseline_batch_size':64,'r2_scope':'PTB-XL held fold; other held folds additionally checked by audit script'}
    (OUT/'audit_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    result={'ap':ap,'contrasts':contrasts,'projection_shifts':shifts,
            'caveat':'batch size 256 vs fixed baseline 64; no matched batch-size control',
            'scope':'development T/V only; full pipeline patient OOF not established'}
    (OUT/'audit_attribution.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'min_shift':min(x['subspace_fro'] for x in shifts),'max_shift':max(x['subspace_fro'] for x in shifts),
        'zero_epoch':sum(x['best_epoch']==0 for x in shifts),'count':len(shifts),'contrasts':contrasts},allow_nan=False),flush=True)

if __name__=='__main__': main()
