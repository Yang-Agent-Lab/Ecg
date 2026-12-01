#!/usr/bin/env python3
"""Summarize completed Batch J development results, including H-gate reference."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import logit
from sklearn.metrics import average_precision_score

ROOT = Path('<SERVER_CODE_ROOT>')
S = ROOT/'.scratch'
OUT = S/'20261127-subband25-pure-metric-and-learnable-w-6seed'
sys.path.insert(0, str(OUT))
for p in sorted(S.glob('*')):
    if p.is_dir(): sys.path.append(str(p))
sys.path.extend((str(S), str(ROOT/'releases/stable-geometry-continuation-20261106-r1')))
import mt4_stage2_riemann_concat_and_mlp_6seed_20261124 as stage
import run_part1_dual as dual
H = dual.h
HELD = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')
SITES = (('ptb_xl', HELD[0], 'ptb_xl'), ('chapman_ningbo', HELD[1], 'chapman_ningbo'),
         ('cpsc_public', HELD[2], 'cpsc_public'), ('cpsc_supplemental', HELD[2], 'cpsc_supplemental'))
ARMS = ('fixed_w_riem_ref','fixed_w_euc_exact','learnable_w_riem','learnable_w_euc',
        'swap_riemW_eucMetric','swap_eucW_riemMetric')
SEEDS = tuple(range(101,107))
CTX = None

def prediction(seed, held, arm):
    base = 'training' if arm.startswith('fixed_') else 'part2_training'
    with np.load(OUT/base/f'seed{seed}'/f'{held}__{arm}.npz', allow_pickle=False) as z:
        return {k:z[k].copy() for k in ('val_idx','tgt_idx','val_probs_cal','tgt_probs_cal')}

def dual_job(task):
    seed, held = task
    data, local = CTX
    _, val, tgt = H.inputs.fold(data, held)
    with np.load(H.OLD/f'formal_{seed}_{held}.npz', allow_pickle=False) as z:
        H.inputs.identity(z['val_rows'], data['rows'][val], 'historical val')
        H.inputs.identity(z['target_rows'], data['rows'][tgt], 'historical target')
        fm = [z[f'fm_ft_mt4_only__{i}'].copy() for i in (0,1)]
        gru = [z[f'bigru_mt4_3axis_riem_raw__{i}'].copy() for i in (0,1)]
    learned = prediction(seed, held, 'learnable_w_riem')
    assert np.array_equal(learned['val_idx'], val) and np.array_equal(learned['tgt_idx'], tgt)
    gru[0][:,0], gru[1][:,0] = learned['val_probs_cal'], learned['tgt_probs_cal']
    lg = lambda x: logit(np.clip(x, 1e-12, 1-1e-12))
    x = [np.stack((lg(fm[k]),lg(gru[k])),axis=-1) for k in (0,1)]
    group = np.char.add(np.char.add(data['source'][val],'::'),data['groups'][val])
    out = np.empty((len(tgt),4))
    for j in range(4):
        _, p, info = H.b.nested_predict(x[0][:,j], local['e_riem'][val], data['y4'][val,j].astype(int), group,
                                        x[1][:,j], local['e_riem'][tgt], seed*100+j*10)
        assert info['zero_beta_max_error'] == 0 and info['optimizer_nonconvergence'] == 0
        out[:,j] = p
    return seed, held, tgt, out

def bootstrap(y, groups, predictions):
    _, inv = np.unique(groups, return_inverse=True)
    ng = int(inv.max()+1)
    draws = np.random.default_rng(20261127).multinomial(ng,np.full(ng,1/ng),size=10000)
    aps = {a:float(average_precision_score(y,p.mean(0))) for a,p in predictions.items()}
    seeds = {a:[float(average_precision_score(y,x)) for x in p] for a,p in predictions.items()}
    boots = {a:stage.vectorized_ap_bootstrap(y,p.mean(0),inv,draws) for a,p in predictions.items()}
    contrasts = {}
    for a,b in (('fixed_w_riem_ref','fixed_w_euc_exact'),('learnable_w_riem','fixed_w_riem_ref'),
                ('learnable_w_euc','fixed_w_euc_exact'),('learnable_w_riem','swap_riemW_eucMetric'),
                ('learnable_w_euc','swap_eucW_riemMetric')):
        diff = boots[a]-boots[b]; diff = diff[np.isfinite(diff)]
        ds = [x-y for x,y in zip(seeds[a],seeds[b])]
        contrasts[a+'_minus_'+b] = {'delta':aps[a]-aps[b], 'ci95':np.quantile(diff,[.025,.975]).tolist(),
            'p_two_sided':min(1.,float(2*min((np.sum(diff<=0)+1)/(len(diff)+1),(np.sum(diff>=0)+1)/(len(diff)+1)))),
            'seed_deltas':ds,'positive_seeds':sum(x>0 for x in ds),'negative_seeds':sum(x<0 for x in ds)}
    return {'n':len(y),'groups':ng,'ap':aps,'seed_ap':seeds,'contrasts':contrasts}

def main():
    global CTX
    data = stage.mt4.load_tv_data_with_4tasks(ROOT)
    assert len(data['rows']) == 7112 and set(data['role']) <= {'T','V'}
    by_site = {}
    for name,held,site in SITES:
        tgt = np.flatnonzero((data['source']==held)&(data['role']=='V'))
        sub = data['site'][tgt]==site
        idx = tgt[sub]
        pred = {}
        for arm in ARMS:
            ps=[]
            for seed in SEEDS:
                p=prediction(seed,held,arm)
                assert np.array_equal(p['tgt_idx'],tgt)
                assert np.all(data['source'][p['val_idx']] != held) and np.all(data['role'][p['val_idx']] == 'V')
                ps.append(p['tgt_probs_cal'][sub])
            pred[arm]=np.stack(ps)
        by_site[name]={'y':data['y'][idx].astype(int),'groups':np.asarray([name+'::'+str(g) for g in data['groups'][idx]]),'pred':pred}
    names=('ptb_xl','chapman_ningbo','cpsc_public')
    pooled={'y':np.concatenate([by_site[n]['y'] for n in names]), 'groups':np.concatenate([by_site[n]['groups'] for n in names]),
            'pred':{a:np.concatenate([by_site[n]['pred'][a] for n in names],axis=1) for a in ARMS}}
    assert len(pooled['y'])==1556 and len(np.unique(pooled['groups']))==1484
    per={n:bootstrap(b['y'],b['groups'],b['pred']) for n,b in {**by_site,'pooled_3main':pooled}.items()}
    print('SINGLE_SUMMARY_COMPLETE', flush=True)
    CTX=H.setup(); hdata,_=CTX
    results=None
    with ProcessPoolExecutor(max_workers=12) as pool:
        results=list(pool.map(dual_job,[(s,h) for h in HELD for s in SEEDS]))
    rows=np.flatnonzero(hdata['role']=='V'); pos={int(r):i for i,r in enumerate(rows)}
    learned=np.full((6,len(rows),4),np.nan)
    for seed,held,tgt,p in results: learned[seed-101,[pos[int(r)] for r in tgt]]=p
    assert np.isfinite(learned).all()
    with np.load(OUT/'part1_dual_2x2_predictions.npz',allow_pickle=False) as z:
        assert np.array_equal(z['rows'],hdata['rows'][rows])
        fixed=z['riem_base_riem_local'].copy()
    mask=hdata['site'][rows]!='cpsc_supplemental'; ix=rows[mask]
    y=hdata['y4'][ix].astype(int)
    groups=np.char.add(np.char.add(hdata['source'][ix],'::'),hdata['groups'][ix])
    _,inv=np.unique(groups,return_inverse=True); ng=int(inv.max()+1)
    draws=np.random.default_rng(488001).multinomial(ng,np.full(ng,1/ng),size=10000).astype(np.int16)
    lp,fp=learned[:,mask],fixed[:,mask]
    labs=list(H.inputs.TASKS)
    vals={n:{'ensemble':[float(average_precision_score(y[:,j],v.mean(0)[:,j])) for j in range(4)],
             'seeds':[[float(average_precision_score(y[:,j],p[:,j])) for j in range(4)] for p in v]}
          for n,v in (('learned',lp),('fixed',fp))}
    boots={n:[H.evaluate.vectorized_ap_bootstrap(y[:,j],v.mean(0)[:,j],inv,draws) for j in range(4)]
           for n,v in (('learned',lp),('fixed',fp))}
    contrasts={}
    for j,name in ((0,'PVC'),(4,'macro_AP')):
        get=lambda v: float(np.mean(v)) if j==4 else v[j]
        getboot=lambda v: np.mean(v,axis=0) if j==4 else v[j]
        contrasts[name]=H.evaluate.contrast(get(vals['learned']['ensemble']),get(vals['fixed']['ensemble']),
            getboot(boots['learned']),getboot(boots['fixed']),[get(x) for x in vals['learned']['seeds']],
            [get(x) for x in vals['fixed']['seeds']],False)
    dual_ref={'tasks':labs,'arms':vals,'learned_minus_fixed':contrasts,
              'scope':'exploratory; non-target validation reuses existing checkpoint and calibration; not full-pipeline patient OOF'}
    report={'status':'computed_pending_independent_review','seeds':list(SEEDS),'bootstrap_patient_groups':10000,
        'part2_batch_size':256,'comparison_limitation':'Part 1 heads used batch size 64; training protocol differs.',
        'part1_single':json.loads((OUT/'part1_single_summary.json').read_text()),
        'part1_dual_2x2':json.loads((OUT/'part1_dual_2x2_summary.json').read_text()),
        'part2_single_pooled':per['pooled_3main'],'part2_dual_reference':dual_ref}
    (OUT/'summary_20261127_subband25_metric_w.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (OUT/'per_cohort_20261127_subband25_metric_w.json').write_text(json.dumps(per,indent=2,allow_nan=False)+'\n')
    lines=['# Batch J single model','', '| Cohort | Arm | AP |','|---|---|---:|']
    for cohort,v in per.items():
        for arm,ap in v['ap'].items(): lines.append(f'| {cohort} | {arm} | {ap:.8f} |')
    (OUT/'per_cohort_20261127_subband25_metric_w.md').write_text('\n'.join(lines)+'\n')
    (OUT/'tables_20261127_subband25_metric_w.md').write_text('\n'.join(lines)+'\n\nPart 2 batch size 256; Part 1 batch size 64.\n')
    smoke={'features':json.loads((OUT/'feature_smoke.json').read_text()),
           'part1_training':json.loads((OUT/'training_smoke.json').read_text()),
           'part2_equivalence':json.loads((OUT/'batch_equivalence_sorted_smoke.json').read_text()),
           'part2_training':json.loads((OUT/'part2_training_smoke_both_metrics.json').read_text())}
    (OUT/'smoke_receipt.json').write_text(json.dumps(smoke,indent=2,allow_nan=False)+'\n')
    # R1, R2, R3, R4, R5, R7 and R8 need concrete supporting files;
    # do not turn missing proof into a passing claim.
    spec={'results_dir':str(OUT),'unconfigured_checks':'R1,R2,R3,R4,R5,R7,R8 require actual supporting files'}
    (OUT/'verify_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    print('BATCH_J_SUMMARIZATION_COMPLETE; verifier spec partial',flush=True)

if __name__=='__main__': main()
