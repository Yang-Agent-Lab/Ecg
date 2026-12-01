#!/usr/bin/env python3
"""Batch C: development-only CUDA validation of existing stage-two path."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import sys, json, argparse, subprocess, itertools
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, f1_score, precision_recall_curve, recall_score

ROOT=Path('<SERVER_CODE_ROOT>')
SCRATCH=ROOT/'.scratch'
OUT=SCRATCH/'20261127-crossband-spd-and-geodesic-inflection-6seed'
for path in sorted(SCRATCH.glob('*')):
    if path.is_dir(): sys.path.append(str(path))
sys.path.extend([str(SCRATCH),str(ROOT/'releases/stable-geometry-continuation-20261106-r1')])
import mt4_stage2_riemann_concat_and_mlp_6seed_20261124 as stage

HELD=('PTB-XL','Chapman-Ningbo','CPSC')
SEEDS=tuple(range(101,107))
HIST=SCRATCH/'20261124-mt4-stage2-riemann-concat-and-mlp-6seed'/'bigru'
BASE={'mt4_s2_global_only':('mt4_s2_global_only',.7780),
      'mt4_s2_riem40_s20':('mt4_concat_riem40_s20',.8008),
      'mt4_s2_euc40_s20':('mt4_concat_euc40_s20',.7976)}

def hist_check(data):
    out={}
    cohorts=(('PTB-XL','ptb_xl'),('Chapman-Ningbo','chapman_ningbo'),('CPSC','cpsc_public'))
    for name,(old,expected) in BASE.items():
        yy=[]; pp=[]; groups=[]
        for held,site in cohorts:
            predictions=[]; indices=None
            for seed in SEEDS:
                with np.load(HIST/f'seed{seed}'/f'{held}__{old}.npz') as z:
                    idx=z['tgt_idx'].astype(int); p=z['tgt_probs_cal']
                if indices is not None: assert np.array_equal(idx,indices)
                indices=idx; predictions.append(p)
            assert np.all(data['source'][indices]==held) and np.all(data['role'][indices]=='V')
            sub=data['site'][indices]==site
            yy.append(data['y'][indices][sub]); pp.append(np.mean(predictions,axis=0)[sub])
            groups.extend((site+'::'+str(g)) for g in data['groups'][indices][sub])
        y=np.concatenate(yy); p=np.concatenate(pp)
        assert len(y)==1556 and len(set(groups))==1484
        ap=float(average_precision_score(y,p)); delta=abs(ap-expected)
        assert delta<1e-4,(name,ap,expected)
        out[name]={'ap':ap,'expected_rounded':expected,'absolute_difference':delta}
    return out

def smoke():
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.use_deterministic_algorithms(True)
    data=stage.mt4.load_tv_data_with_4tasks(ROOT)
    with np.load(OUT/'features_batch_c.npz') as f:
        assert np.array_equal(f['rows'],data['rows'])
        for held in HELD:
            assert f['crossband_spd_airm__'+held].shape==(7112,25)
        g=f['crossband_spd_airm__PTB-XL'].astype(np.float32)
    historical=hist_check(data)
    held='PTB-XL'; seed=101; device=torch.device('cuda:0')
    fit=np.flatnonzero((data['source']!=held)&(data['role']=='T'))
    val=np.flatnonzero((data['source']!=held)&(data['role']=='V'))
    tgt=np.flatnonzero((data['source']==held)&(data['role']=='V'))
    with np.load(SCRATCH/'20261124-multitask-confounder-highpass-stage1-6seed/frozen_bigru'/f'hp_aug_mt4_s1__seed{seed}__{held}.npz') as z:
        logits=z['z_all'][:,0].astype(np.float32); hidden=z['h_all'].astype(np.float32)
    mean=g[fit].mean(axis=0); std=np.maximum(g[fit].std(axis=0),1e-6)
    inputs=torch.as_tensor(np.concatenate([hidden,(g-mean)/std],axis=1),device=device)
    logit_t=torch.as_tensor(logits,device=device); y_t=torch.as_tensor(data['y'].astype(np.float32),device=device)
    yv=data['y'][val]; vs=data['source'][val]; vsrc=np.unique(vs)
    best=stage.macro_val_ap(yv,vs,vsrc,logits[val])
    args=(logit_t,inputs,y_t,fit,val,tgt,yv,vs,vsrc,best,seed,device)
    a=stage.fit_single_concat(*args,smoke=False)
    b=stage.fit_single_concat(*args,smoke=False)
    delta=max(float(np.max(np.abs(a[k]-b[k]))) for k in ('val_probs_cal','tgt_probs_cal'))
    assert delta==0.0 and a['best_ep']==b['best_ep']
    result={'status':'passed','historical':historical,'full_replay_seed':seed,'held':held,'arm':'crossband_spd_airm','max_abs_error':delta,'best_epoch':a['best_ep'],'physical_gpus':[0]}
    temp=OUT/'smoke_train.json.tmp'; temp.write_text(json.dumps(result,indent=2)+'\n'); os.replace(temp,OUT/'smoke_train.json')
    print(json.dumps(result),flush=True)

ARMS_A=('crossband_intra_only','crossband_euc_raw','crossband_euc_whitened','crossband_spd_le','crossband_spd_airm')
ARMS_B=('geodesic_inflection_shuffled','geodesic_inflection_euc_line','geodesic_inflection_airm')
COMBO='combo_riem40_crossband_inflection'
ARMS=tuple(BASE)+ARMS_A+ARMS_B+(COMBO,)
COHORTS=(('ptb_xl','PTB-XL','ptb_xl'),('chapman_ningbo','Chapman-Ningbo','chapman_ningbo'),('cpsc_public','CPSC','cpsc_public'),('cpsc_supplemental','CPSC','cpsc_supplemental'))
RUN=OUT/'training'

def prediction_path(seed,held,arm): return RUN/f'seed{seed}'/f'{held}__{arm}.npz'
def save_npz(path,**items):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp.npz'); np.savez_compressed(tmp,**items); os.replace(tmp,path)
def data_and_features():
    data=stage.mt4.load_tv_data_with_4tasks(ROOT)
    with np.load(OUT/'features_batch_c.npz') as z:
        assert np.array_equal(data['rows'],z['rows']) and np.array_equal(data['source'],z['source']) and np.array_equal(data['role'],z['role'])
        feat={k:z[k].astype(np.float32) for k in z.files if k.startswith(('crossband_','geodesic_'))}
    for v in feat.values(): assert v.shape==(7112,25) and np.isfinite(v).all()
    geo=stage.load_all_geo(ROOT,data['rows'])['riem40_s20']
    assert geo.shape==(7112,40) and np.isfinite(geo).all()
    return data,feat,geo
def worker(device_index,seeds):
    torch.use_deterministic_algorithms(True)
    device=torch.device('cuda:'+str(device_index)); torch.cuda.set_device(device)
    data,feat,geo=data_and_features()
    for seed in seeds:
        for held in HELD:
            fit=np.flatnonzero((data['source']!=held)&(data['role']=='T'))
            val=np.flatnonzero((data['source']!=held)&(data['role']=='V'))
            tgt=np.flatnonzero((data['source']==held)&(data['role']=='V'))
            with np.load(SCRATCH/'20261124-multitask-confounder-highpass-stage1-6seed/frozen_bigru'/f'hp_aug_mt4_s1__seed{seed}__{held}.npz') as z:
                logits=z['z_all'][:,0].astype(np.float32); hidden=z['h_all'].astype(np.float32)
            lt=torch.as_tensor(logits,device=device); yt=torch.as_tensor(data['y'].astype(np.float32),device=device)
            yv=data['y'][val]; vs=data['source'][val]; vsrc=np.unique(vs)
            best=stage.macro_val_ap(yv,vs,vsrc,logits[val])
            for arm in ARMS_A+ARMS_B+(COMBO,):
                dest=prediction_path(seed,held,arm)
                if dest.exists():
                    with np.load(dest) as z:
                        assert np.array_equal(z['val_idx'],val) and np.array_equal(z['tgt_idx'],tgt)
                        assert np.isfinite(z['val_probs_cal']).all() and np.isfinite(z['tgt_probs_cal']).all()
                    continue
                if arm in ARMS_A: g=feat[arm+'__'+held]
                elif arm in ARMS_B: g=feat[arm]
                else: g=np.concatenate((geo,feat['crossband_spd_airm__'+held],feat['geodesic_inflection_airm']),axis=1)
                mean=g[fit].mean(axis=0); std=np.maximum(g[fit].std(axis=0),1e-6)
                x=torch.as_tensor(np.concatenate((hidden,(g-mean)/std),axis=1).astype(np.float32),device=device)
                r=stage.fit_single_concat(lt,x,yt,fit,val,tgt,yv,vs,vsrc,best,seed,device,smoke=False)
                save_npz(dest,val_idx=val,tgt_idx=tgt,**r)
                print(f'TRAIN_DONE gpu={device_index} seed={seed} held={held} arm={arm} best_ep={r["best_ep"]}',flush=True)
def read_prediction(seed,held,arm):
    path=HIST/f'seed{seed}'/f'{held}__{BASE[arm][0]}.npz' if arm in BASE else prediction_path(seed,held,arm)
    with np.load(path) as z: return {k:z[k] for k in ('val_idx','tgt_idx','val_probs_cal','tgt_probs_cal')}
def f1_threshold(y,p):
    pr,rec,t=precision_recall_curve(y,p)
    score=2*pr[:-1]*rec[:-1]/np.maximum(pr[:-1]+rec[:-1],1e-15)
    if not len(t): raise ValueError('validation threshold unavailable')
    return float(t[np.argmax(score)])
def metrics(y,p,decision,alarm):
    if len(np.unique(y))<2: return {'n':int(len(y)),'positive':int(sum(y)),'reason':'single class; metrics not estimable'}
    order=np.argsort(-p,kind='stable')
    return {'n':int(len(y)),'positive':int(sum(y)),'ap':float(average_precision_score(y,p)),
            'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),
            'f1_at_validation_threshold':float(f1_score(y,decision,zero_division=0)),
            'eqtp':int(y[order[:alarm]].sum())}
def summarize():
    data=stage.mt4.load_tv_data_with_4tasks(ROOT); pred={}
    for held in HELD:
        for arm in ARMS:
            pred[held,arm]=[read_prediction(s,held,arm) for s in SEEDS]
            first=pred[held,arm][0]
            vi=first['val_idx']; ti=first['tgt_idx']
            assert np.all(data['source'][vi]!=held) and np.all(data['role'][vi]=='V')
            assert np.all(data['source'][ti]==held) and np.all(data['role'][ti]=='V')
            for d in pred[held,arm]:
                assert np.array_equal(d['val_idx'],vi) and np.array_equal(d['tgt_idx'],ti)
                assert np.isfinite(d['val_probs_cal']).all() and np.isfinite(d['tgt_probs_cal']).all()
    pieces={}
    for name,held,site in COHORTS:
        ref=pred[held,ARMS[0]][0]; vi=ref['val_idx']; ti=ref['tgt_idx']; sub=data['site'][ti]==site; indices=ti[sub]
        y=data['y'][indices].astype(int); group=np.array([name+'::'+str(g) for g in data['groups'][indices]])
        block={'y':y,'groups':group,'arms':{},'labels':data['y4'][indices],'masks':data['m4'][indices]}
        base=pred[held,'mt4_s2_global_only']; basev=np.mean([v['val_probs_cal'] for v in base],axis=0)
        baset=np.mean([v['tgt_probs_cal'][sub] for v in base],axis=0)
        basesp=stage.threshold_at_sp95(data['y'][vi],basev); block['alarm']=int(np.sum(baset>=basesp))
        for arm in ARMS:
            vals=pred[held,arm]; vp=np.mean([v['val_probs_cal'] for v in vals],axis=0)
            tp=np.stack([v['tgt_probs_cal'][sub] for v in vals]); ep=tp.mean(axis=0)
            fth=f1_threshold(data['y'][vi],vp); sth=stage.threshold_at_sp95(data['y'][vi],vp)
            block['arms'][arm]={'per_seed':tp,'ensemble':ep,'decision':(ep>=fth).astype(int),'sp95_decision':(ep>=sth).astype(int),'f1_threshold':fth,'sp95_threshold':float(sth)}
        pieces[name]=block
    def combine(names):
        blocks=[pieces[n] for n in names]
        return {'y':np.concatenate([b['y'] for b in blocks]),'groups':np.concatenate([b['groups'] for b in blocks]),'labels':np.concatenate([b['labels'] for b in blocks]),'masks':np.concatenate([b['masks'] for b in blocks]),'alarm':sum(b['alarm'] for b in blocks),'arms':{a:{k:np.concatenate([b['arms'][a][k] for b in blocks],axis=1 if k=='per_seed' else 0) for k in ('per_seed','ensemble','decision','sp95_decision')} for a in ARMS}}
    pooled=combine(('ptb_xl','chapman_ningbo','cpsc_public'))
    assert len(pooled['y'])==1556 and len(np.unique(pooled['groups']))==1484
    blocks={k:combine((k,)) for k,_,_ in COHORTS}; blocks['pooled_3main']=pooled
    contrasts=[('crossband_spd_airm',x) for x in ('crossband_intra_only','crossband_euc_raw','crossband_euc_whitened','crossband_spd_le','mt4_s2_riem40_s20')]+[('geodesic_inflection_airm',x) for x in ('geodesic_inflection_shuffled','geodesic_inflection_euc_line','mt4_s2_global_only')]+[(COMBO,x) for x in ('mt4_s2_riem40_s20','crossband_spd_airm','geodesic_inflection_airm')]+[('mt4_s2_riem40_s20','mt4_s2_euc40_s20')]
    output={'seeds':list(SEEDS),'bootstrap':{'unit':'patient group','n_draws':10000,'seed':20261127},'thresholds':'F1 maximized on non-target V; Sp95 calibrated on non-target V','cohorts':{},'isolated_pvc':{'status':'unknown','reason':'no verified beat-level PVC annotations in frozen record labels'}}
    for name,b in blocks.items():
        y=b['y']; _,gi=np.unique(b['groups'],return_inverse=True); ng=int(gi.max()+1)
        rng=np.random.default_rng(20261127); mult=rng.multinomial(ng,np.full(ng,1/ng),size=10000)
        draws={}; ar={}
        for arm in ARMS:
            a=b['arms'][arm]; row=metrics(y,a['ensemble'],a['decision'],b['alarm'])
            row['seed_ap']=[float(average_precision_score(y,x)) for x in a['per_seed']]
            row['mean_seed_ap']=float(np.mean(row['seed_ap']))
            row['rec_at_sp95']=float(recall_score(y,a['sp95_decision'],zero_division=0))
            draws[arm]=stage.vectorized_ap_bootstrap(y,a['ensemble'],gi,mult)
            ar[arm]=row
        cp={}
        for a,c in contrasts:
            diff=draws[a]-draws[c]; diff=diff[np.isfinite(diff)]
            ds=[float(average_precision_score(y,x)-average_precision_score(y,z)) for x,z in zip(b['arms'][a]['per_seed'],b['arms'][c]['per_seed'])]
            cp[a+' minus '+c]={'delta_ap':ar[a]['ap']-ar[c]['ap'],'ci95':np.quantile(diff,[.025,.975]).tolist(),'p_two_sided':min(1.,float(2*min((np.sum(diff<=0)+1)/(len(diff)+1),(np.sum(diff>=0)+1)/(len(diff)+1)))),'seed_deltas':ds,'positive_seeds':int(sum(x>0 for x in ds))}
        subgroup={}
        for lab,col in [('RBBB_negative',3),('PAC_negative',1)]:
            mask=(y==0)&(b['masks'][:,col]>0)&(b['labels'][:,col]>0)
            subgroup[lab]={'n':int(mask.sum()),'false_positive_rate_at_validation_f1_threshold':{a:(float(b['arms'][a]['decision'][mask].mean()) if mask.any() else None) for a in ARMS}}
        output['cohorts'][name]={'n':len(y),'groups':ng,'alarm_budget':b['alarm'],'arms':ar,'contrasts':cp,'subgroups':subgroup}
        print('SUMMARY_DONE '+name,flush=True)
    path=OUT/'summary_20261127_crossband_inflection_6seed.json'; tmp=path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n'); os.replace(tmp,path)
    lines=['# Batch C results','', '| Cohort | Arm | Ensemble AP | Mean seed AP | AUROC | Brier | F1 at validation threshold | Recall at validation Sp95 | EqTP |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,b in output['cohorts'].items():
        for a,r in b['arms'].items(): lines.append(f'| {name} | {a} | {r["ap"]:.6f} | {r["mean_seed_ap"]:.6f} | {r["auroc"]:.6f} | {r["brier"]:.6f} | {r["f1_at_validation_threshold"]:.6f} | {r["rec_at_sp95"]:.6f} | {r["eqtp"]} |')
    lines+=['','Bootstrap contrasts and subgroup results: see accompanying JSON.','Isolated PVC: unknown; verified beat-level annotations unavailable.']
    path=OUT/'tables_20261127_crossband_inflection_6seed.md'; tmp=path.with_suffix('.md.tmp'); tmp.write_text('\n'.join(lines)+'\n'); os.replace(tmp,path)
def full():
    smoke_path=OUT/'smoke_train.json'
    if not smoke_path.exists(): raise RuntimeError('CUDA smoke receipt missing')
    receipt=json.loads(smoke_path.read_text())
    assert receipt['status']=='passed' and receipt['max_abs_error']==0.0
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    data=stage.mt4.load_tv_data_with_4tasks(ROOT); hist_check(data)
    children=[]
    for gpu,seeds in ((0,'101,102,103,104,105,106'),):
        children.append(subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(gpu),'--seeds',seeds]))
    codes=[p.wait() for p in children]
    if any(codes): raise RuntimeError('GPU worker failed: '+str(codes))
    summarize()

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--full',action='store_true'); parser.add_argument('--worker',type=int,choices=[0,1]); parser.add_argument('--seeds',default=''); args=parser.parse_args()
    if args.smoke: smoke()
    elif args.full: full()
    elif args.worker is not None: worker(args.worker,[int(x) for x in args.seeds.split(',')])
    else: parser.error('use --smoke or --full')
