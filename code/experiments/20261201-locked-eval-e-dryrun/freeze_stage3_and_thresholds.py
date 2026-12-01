#!/usr/bin/env python3
"""Freeze historical stage-three fits; development T/V only, CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[k] = '1'
import sys, json, hashlib, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, precision_recall_curve

BASE = Path('<SERVER_DATA_ROOT>')
SCRATCH = BASE/'03_core_batches_scratch'
CODE = BASE/'04_code_results_logs'
OUT = BASE/'06_locked_eval_e/prep/stage3_freeze'
H = SCRATCH/'20261127-dual-engine-unified-081-074-6seed'
J = SCRATCH/'20261127-subband25-pure-metric-and-learnable-w-6seed'
SHEET = BASE/'06_locked_eval_e/prep/20261201-locked-eval-e-sealed-prediction-sheet.md'
EXPECTED = '6a9105943f6937fa7507f6928f869e8107ac4f249c940b9b85b8513313b4224e'
HA = ('dual_no_riem_sham','unified_strong_base_disagree_arb','unified_euc_matched','unified_riem_shuffled')
JA = ('riem_base_riem_local','euc_base_riem_local','euc_base_euc_local','riem_base_euc_local')
for p in sorted(SCRATCH.iterdir()):
    if p.is_dir(): sys.path.append(str(p))
sys.path[:0] = [str(SCRATCH), str(CODE/'releases/stable-geometry-continuation-20261106-r1'), str(SCRATCH/'20261126-dual-engine-4disease-fusion-6seed-v2')]
spec = importlib.util.spec_from_loader('batch_h_freeze', loader=None)
h = importlib.util.module_from_spec(spec); sys.modules[spec.name] = h
source = (H/'run_batch_h.py').read_text()
source = source.replace("ROOT=Path('<SERVER_CODE_ROOT>')", f"ROOT=Path({str(BASE)!r})")
source = source.replace("ROOT/'.scratch", "ROOT/'03_core_batches_scratch")
source = source.replace("ROOT/'src'", f"Path({str(CODE/'src')!r})")
source = source.replace("ROOT/'releases/", "ROOT/'04_code_results_logs/releases/")
exec(compile(source, str(H/'run_batch_h.py'), 'exec'), h.__dict__)
h.B = SCRATCH/'20261127-dual-engine-local-geo-arbitration-6seed'
h.C = SCRATCH/'20261127-crossband-spd-and-geodesic-inflection-6seed'
h.OLD = SCRATCH/'20261126-dual-engine-4disease-fusion-6seed-v2'
h.inputs.FM = SCRATCH/'20261125-fm-riem-cal-6seed'
h.inputs.GRU = SCRATCH/'20261124-multitask-confounder-highpass-stage1-6seed/frozen_bigru'
h.inputs.S2 = SCRATCH/'20261124-mt4-stage2-riemann-concat-and-mlp-6seed'
h.inputs.AXIS = SCRATCH/'20261125-riem-tta-3axis-4disease-6seed'
mt = h.inputs.mt4
mt.frozen.DATA_ROOT_REL = Path('01_core_datasets/data-science-three-source-20261106-v1')
mt.frozen.SPLIT_ROOT_REL = Path('<SERVER_CODE_ROOT>/execution/pvc-sourcewise-development-20261116-v1/splits')
def load_data():
    data = mt.load_tv_data_with_4tasks(BASE)
    assert len(data['rows']) == 7112 and set(data['role']) <= {'T','V'}
    data.pop('wave',None); data.pop('valid_mask',None)
    return data
h.inputs.load_data = load_data
CTX = None

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def cut_f1(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    scores=2*precision*recall/np.maximum(precision+recall,1e-15)
    return float(thresholds[np.flatnonzero(scores[:-1]==scores[:-1].max())[-1]])

def cut_sp(y,p,rate):
    negative=np.sort(p[y==0]); ix=len(negative)-int(rate*len(negative))-1
    return float(np.nextafter(negative[ix],np.inf))

def cut_pac(y,p,sources):
    candidates=np.unique(p); scores=[]
    for t in candidates:
        vals=[]
        for source in np.unique(sources):
            mask=sources==source; yy=y[mask]; pred=p[mask]>=t
            vals.append(2*int((yy*pred).sum())/max(1,int(yy.sum()+pred.sum())))
        scores.append(np.mean(vals))
    return float(candidates[np.argmax(scores)])

def frozen_forward(param,x,features):
    """Pure inference: no fitted estimator and no fitting operations."""
    z=x@param['base_coef']+param['base_intercept']
    gate_x=np.column_stack((np.ones(len(x)),np.abs(expit(x[:,0])-expit(x[:,1])),4*expit(z)*(1-expit(z))))
    scaled=(features-param['scaler_mean'])/param['scaler_scale']
    return expit((z+expit(gate_x@param['gamma'])*param['bound']*np.tanh((scaled@param['beta'])/param['bound']))/param['temperature'])

def sham_forward(param,fm,gru):
    w=param['weight_bigru']; t=param['temperature']
    lg=lambda p:logit(np.clip(p,1e-12,1-1e-12))
    return expit(((1-w)*lg(fm)+w*lg(gru))/t)

def unpack(model,temp):
    base,scaler,beta,gamma,bound,ok=model
    assert ok
    return {'base_coef':base.coef_[0].copy(),'base_intercept':float(base.intercept_[0]),
            'scaler_mean':scaler.mean_.copy(),'scaler_scale':scaler.scale_.copy(),
            'beta':beta.copy(),'gamma':gamma.copy(),'bound':float(bound),'temperature':float(temp)}

def get_inputs(seed,held,data):
    _,val,tgt=h.inputs.fold(data,held)
    with np.load(h.OLD/f'formal_{seed}_{held}.npz',allow_pickle=False) as z:
        h.inputs.identity(z['val_rows'],data['rows'][val],'val rows')
        h.inputs.identity(z['target_rows'],data['rows'][tgt],'target rows')
        pair=lambda name:[z[f'{name}__{i}'].copy() for i in (0,1)]
        fm=pair('fm_ft_mt4_only'); gru=pair('bigru_mt4_base')
        riem=pair('bigru_mt4_3axis_riem_raw'); euc=pair('bigru_mt4_3axis_euc_raw'); sham=pair('dual_no_riem_sham')
    for name,arr in (('crossband_intra_only',riem),('crossband_euc_whitened',euc)):
        with np.load(h.C/'training'/f'seed{seed}'/f'{held}__{name}.npz',allow_pickle=False) as z:
            h.inputs.identity(z['val_idx'],val,'C val'); h.inputs.identity(z['tgt_idx'],tgt,'C target')
            arr[0][:,0]=z['val_probs_cal']; arr[1][:,0]=z['tgt_probs_cal']
    bases={'h_riem':riem,'h_euc':euc}
    for name in ('fixed_w_riem_ref','fixed_w_euc_exact'):
        with np.load(h.OLD/f'formal_{seed}_{held}.npz',allow_pickle=False) as z:
            arr=[z[f'bigru_mt4_3axis_riem_raw__{i}'].copy() for i in (0,1)]
        with np.load(J/'training'/f'seed{seed}'/f'{held}__{name}.npz',allow_pickle=False) as z:
            h.inputs.identity(z['val_idx'],val,'J val'); h.inputs.identity(z['tgt_idx'],tgt,'J target')
            arr[0][:,0]=z['val_probs_cal']; arr[1][:,0]=z['tgt_probs_cal']
        bases[name]=arr
    lg=lambda p:logit(np.clip(p,1e-12,1-1e-12))
    xs={name:[np.stack((lg(fm[k]),lg(arr[k])),axis=-1) for k in (0,1)] for name,arr in bases.items()}
    return val,tgt,fm,gru,sham,xs

CONFIG={HA[1]:('h_riem','e_riem'),HA[2]:('h_euc','e_euc'),HA[3]:('h_riem','e_shuf'),
        JA[0]:('fixed_w_riem_ref','e_riem'),JA[1]:('fixed_w_euc_exact','e_riem'),
        JA[2]:('fixed_w_euc_exact','e_euc'),JA[3]:('fixed_w_riem_ref','e_euc')}

def worker(task):
    seed,held=task; data,features=CTX
    val,tgt,fm,gru,sham,xs=get_inputs(seed,held,data)
    meta=json.loads((h.OLD/f'formal_{seed}_{held}.json').read_text())[HA[0]]
    params={HA[0]:{'weight_bigru':np.array(meta['weight_bigru']), 'temperature':np.array(meta['temperature'])}}
    oof={a:np.empty((len(val),4)) for a in (*HA,*JA)}
    oof[HA[0]]=sham[0]
    group=np.char.add(np.char.add(data['source'][val],'::'),data['groups'][val]); y=data['y4'][val].astype(int)
    original=h.b.fit_component; captured=[]
    def capture(*args,**kwargs):
        model=original(*args,**kwargs); captured.append(model); return model
    h.b.fit_component=capture
    try:
        for arm,(base,local) in CONFIG.items():
            params[arm]=[]
            for j in range(4):
                captured.clear()
                ov,p,info=h.b.nested_predict(xs[base][0][:,j],features[local][val],y[:,j],group,
                                               xs[base][1][:,j],features[local][tgt],seed*100+j*10)
                assert info['optimizer_nonconvergence']==0 and info['zero_beta_max_error']==0
                param=unpack(captured[-1],info['temperature'])
                assert np.max(np.abs(frozen_forward(param,xs[base][1][:,j],features[local][tgt])-p))<1e-12
                params[arm].append(param); oof[arm][:,j]=ov
    finally: h.b.fit_component=original
    print('FIT',seed,held,flush=True)
    return seed,held,params,oof

def main():
    global CTX
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ('frozen_stage3_params.pt','stage3_freeze_receipt.json'):
        if (OUT/name).exists(): raise FileExistsError(OUT/name)
    assert sha(SHEET)==EXPECTED
    CTX=h.setup(); data,feat=CTX
    tasks=[(s,held) for held in h.inputs.HELD for s in h.inputs.SEEDS]
    with ProcessPoolExecutor(max_workers=min(len(tasks),os.cpu_count() or 1,8)) as pool:
        results=list(pool.map(worker,tasks,chunksize=1))
    by={(held,seed):(param,oof) for seed,held,param,oof in results}
    thresholds={}; params={}
    for held in h.inputs.HELD:
        _,val,_=h.inputs.fold(data,held); thresholds[held]={}; params[held]={}
        for seed in h.inputs.SEEDS: params[held][str(seed)]=by[held,seed][0]
        for arm in (*HA,*JA):
            p=np.stack([by[held,s][1][arm] for s in h.inputs.SEEDS])
            thresholds[held][arm]={}
            for label,pp in [(str(s),p[i]) for i,s in enumerate(h.inputs.SEEDS)]+[('mean',p.mean(axis=0))]:
                yy=data['y4'][val]; rows={}
                for j,task in enumerate(h.inputs.TASKS):
                    row={'tau_sp95_v':cut_sp(yy[:,j],pp[:,j],.05),'tau_sp98_v':cut_sp(yy[:,j],pp[:,j],.02),'tau_f1_v':cut_f1(yy[:,j],pp[:,j])}
                    if task=='PAC': row['tau_f1_source_equal_v']=cut_pac(yy[:,j],pp[:,j],data['source'][val])
                    rows[task]=row
                thresholds[held][arm][label]=rows
    with np.load(h.C/'features_batch_c.npz',allow_pickle=False) as c, np.load(J/'features_part1.npz',allow_pickle=False) as j:
        w=c['projection_W'].copy(); names=c['fold_names'].tolist()
        assert np.array_equal(w,j['projection_W']) and names==j['fold_names'].tolist()
    with np.load(BASE/'05_wuke_step1_cpu_check/dev7112_commutator_cache.npz',allow_pickle=False) as z, np.load(BASE/'07_paper_supplements_dev/part_b_af_pac_radius_cases/radius_dev7112.npz',allow_pickle=False) as radius:
        assert np.array_equal(z['rows'],data['rows']) and np.array_equal(radius['rows'],data['rows'])
        valid=z['valid_comm'].astype(bool); both=valid & np.isfinite(radius['radius_p50']) & np.isfinite(radius['radius_p90'])
        cuts={}
        for held in h.inputs.HELD:
            cuts[held]={}
            for metric,arr,good in (('comm_p90',z['comm_p90'],valid),('comm_norm_p90',z['comm_norm_p90'],valid),('radius_p90',radius['radius_p90'],both)):
                sel=(data['source']!=held)&(data['role']=='T')&good
                cuts[held][metric]={'cutpoints':np.quantile(arr[sel],[1/3,2/3]).tolist(),'n_training_records':int(sel.sum())}
    bundle={'format_version':1,'parameters':params,'thresholds':thresholds,'tertiles':cuts,'projection_W':w,'projection_fold_names':names,
            'scope':'development non-target T/V only; stage-2 checkpoints and calibration reused','locked_e_accessed':False,'georgia_accessed':False}
    torch.save(bundle,OUT/'frozen_stage3_params.pt')
    # Reload frozen artifact before standalone, fit-free validation.
    bundle=torch.load(OUT/'frozen_stage3_params.pt',map_location='cpu',weights_only=False)
    rows=np.flatnonzero(data['role']=='V'); assert len(rows)==1764
    positions={int(r):i for i,r in enumerate(rows)}
    scores={arm:np.full((6,len(rows),4),np.nan) for arm in (*HA,*JA)}
    flags={arm:{key:np.zeros((len(rows),4),bool) for key in ('f1','sp95')} for arm in HA}
    for held in h.inputs.HELD:
        for si,seed in enumerate(h.inputs.SEEDS):
            val,tgt,fm,gru,sham,xs=get_inputs(seed,held,data); ix=[positions[int(r)] for r in tgt]
            pp=bundle['parameters'][held][str(seed)]
            scores[HA[0]][si,ix,:]=sham_forward(pp[HA[0]],fm[1],gru[1])
            for arm,(base,local) in CONFIG.items():
                for k in range(4): scores[arm][si,ix,k]=frozen_forward(pp[arm][k],xs[base][1][:,k],feat[local][tgt])
        for arm in HA:
            for j,task in enumerate(h.inputs.TASKS):
                p=scores[arm][:,ix,j].mean(axis=0); t=bundle['thresholds'][held][arm]['mean'][task]
                flags[arm]['f1'][ix,j]=p>=t['tau_f1_v']; flags[arm]['sp95'][ix,j]=p>=t['tau_sp95_v']
    mask=data['site'][rows]!='cpsc_supplemental'; yy=data['y4'][rows[mask]]
    href=json.loads((H/'summary_20261127_dual_engine_unified.json').read_text())['arms']
    jref=json.loads((J/'part1_dual_2x2_summary.json').read_text())['arms']
    errors={}; replay={}
    with np.load(H/'target_predictions.npz',allow_pickle=False) as hr, np.load(J/'part1_dual_2x2_predictions.npz',allow_pickle=False) as jr:
        assert np.array_equal(hr['rows'],data['rows'][rows]) and np.array_equal(jr['rows'],data['rows'][rows])
        for arm in (*HA,*JA):
            pred=scores[arm]; ref=(hr if arm in HA else jr)[arm]
            assert np.isfinite(pred).all()
            pe=float(np.max(np.abs(pred-ref))); me=float(np.max(np.abs(pred.mean(0)-ref.mean(0))))
            ap=[float(average_precision_score(yy[:,j],pred[:,mask,j].mean(0))) for j in range(4)]
            refap=[href[arm]['metrics'][t]['AP'] for t in h.inputs.TASKS] if arm in HA else jref[arm]['ensemble']
            ae=float(np.max(np.abs(np.array(ap)-refap)))
            errors[arm]={'max_abs_err':pe,'mean_max_abs_err':me,'ap_max_abs_err':ae,'ap':ap,'ap_reference':refap}
            assert max(pe,me,ae)<1e-6,(arm,errors[arm])
        for arm in HA:
            replay[arm]={}
            for j,task in enumerate(h.inputs.TASKS):
                y=yy[:,j]; ff=flags[arm]['f1'][mask,j]; sf=flags[arm]['sp95'][mask,j]
                f1=float(2*(y*ff).sum()/max(1,y.sum()+ff.sum())); rec=float((y*sf).sum()/max(1,y.sum()))
                reference=href[arm]['metrics'][task]
                replay[arm][task]={'f1_actual':f1,'f1_reference':reference['F1_at_tau_V'],'rec_sp95_actual':rec,'rec_sp95_reference':reference['Rec_at_Sp95']}
                assert abs(f1-reference['F1_at_tau_V'])<1e-6 and abs(rec-reference['Rec_at_Sp95'])<1e-6,(arm,task,replay[arm][task])
    assert sha(SHEET)==EXPECTED
    package=OUT/'frozen_stage3_params.pt'
    receipt={'status':'passed','locked_e_accessed':False,'georgia_accessed':False,
             'dual_no_riem_sham_val_pred_type':'in_sample_nontarget_v_historical_exact',
             'other_val_pred_type':'stage3_patient_group_oof_reusing_stage2_checkpoints',
             'threshold_rules':{'f1':'precision_recall_curve; highest threshold on tie','pac_source_equal':'sorted unique probabilities; np.argmax selects lowest threshold on tie; exploratory_addendum','specificity':'sorted negative scores, floor allowed false positives, nextafter toward positive infinity'},
             'parameter_entries':{'fold_seed_disease_gate':3*6*4*7,'fold_seed_sham':3*6,'arms':8},
             'thresholds':thresholds,'tertiles':cuts,'projection_shape':list(w.shape),'projection_fold_names':names,
             'validation':errors,'working_point_replay':replay,'sealed_sheet_sha256':EXPECTED,
             'package_sha256':sha(package),'package_bytes':package.stat().st_size,'script_sha256':sha(Path(__file__))}
    (OUT/'stage3_freeze_receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'passed','validation':errors,'package_bytes':package.stat().st_size,'package_sha256':sha(package)}),flush=True)

if __name__=='__main__': main()
