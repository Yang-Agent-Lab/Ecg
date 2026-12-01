import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import sys, json, math, importlib.util
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from scipy.stats import skew
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

base = Path('<SERVER_DATA_ROOT>')
out = base/'07_paper_supplements_dev/part_a_perturbation_speed'
scratch = base/'03_core_batches_scratch'
root = Path('<SERVER_CODE_ROOT>')
sys.path[:0] = [str(out), str(base/'04_code_results_logs/releases/exploration-20261104-batch-v1'), str(base/'04_code_results_logs/src'), str(base/'02_pretrained_weights/ecgfounder'), str(scratch)] + [str(p) for p in scratch.iterdir() if p.is_dir()]
import perturbation_dev as pert
import multitask_confounder_highpass_stage1_6seed_20261124 as mt
import riem_morph_rhythm_coupled_6seed_20261123 as rhythm
from features import detect_r
spec = importlib.util.spec_from_file_location('fm', scratch/'20261125-fm-riem-cal-6seed/fm_riem_cal_6seed_20261125.py')
fm = importlib.util.module_from_spec(spec); spec.loader.exec_module(fm)
fm.CHECKPOINT = base/'02_pretrained_weights/ecgfounder/12_lead_ECGFounder.pth'
mt.frozen.DATA_ROOT_REL = base/'01_core_datasets/data-science-three-source-20261106-v1'
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '1' and torch.cuda.device_count() == 1
torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
data = mt.load_tv_data_with_4tasks(root)
assert len(data['rows']) == 7112 and set(data['role']) <= {'T','V'}
assert not any('georgia' in s.lower() for s in data['source'])
v = np.flatnonzero(data['role'] == 'V'); assert len(v) == 1764
lengths = data['valid_mask'].astype(bool).sum(axis=1)
assert np.array_equal(data['valid_mask'].astype(bool), np.arange(1000)[None,:] < lengths[:,None])
perm = json.loads((scratch/'20261125-fm-riem-cal-6seed/lead_audit.json').read_text())['fm_channel_indices']
select = np.array([0,1,6,7,8,9,10,11]); assert np.array_equal(np.asarray(rhythm.SELECT), select)
receipt = json.loads((base/'06_locked_eval_e/prep/weight_export_receipt.json').read_text()); assert len(receipt['folds']) == 18
folds = {(x['seed'], x['held']):x for x in receipt['folds']}
helds = tuple(mt.HELD_SOURCES); seeds = list(range(101,107))
destinations = [out/'wave_classic_perturb_preds.npz', out/'summary_perturbation_wave_classic.json', out/'tables_perturbation_wave_classic.md']
assert not any(p.exists() for p in destinations), 'Refusing to overwrite previous outputs'
big = np.full((5,6,len(v),4), np.nan, np.float32); founder = big.copy()
lrp = np.full((5,len(v)), np.nan); hgbp = lrp.copy()
positions = {h:np.flatnonzero(data['source'][v] == h) for h in helds}
assert sum(map(len,positions.values())) == len(v)
cal_errors = []

def hp(waves, lens):
    return np.stack([mt.highpass(w, max(min(int(n),1000),30)) for w,n in zip(waves,lens)]).astype(np.float32)

def features(waves, lens):
    result = []
    for w,n in zip(waves,lens):
        x = w[:,:int(n)].astype(np.float64)
        stats = np.stack([x.std(axis=1), np.ptp(x,axis=1), np.sqrt(np.mean(x*x,axis=1)), np.percentile(x,95,axis=1), np.nan_to_num(skew(x,axis=1))],axis=1).reshape(-1)
        xf = mt.highpass(w, max(min(int(n),1000),30))[select]
        peaks = detect_r(xf, int(n)); valid = peaks[(peaks >= 10) & (peaks <= int(n)-15)]
        if len(valid) >= 3:
            a,b,median = rhythm.compute_beat_rr_intervals(peaks, valid)
            rr = rhythm.rr_rhythm_12d(peaks,a,b,median)[0][:6]
        else: rr = np.zeros(6)
        result.append(np.r_[stats,rr])
    z = np.asarray(result); assert np.isfinite(z).all() and z.shape[1] == 66
    return z

print('extract clean training features', flush=True)
t = np.flatnonzero(data['role'] == 'T')
trainx = features(data['wave'][t], lengths[t]); models = {}
for held in helds:
    fit = data['source'][t] != held
    models[held] = [make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=20261124)), HistGradientBoostingClassifier(random_state=20261124)]
    for model in models[held]: model.fit(trainx[fit],data['y'][t][fit])
del trainx

for level in range(5):
    print('level', level, flush=True)
    wave = data['wave'][v].copy()
    if level:
        W = pert.matrices(len(v),level,seed=20261124)
        wave = pert.reconstruct(np.einsum('nij,njt->nit',W,wave[:,select,:],optimize=True)).astype(np.float32)
        wave *= data['valid_mask'][v,None,:]
    filtered = hp(wave, lengths[v]); xclassic = features(wave,lengths[v])
    for held,pos in positions.items():
        for j,pred in enumerate((lrp,hgbp)): pred[level,pos] = models[held][j].predict_proba(xclassic[pos])[:,1]
    # Do not change TF32 settings for the BiGRU frozen reference.
    for si,seed in enumerate(seeds):
        for held,pos in positions.items():
            idx = v[pos]; st = torch.load(folds[(seed,held)]['weight_path'],map_location='cpu',weights_only=True)
            model = mt.build_mt_model('bigru',4).to('cuda'); model.load_state_dict(st['state_dict']); model.eval()
            mean = st['w_mean'].numpy(); std = st['w_std'].numpy()
            x = ((filtered[pos] - mean[None,:,None]) / std[None,:,None]).astype(np.float32) * data['valid_mask'][idx,None,:]
            zz=[]
            with torch.inference_mode():
                for chunk in np.array_split(np.arange(len(pos)), max(1,math.ceil(len(pos)/128))): zz.append(model(torch.as_tensor(x[chunk],device='cuda')).cpu().numpy())
            z=np.concatenate(zz)
            if level == 0:
                ref = scratch/f'20261124-multitask-confounder-highpass-stage1-6seed/frozen_bigru/hp_aug_mt4_s1__seed{seed}__{held}.npz'
                with np.load(ref) as a: err = float(np.max(np.abs(z-a['z_all'][idx])))
                cal_errors.append({'model':'bigru','seed':seed,'held':held,'max_abs_logit_error':err}); assert err < 1e-4, (seed,held,err)
            big[level,si,pos] = expit(z / np.asarray(st['temperatures'])[None,:])
            del model,st,x
    # Founder uses its original deterministic configuration; restore backend flags after every model.
    for si,seed in enumerate(seeds):
        for held,pos in positions.items():
            old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
            fm.configure(seed)
            model=fm.make_backbone('cuda'); head=fm.make_head('cuda')
            prefix=scratch/f'20261125-fm-riem-cal-6seed/stage1/seed{seed}/{held}__fm_ft_mt4'
            st=torch.load(str(prefix)+'.pt',map_location='cpu',weights_only=True)
            model.stage_list[-1].load_state_dict(st['top']); head.load_state_dict(st['head']); model.eval(); head.eval()
            zz=[]
            with torch.inference_mode():
                for p in fm.chunked(pos):
                    x=np.stack([fm.fm_wave(wave[i], lengths[v[i]], perm) for i in p])
                    zz.append(head(model(torch.as_tensor(x,device='cuda'))).cpu().numpy())
            z=np.concatenate(zz)
            with np.load(str(prefix)+'.npz') as ref:
                assert np.array_equal(ref['rows'],data['rows'])
                if level == 0:
                    err=float(np.max(np.abs(z-ref['z_all'][v[pos]])))
                    cal_errors.append({'model':'founder','seed':seed,'held':held,'max_abs_logit_error':err}); assert err < 1e-4, (seed,held,err)
                val=np.flatnonzero((data['source']!=held)&(data['role']=='V'))
                _,temps=fm.calibrated(ref['z_all'],data,val)
            founder[level,si,pos] = expit(z/np.asarray(temps)[None,:])
            del model,head,st
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old
    if level == 0: assert len(cal_errors) == 36

assert np.isfinite(big).all() and np.isfinite(founder).all() and np.isfinite(lrp).all() and np.isfinite(hgbp).all()
three = np.zeros(len(v),bool)
for _,held,site in mt.COHORTS[:3]: three |= (data['source'][v] == held) & (data['site'][v] == site)
allfour = np.zeros(len(v),bool)
for _,held,site in mt.COHORTS: allfour |= (data['source'][v] == held) & (data['site'][v] == site)
assert three.sum() == 1556 and allfour.sum() == 1764
summary={'calibration_checks':cal_errors,'cohorts':{},'rr_features':'first six existing rr_rhythm_12d features; redetected on each perturbed wave; zeros when fewer than three valid peaks','classic_macro_ap':None}
for cohort,mask in [('pooled_3main',three),('all_four',allfour)]:
    summary['cohorts'][cohort] = {}
    for name,p in [('BiGRU-MT4',big.mean(axis=1)),('ECGFounder',founder.mean(axis=1)),('LR',lrp),('HGB',hgbp)]:
        values=[]
        for level in range(5):
            aps=[]
            for j in range(4 if p.ndim==3 else 1):
                use=mask & (data['m4'][v,j] != 0)
                aps.append(float(average_precision_score(data['y4'][v[use],j],p[level,use,j] if p.ndim==3 else p[level,use])))
            values.append({'ap':aps,'macro_ap':float(np.mean(aps)) if len(aps)==4 else None})
        summary['cohorts'][cohort][name]=values
np.savez_compressed(destinations[0],rows=data['rows'][v],source=data['source'][v],site=data['site'][v],y4=data['y4'][v],m4=data['m4'][v],bigru=big,founder=founder,lr=lrp,hgb=hgbp,pooled_3main=three,all_four=allfour)
destinations[1].write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
lines=['# Perturbation results','', 'Macro AP is unavailable for LR and HGB, which are PVC-only classifiers.','']
for cohort,items in summary['cohorts'].items():
    lines += [f'## {cohort}', '', '| Model | Level | PVC AP | Change vs level 0 | Macro AP |', '|---|---:|---:|---:|---:|']
    for name,values in items.items():
        for level,r in enumerate(values):
            macro = 'NA' if r['macro_ap'] is None else f"{r['macro_ap']:.6f}"
            lines.append(f"| {name} | {level} | {r['ap'][0]:.6f} | {r['ap'][0]-values[0]['ap'][0]:+.6f} | {macro} |")
    lines.append('')
destinations[2].write_text('\n'.join(lines)+'\n')
print('COMPLETE',flush=True)
