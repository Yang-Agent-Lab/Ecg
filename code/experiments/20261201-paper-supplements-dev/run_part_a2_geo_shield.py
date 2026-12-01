import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys, json, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

base=Path('<SERVER_DATA_ROOT>')
out=base/'07_paper_supplements_dev/part_a_perturbation_speed'
scratch=base/'03_core_batches_scratch'
root=Path('<SERVER_CODE_ROOT>')
sys.path[:0]=[str(out),str(base/'04_code_results_logs/releases/exploration-20261104-batch-v1'),str(base/'04_code_results_logs/src'),str(scratch)]+[str(p) for p in scratch.iterdir() if p.is_dir()]
import perturbation_dev as pert
import multitask_confounder_highpass_stage1_6seed_20261124 as mt
spec=importlib.util.spec_from_file_location('geo',scratch/'20261124-airm-record-targeted-cov-6seed/airm_record_targeted_cov_6seed_20261124.py')
geo=importlib.util.module_from_spec(spec); spec.loader.exec_module(geo)
mt.frozen.DATA_ROOT_REL=base/'01_core_datasets/data-science-three-source-20261106-v1'
names=('cov_airm_full','cov_le','cov_euc_trnorm','cov_euc_raw','corr40_le')
sel=np.array([0,1,6,7,8,9,10,11])

def worker(task):
    i,w,mask,W=task
    n=int(mask.sum())
    rec=geo.extract_single_short_record((i,w,n,W))
    corr=geo.compute_corr40_perturbed(w[None],mask[None],None if W is None else W[None])[0]
    f=rec[2]
    return i,[f['airm'],f['le'],f['euc_trnorm'],f['euc_raw'],corr],rec[3:7]

def extract(waves,masks,Ws=None):
    tasks=((i,waves[i],masks[i],None if Ws is None else Ws[i]) for i in range(len(waves)))
    vals={n:[] for n in names}; flags=[]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i,features,flag in ex.map(worker,tasks,chunksize=8):
            for n,x in zip(names,features): vals[n].append(x)
            flags.append(flag)
    return {n:np.asarray(x) for n,x in vals.items()},np.asarray(flags,dtype=bool)

def peaks(w,n):
    n=max(min(int(n),1000),30)
    p=geo.detect_r(geo.highpass(w,n)[sel],n)
    return p[(p>=10)&(p<=n-15)]

def match(a,b):
    # Greedy one-to-one matching of sorted detections within two samples.
    i=j=hit=0
    while i<len(a) and j<len(b):
        if abs(int(a[i])-int(b[j]))<=2: hit+=1; i+=1; j+=1
        elif a[i]<b[j]: i+=1
        else: j+=1
    return hit

def main():
    outputs=[out/'summary_part_a2_geo_shield.json',out/'tables_part_a2_geo_shield.md']
    assert not any(p.exists() for p in outputs), 'refusing to overwrite'
    data=mt.load_tv_data_with_4tasks(root)
    assert len(data['rows'])==7112 and set(data['role']) <= {'T','V'}
    assert not any('georgia' in s.lower() for s in data['source'])
    t=np.flatnonzero(data['role']=='T'); v=np.flatnonzero(data['role']=='V')
    assert len(t)==5348 and len(v)==1764
    with np.load(out/'wave_classic_perturb_preds.npz') as z:
        assert np.array_equal(z['rows'],data['rows'][v])
        assert np.array_equal(z['y4'],data['y4'][v]) and np.array_equal(z['m4'],data['m4'][v])
        big=z['bigru'].mean(axis=1)[:,:,0].copy(); founder=z['founder'].mean(axis=1)[:,:,0].copy()
        masks={'pooled_3main':z['pooled_3main'].astype(bool),'all_four':z['all_four'].astype(bool)}
    assert masks['pooled_3main'].sum()==1556 and masks['all_four'].sum()==1764
    print('clean T features',flush=True)
    train,_=extract(data['wave'][t],data['valid_mask'][t]); models={}
    for held in mt.HELD_SOURCES:
        fit=data['source'][t]!=held
        for n in names:
            model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=.2,random_state=20261124))
            model.fit(train[n][fit],data['y'][t][fit]); models[held,n]=model
    del train
    waves=data['wave'][v]; valid=data['valid_mask'][v]; lengths=valid.sum(axis=1)
    cleanpeaks=[peaks(w,n) for w,n in zip(waves,lengths)]
    predicted={mode:{n:np.zeros((5,len(v))) for n in names} for mode in ('fixed','redetected')}
    drift=[]; peakstats=[]; ref=None; ref_flags=None
    for lev in range(5):
        print('level',lev,'fixed',flush=True)
        W=pert.matrices(1764,lev,seed=20261124)
        fixed,flags=extract(waves,valid,W)
        if lev==0: ref,ref_flags=fixed,flags
        row={'level':lev,'degenerate_qrs':int(flags[:,0].sum()),'degenerate_stt':int(flags[:,1].sum()),'fallback_qrs':int(flags[:,2].sum()),'fallback_stt':int(flags[:,3].sum()),'features':{}}
        use=~(flags|ref_flags).any(axis=1)
        row['nondegenerate_n']=int(use.sum())
        for n in names:
            den=np.linalg.norm(ref[n],axis=1); ok=use & (den>1e-12)
            d=np.linalg.norm(fixed[n][ok]-ref[n][ok],axis=1)/den[ok]
            row['features'][n]={'n':int(ok.sum()),'median':float(np.median(d)) if len(d) else None,'max':float(np.max(d)) if len(d) else None}
        drift.append(row)
        if lev==0: red=fixed; rflags=flags; rp=cleanpeaks
        else:
            print('level',lev,'redetected',flush=True)
            disturbed=pert.reconstruct(np.einsum('nij,njt->nit',W,waves[:,sel,:],optimize=True)).astype(np.float32)
            disturbed*=valid[:,None,:]
            rp=[peaks(w,n) for w,n in zip(disturbed,lengths)]
            red,rflags=extract(disturbed,valid)
        hits=sum(match(a,b) for a,b in zip(cleanpeaks,rp)); na=sum(map(len,cleanpeaks)); nb=sum(map(len,rp))
        peakstats.append({'level':lev,'matched':hits,'clean_peaks':na,'redetected_peaks':nb,'recall':hits/na if na else None,'precision':hits/nb if nb else None,'degenerate_qrs':int(rflags[:,0].sum()),'degenerate_stt':int(rflags[:,1].sum()),'fallback_qrs':int(rflags[:,2].sum()),'fallback_stt':int(rflags[:,3].sum())})
        for mode,features in [('fixed',fixed),('redetected',red)]:
            for held in mt.HELD_SOURCES:
                pos=np.flatnonzero(data['source'][v]==held)
                for n in names: predicted[mode][n][lev,pos]=models[held,n].predict_proba(features[n][pos])[:,1]
    scores={}
    y=data['y4'][v,0]; eligible=data['m4'][v,0]!=0
    for cohort,cmask in masks.items():
        m=cmask & eligible; scores[cohort]={}
        for mode in ('fixed','redetected'):
            curves={n:predicted[mode][n] for n in names}
            a=predicted[mode]['cov_airm_full']; dual=(big+founder)/2
            curves.update({'BiGRU':big,'BiGRU + AIRM':(big+a)/2,'BiGRU + Founder':dual,'BiGRU + Founder + AIRM':(dual+a)/2})
            scores[cohort][mode]={n:[float(average_precision_score(y[m],p[l,m])) for l in range(5)] for n,p in curves.items()}
    summary={'definition':'C=0.2 logistic regression, leave-one-source-out; equal probability weighting, dual model and AIRM each 0.5 in triple; descriptive V results','drift':drift,'peak_matching':peakstats,'AP':scores}
    outputs[0].write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    lines=['# 几何特征与扰动分析','','融合采用固定概率等权；三模型融合为 BiGRU 25%、Founder 25%、AIRM 50%。非退化集合排除 QRS 或 ST 段退化及回退；漂移另排除基准特征范数不大于 1e-12 的记录。','','| 档位 | QRS退化 | ST退化 | QRS回退 | ST回退 | 非退化数 |','|---:|---:|---:|---:|---:|---:|']
    for r in drift: lines.append(f"| {r['level']} | {r['degenerate_qrs']} | {r['degenerate_stt']} | {r['fallback_qrs']} | {r['fallback_stt']} | {r['nondegenerate_n']} |")
    lines+=['','| 档位 | 特征 | 样本数 | 相对漂移中位数 | 最大值 |','|---:|---|---:|---:|---:|']
    for r in drift:
        for n,d in r['features'].items(): lines.append(f"| {r['level']} | {n} | {d['n']} | {d['median']} | {d['max']} |")
    lines+=['','| 档位 | 匹配峰数 | 干净峰数 | 重检峰数 | 匹配召回率 | 匹配精确率 |','|---:|---:|---:|---:|---:|---:|']
    for r in peakstats: lines.append(f"| {r['level']} | {r['matched']} | {r['clean_peaks']} | {r['redetected_peaks']} | {r['recall']} | {r['precision']} |")
    for cohort, modes in scores.items():
        for mode,curves in modes.items():
            lines += ['',f'## {cohort} / {mode}','','| 模型 | Level 0 | Level 1 | Level 2 | Level 3 | Level 4 | Level 4 - 0 |','|---|---:|---:|---:|---:|---:|---:|']
            for n,a in curves.items(): lines.append('| '+n+' | '+' | '.join(f'{x:.6f}' for x in a)+f' | {a[4]-a[0]:+.6f} |')
            lines += ['', '| 模型 | Level 0 差值 | Level 1 差值 | Level 2 差值 | Level 3 差值 | Level 4 差值 |', '|---|---:|---:|---:|---:|---:|']
            for n,a in curves.items(): lines.append('| '+n+' | '+' | '.join(f'{x-a[0]:+.6f}' for x in a)+' |')
    outputs[1].write_text('\n'.join(lines)+'\n')
    print('COMPLETE',flush=True)

if __name__=='__main__': main()
