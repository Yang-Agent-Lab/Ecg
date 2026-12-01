"""Four fixed logistic baselines on the common frozen cohort."""
import json
import time
import warnings
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, confusion_matrix
from marker_protocol import load_data, load_fold, TARGETS


def run_marker_baseline_task(method_id, data_path, fold_source, output_dir, smoke=False):
    start=time.perf_counter()
    if method_id not in ('B1','B2','B3','B4'): raise ValueError('unknown baseline')
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=False)
    data=load_data(data_path); fold=load_fold(data,fold_source,require_markers=method_id=='B4')
    tr=np.asarray(fold['fit_indices']); va=np.asarray(fold['val_indices'])
    y=data['labels']; mask=data['masks']; rr=np.asarray(data['rr'],float)
    morph=np.asarray(data['morphology'],float) if method_id in ('B2','B3','B4') else None
    scores=np.full((len(va),11),np.nan); thresholds=np.full(11,np.nan); results={}; timings={}
    phases={'fit_seconds':0.0,'validation_seconds':0.0,'final_inference_seconds':0.0}
    no_marker_targets=[]
    for name,col in TARGETS.items():
        t=time.perf_counter(); blocks=[]
        if method_id in ('B1','B3','B4'): blocks.append(rr)
        if morph is not None: blocks.append(morph)
        selected=fold['selected_markers'][name] if method_id=='B4' else []
        if method_id=='B4' and not selected: no_marker_targets.append(name)
        if selected: blocks.append(np.asarray(fold['candidate_features'])[:,selected])
        x=np.concatenate(blocks,axis=1)
        fit=tr[mask[tr,col]==1]; observed=mask[va,col]==1
        entry={'selected_markers':selected,'same_input_as_B3':method_id=='B4' and not selected,'status':'failed'}
        phase='fit_seconds'; phase_start=time.perf_counter()
        try:
            a=x[fit]; finite=np.isfinite(a); count=finite.sum(axis=0)
            fill=np.divide(np.where(finite,a,0).sum(axis=0),count,out=np.zeros(a.shape[1]),where=count>0)
            missing=(~np.isfinite(morph)).astype(float) if morph is not None else np.empty((len(x),0)); imputed=np.where(np.isfinite(x),x,fill)
            z=np.concatenate([imputed,missing],axis=1)
            center=z[fit].mean(axis=0); scale=z[fit].std(axis=0); scale[scale==0]=1
            z=(z-center)/scale
            clf=LogisticRegression(C=1.0,penalty='l2',max_iter=1000,random_state=42)
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                clf.fit(z[fit],y[fit,col])
            phases[phase]+=time.perf_counter()-phase_start
            phase='validation_seconds'; phase_start=time.perf_counter()
            p=clf.predict_proba(z[va])[:,1]
            yy=y[va,col][observed]; pp=p[observed]
            if len(np.unique(yy))!=2: raise ValueError('validation target lacks both classes')
            grid=np.linspace(.05,.95,19); threshold=float(grid[np.argmax([f1_score(yy,pp>=q,zero_division=0) for q in grid])]); thresholds[col]=threshold
            tn,fp,fn,tp=confusion_matrix(yy,pp>=threshold,labels=[0,1]).ravel()
            entry.update(status='completed',n_fit=int(len(fit)),n_val=int(len(yy)),auroc=float(roc_auc_score(yy,pp)),ap=float(average_precision_score(yy,pp)),f1=float(f1_score(yy,pp>=threshold,zero_division=0)),sensitivity=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)),threshold=threshold,all_missing_fit_columns=np.flatnonzero(count==0).tolist())
            phases[phase]+=time.perf_counter()-phase_start
            phase='final_inference_seconds'; phase_start=time.perf_counter()
            scores[:,col]=clf.predict_proba(z[va])[:,1]
            phases[phase]+=time.perf_counter()-phase_start; phase=None
        except Exception as exc:
            if phase is not None: phases[phase]+=time.perf_counter()-phase_start
            entry['status']='failed'; entry['failure']=f'{type(exc).__name__}: {exc}'
        results[name]=entry; timings[name]=time.perf_counter()-t
    completed=all(x['status']=='completed' for x in results.values())
    macro={k:float(np.mean([results[n][k] for n in TARGETS])) for k in ('auroc','ap','f1','sensitivity','specificity')} if completed else None
    np.savez_compressed(out/'validation_predictions.npz',scores=scores,labels=y[va],masks=mask[va],indices=va,thresholds=thresholds)
    result={'method_id':method_id,'fold_source':fold_source,'seed':42,'smoke':smoke,'status':'completed' if completed else 'failed','score_role':'development_selection','score_scope':'four_targets','targets':results,'no_marker_targets':no_marker_targets,'macro':macro,'timings':timings,**phases,'method_specific_cold_seconds':'unknown','shared_joint_prepare_seconds':'unknown','wall_seconds':time.perf_counter()-start,'valid_length_rule':data['provenance']['valid_length_rule']}
    (out/'result.json').write_text(json.dumps(result,indent=2)); return result
