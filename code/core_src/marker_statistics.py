"""Freeze reference geometries and run the prespecified training association family."""
import argparse
import json
import warnings
import time
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning, ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests
import riemann as R
from marker_protocol import load_data, load_fold, SOURCES, TARGETS


def _fit(x, y, source, hr, groups, sd, age=None, sex=None):
    columns = {'marker': x / sd, 'heart_rate': hr}
    if len(np.unique(source)) > 1:
        for s in sorted(np.unique(source))[1:]: columns['source_'+s] = (source == s).astype(float)
    for name, v in [('age', age), ('sex', sex)]:
        if v is not None and np.isfinite(v).all() and len(np.unique(v)) > 1: columns[name] = v
    design = sm.add_constant(pd.DataFrame(columns), has_constant='add')
    with warnings.catch_warnings():
        warnings.simplefilter('error', PerfectSeparationWarning)
        warnings.simplefilter('error', ConvergenceWarning)
        model = sm.Logit(y, design).fit(disp=0, cov_type='cluster', cov_kwds={'groups': groups}, maxiter=100)
    if not model.mle_retvals.get('converged', False): raise ValueError('nonconverged')
    b = float(model.params['marker']); ci = model.conf_int().loc['marker']
    values = [b, float(ci.iloc[0]), float(ci.iloc[1]), float(model.pvalues['marker'])]
    if not np.isfinite(values).all(): raise ValueError('nonfinite association')
    return values


def compute(root, held):
    started=time.perf_counter()
    root = Path(root); data = load_data(root); fold = load_fold(data, held)
    out = root / 'folds' / held
    if out.exists(): raise FileExistsError(out)
    ref = np.array(fold['reference_indices']); fit = np.array(fold['fit_indices']); val = np.array(fold['val_indices'])
    source = data['records'].source.to_numpy(); groups = data['records'].patient_group.to_numpy(); y = data['labels']; masks = data['masks']
    pearson = np.load(root/'raw_pearson.npy'); dispersion = np.load(root/'dispersion.npy'); cov = np.load(root/'raw_cov.npy'); corr = np.load(root/'raw_corr.npy')
    n = len(source); features = np.empty((n,37)); features[:,:28] = pearson; features[:,28] = dispersion
    centers = {}; training_sources = [s for s in SOURCES if s != held]
    setup_seconds=time.perf_counter()-started
    reference_seconds=0.0; distance_seconds=0.0
    for t, (name, col) in enumerate(TARGETS.items()):
        for j, (kind, matrices) in enumerate([('cov',cov), ('corr',corr)]):
            stage_start=time.perf_counter(); source_centers = []
            for s in training_sources:
                ix = ref[(source[ref] == s) & (masks[ref,col] == 1) & (y[ref,col] == 0)]
                if not len(ix): raise ValueError(f'empty reference {name} {s}')
                source_centers.append(R.mean_riemann(matrices[ix]))
            center = R.mean_riemann(np.stack(source_centers))
            centers[f'{name}_{kind}'] = center.tolist()
            reference_seconds+=time.perf_counter()-stage_start
            stage_start=time.perf_counter()
            features[:,29+2*t+j] = R.distance_riemann(center, matrices)
            distance_seconds+=time.perf_counter()-stage_start
    association_start=time.perf_counter()
    rows=[]; hr=np.asarray(data['rr'][:,0],float)
    for t, (name,col) in enumerate(TARGETS.items()):
        for feature in list(range(29)) + [29+2*t,30+2*t]:
            row={'target':name,'feature_index':feature,'p':None,'q':None,'effect':None,'ci_low':None,'ci_high':None,'source_effects':{},'failure':None,'validation_auroc':None,'validation_ap':None,'validation_effect':None,'validation_failure':None,'adjustment':'source and heart rate; age and sex unavailable in cohort; record-level clusters where patient unknown'}
            ix = fit[(masks[fit,col] == 1) & np.isfinite(features[fit,feature]) & np.isfinite(hr[fit])]
            row['n_fit']=len(ix); row['n_positive']=int(y[ix,col].sum())
            try:
                sd=float(np.std(features[ix,feature]));
                if not np.isfinite(sd) or sd <= 0 or len(np.unique(y[ix,col])) < 2: raise ValueError('no variation or outcome support')
                b,lo,hi,p=_fit(features[ix,feature], y[ix,col], source[ix], hr[ix], groups[ix], sd)
                row.update(effect=b,ci_low=lo,ci_high=hi,p=p)
                for s in training_sources:
                    subset=ix[source[ix]==s]
                    try:
                        estimate=_fit(features[subset,feature],y[subset,col],source[subset],hr[subset],groups[subset],sd)
                        row['source_effects'][s]=estimate[0]; row.setdefault('source_ci',{})[s]=estimate[1:3]
                    except Exception as exc: row['source_effects'][s]=None; row.setdefault('source_failures',{})[s]=str(exc)
                vi=val[(masks[val,col]==1) & np.isfinite(features[val,feature])]
                row['n_val']=len(vi)
                if len(np.unique(y[vi,col]))==2:
                    scores=np.sign(b)*features[vi,feature]; row['validation_auroc']=float(roc_auc_score(y[vi,col],scores)); row['validation_ap']=float(average_precision_score(y[vi,col],scores))
                    vhr=vi[np.isfinite(hr[vi])]
                    try: row['validation_effect']=_fit(features[vhr,feature],y[vhr,col],source[vhr],hr[vhr],groups[vhr],sd)[0]
                    except Exception as exc: row['validation_failure']=f'{type(exc).__name__}: {exc}'
            except Exception as exc: row['failure']=f'{type(exc).__name__}: {exc}'
            rows.append(row)
    association_seconds=time.perf_counter()-association_start
    selection_start=time.perf_counter()
    qs=multipletests([r['p'] if r['p'] is not None else 1 for r in rows],method='fdr_bh')[1]
    for r,q in zip(rows,qs):
        if r['p'] is not None: r['q']=float(q)
    selected={}
    for name in TARGETS:
        eligible=[r for r in rows if r['target']==name and r['q'] is not None and r['q']<.05 and all(r['source_effects'].get(s) is not None for s in training_sources) and np.sign(r['source_effects'][training_sources[0]]) == np.sign(r['source_effects'][training_sources[1]]) != 0]
        eligible.sort(key=lambda r:(r['q'],-abs(r['effect']),r['feature_index']))
        selected[name]=[r['feature_index'] for r in eligible[:3]]
    selected['union']=sorted(set(sum((selected[n] for n in TARGETS),[])))
    selection_seconds=time.perf_counter()-selection_start
    out.mkdir(parents=True); np.save(out/'candidate_features.npy',features)
    leads=['I','II','V1','V2','V3','V4','V5','V6']
    names=[f'pearson_z_{leads[i]}_{leads[j]}' for i in range(8) for j in range(i+1,8)] + ['beat_cov_airm_dispersion'] + [f'{name}_{kind}_airm_distance' for name in TARGETS for kind in ('cov','corr')]
    (out/'feature_names.json').write_text(json.dumps(names,indent=2)); (out/'reference_centers.json').write_text(json.dumps(centers)); (out/'associations.json').write_text(json.dumps(rows,indent=2)); (out/'selected_markers.json').write_text(json.dumps(selected,indent=2))
    (out/'timing.json').write_text(json.dumps({'setup_seconds':setup_seconds,'reference_seconds':reference_seconds,'distance_seconds':distance_seconds,'association_seconds':association_seconds,'selection_seconds':selection_seconds,'shared_joint_prepare_seconds':'unknown','method_specific_cold_seconds':'unknown','total_seconds':time.perf_counter()-started},indent=2))
    print(json.dumps({'fold':held,'tests':len(rows),'failed':sum(r['failure'] is not None for r in rows),'selected':selected}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--source',choices=SOURCES,required=True); a=p.parse_args(); compute(a.data,a.source)
