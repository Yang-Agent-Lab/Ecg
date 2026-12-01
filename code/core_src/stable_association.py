"""E1: geometry-outcome OLS and source-stratified group stability."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests
from stable_protocol import SOURCES, load_data, load_fold

FIXED = {'a': 0, 'b': 6, 'd': 28}


def _tv_identity(data, train, val):
    """Bind all T/V inputs by cache key, including morphology and full records."""
    from stable_train import tv_identity, _validate_input_identity
    _validate_input_identity(data)
    base = tv_identity(data, train, val)
    rec = data['records']; cols = sorted(c for c in rec.columns if c != 'row_index')
    morph = np.asarray(data['morphology'])
    if morph.shape != (len(rec), 25): raise ValueError('morphology must be N x 25')
    rh = hashlib.sha256(); mh = hashlib.sha256()
    for part, indices in (('T', train), ('V', val)):
        for key, i in sorted((str(rec.iloc[int(i)].cache_key), int(i)) for i in indices):
            prefix=(part+'\0'+key+'\0').encode()
            row={c: None if __import__('pandas').isna(rec.iloc[i][c]) else str(rec.iloc[i][c]) for c in cols}
            rh.update(prefix+json.dumps(row,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())
            value=np.ascontiguousarray(morph[i]); mh.update(prefix+(value.dtype.str+str(value.shape)).encode()+value.tobytes())
    return {'model_tv_identity':base,'record_columns':cols,'full_records_sha256':rh.hexdigest(),'morphology_sha256':mh.hexdigest()}


def _tv_fold(data, held):
    from stable_protocol import build_tv_indices
    if held!='CPSC' or data.get('admission_grade')!='SCIENCE_READY_TV_ONLY': raise ValueError('CPSC SCIENCE_READY_TV_ONLY required')
    fold=data['fold']; t=np.asarray(fold['train_indices'],int); v=np.asarray(fold['inner_val_indices'],int); e=np.asarray(fold['evaluation_indices'],int)
    src=data['records'].source.to_numpy(); groups=data['records'].patient_group.astype(str).to_numpy()
    joined=np.r_[t,v,e]; n=len(src)
    if (fold.get('pending_source')!='CPSC' or fold.get('evaluation_status')!='PENDING_DATA' or len(e) or not len(t) or not len(v)
            or not np.array_equal(np.sort(joined),np.arange(n)) or set(src)!={'PTB-XL','Chapman-Ningbo'}
            or set(src[t])!=set(src) or set(src[v])!=set(src) or set(groups[t]) & set(groups[v])):
        raise ValueError('invalid T/V-only partition or sources')
    expected_t,expected_v=build_tv_indices(data['records'],held,42)
    if not np.array_equal(t,expected_t) or not np.array_equal(v,expected_v): raise ValueError('T/V split differs from frozen seed42')
    return t,v


def _eval_fold(data, identity):
    if data.get('admission_grade')!='SCIENCE_READY': raise ValueError('SCIENCE_READY three-source data required')
    if set(data['records'].source)!={'PTB-XL','Chapman-Ningbo','CPSC'}: raise ValueError('three admitted sources required')
    fold=load_fold(data,'CPSC'); t=np.asarray(fold['train_indices'],int); v=np.asarray(fold['inner_val_indices'],int); e=np.asarray(fold['evaluation_indices'],int)
    src=data['records'].source.to_numpy(); groups=data['records'].patient_group.astype(str).to_numpy(); n=len(src)
    if (not len(e) or not np.array_equal(np.sort(np.r_[t,v,e]),np.arange(n)) or not np.all(src[e]=='CPSC')
            or set(groups[t]) & set(groups[v]) or set(groups[t]) & set(groups[e]) or set(groups[v]) & set(groups[e])):
        raise ValueError('invalid full T/V/E partition')
    if _tv_identity(data,t,v)!=identity: raise ValueError('frozen T/V identity mismatch')
    return e


def _write_frozen(output, result):
    out=Path(output); out.mkdir(parents=True,exist_ok=False)
    raw=json.dumps(result,indent=2,allow_nan=False).encode(); (out/'fit.json').write_bytes(raw)
    (out/'fit.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    return out


def _read_frozen(path):
    p=Path(path); raw=(p/'fit.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=(p/'fit.sha256').read_text().strip(): raise ValueError('frozen fit SHA mismatch')
    return json.loads(raw)


def _holm_external(items):
    """Adjust the fixed three-marker development-heldout family; failed p=1."""
    if len(items) != 3 or {x['marker'] for x in items} != set(FIXED):
        raise ValueError('external family must contain a, b, d exactly once')
    pvalues = []
    for item in items:
        effect = item.get('effect')
        p = effect.get('p') if effect and not item.get('failure') else None
        if p is not None and (not np.isfinite(p) or not 0 <= p <= 1): p = None
        item['raw_p'] = float(p) if p is not None else None
        item['status'] = 'OK' if p is not None else 'NOT_EVALUABLE'
        item['holm_input_p'] = float(p) if p is not None else 1.0
        pvalues.append(item['holm_input_p'])
    adjusted = multipletests(pvalues, method='holm')[1]
    for item, q in zip(items, adjusted):
        item['holm_p'] = float(q) if item['status'] == 'OK' else None
    return items


def _grade(data, smoke, science_approved):
    if data['admission_grade'] == 'EXPLORATORY_LEGACY':
        if not smoke: raise ValueError('legacy data are engineering smoke only')
    elif data['admission_grade'] != 'SCIENCE_READY' or (not smoke and not science_approved):
        raise ValueError('SCIENCE_READY and CEO approval are required')


def _ols(g, pvc, hr, source, groups, adjustment):
    keep = np.isfinite(g) & np.isfinite(pvc)
    if adjustment == 'A1': keep &= np.isfinite(hr)
    g, pvc, hr, source, groups = [np.asarray(a)[keep] for a in (g,pvc,hr,source,groups)]
    columns = [np.ones(len(g)), pvc]
    if adjustment == 'A1':
        columns.append(hr)
        for s in sorted(np.unique(source))[1:]: columns.append((source == s).astype(float))
    X=np.column_stack(columns)
    if len(g) <= X.shape[1] or len(np.unique(pvc)) < 2 or len(np.unique(groups)) < 2 or np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError('insufficient support or rank')
    model=sm.OLS(g,X).fit(cov_type='cluster',cov_kwds={'groups':groups})
    ci=model.conf_int()[1]; vals=[model.params[1], ci[0],ci[1],model.pvalues[1]]
    if not np.isfinite(vals).all(): raise ValueError('nonfinite estimate')
    return {'beta':float(vals[0]),'ci95':[float(vals[1]),float(vals[2])],'p':float(vals[3]),'n':len(g),'n_positive':int(pvc.sum()),'n_groups':len(np.unique(groups))}


def _family(data, indices, *, cluster_override=None):
    rec=data['records']; y=np.asarray(data['labels'])[:,0]; masks=np.asarray(data['masks'])[:,0]; geom=np.asarray(data['transformed_geometry']); hr=np.asarray(data['rr'])[:,0]
    idx=np.asarray(indices,dtype=int); groups=rec.patient_group.to_numpy()[idx] if cluster_override is None else np.asarray(cluster_override)
    src=rec.source.to_numpy()[idx]; means=np.nanmean(geom[idx],axis=0); stds=np.nanstd(geom[idx],axis=0)
    results=[]
    for j in range(29):
        row={'feature_id':j,'mean_T':float(means[j]) if np.isfinite(means[j]) else None,'sd_T':float(stds[j]) if np.isfinite(stds[j]) else None,'A0':None,'A1':None,'A2':{'status':'NA','reason':'demographics and predeclared quality not established'},'failure':{}}
        use=(masks[idx]==1)
        for adjustment in ('A0','A1'):
            try:
                if not np.isfinite(stds[j]) or stds[j]<=0: raise ValueError('zero or invalid T standard deviation')
                row[adjustment]=_ols((geom[idx,j][use]-means[j])/stds[j],y[idx][use],hr[idx][use],src[use],groups[use],adjustment)
            except Exception as exc: row['failure'][adjustment]=f'{type(exc).__name__}: {exc}'
        row['source_A1']={}
        for s in np.unique(src):
            within=use & (src==s)
            try:
                if not np.isfinite(stds[j]) or stds[j]<=0: raise ValueError('invalid T standard deviation')
                row['source_A1'][s]=_ols((geom[idx,j][within]-means[j])/stds[j],y[idx][within],hr[idx][within],src[within],groups[within],'A1')
            except Exception as exc: row['source_A1'][s]={'status':'NA','reason':f'{type(exc).__name__}: {exc}'}
        results.append(row)
    q=multipletests([r['A1']['p'] if r['A1'] else 1.0 for r in results],method='fdr_bh')[1]
    for r, value in zip(results,q): r['q_A1']=float(value) if r['A1'] else None
    return results


def _select(rows):
    eligible=[r for r in rows if r['A1'] and r['q_A1'] is not None and r['q_A1']<.05]
    eligible.sort(key=lambda r:(r['q_A1'],-abs(r['A1']['beta']),r['feature_id']))
    return [r['feature_id'] for r in eligible[:3]]


def _stability_entry(feature_id, observed, direction, count):
    if count <= 0 or len(observed) > count: raise ValueError('invalid resample counts')
    return {'feature_id':feature_id,'frequency':len(observed)/count,'n_selected':len(observed),'n_resamples_total':count,
            'direction_consistency':sum(x==direction for x in observed)/len(observed) if observed and direction else None,
            'direction_consistency_denominator':'selected_resamples_with_defined_T_direction','flag_070':len(observed)/count>=.70}


def _draw_groups(data, indices, seed):
    records=data['records']; src=records.source.to_numpy(); groups=records.patient_group.to_numpy(); indices=np.asarray(indices)
    rng=np.random.default_rng(seed); drawn=[]; cluster=[]
    for s in SOURCES:
        part=indices[src[indices]==s]
        if not len(part): continue
        unique=np.unique(groups[part]); samples=rng.choice(unique,size=len(unique),replace=True)
        for draw_id, group in enumerate(samples):
            selected=part[groups[part]==group]; drawn.extend(selected.tolist()); cluster.extend([f'{s}:draw:{draw_id}']*len(selected))
    return np.asarray(drawn,dtype=int),np.asarray(cluster)


def fit_only(data, held, output, *, smoke=False, science_approved=False, smoke_resamples=None):
    if not smoke and not science_approved: raise ValueError('CEO approval required for formal fit')
    t,v=_tv_fold(data,held); identity=_tv_identity(data,t,v)
    count=100 if smoke_resamples is None else smoke_resamples
    if count!=100 and (not smoke or not 1<=count<=100): raise ValueError('short resampling only for smoke')
    out=Path(output); out.mkdir(parents=True,exist_ok=False)
    seeds=np.random.default_rng(42).integers(0,2**32,size=100,dtype=np.uint32).astype(int).tolist()
    (out/'bootstrap_seeds.json').write_text(json.dumps(seeds,indent=2))
    rows=_family(data,t); subsets=[]; signs=[]
    for seed in seeds[:count]:
        idx,clusters=_draw_groups(data,t,seed); res=_family(data,idx,cluster_override=clusters); chosen=_select(res)
        subsets.append(chosen); signs.append({str(j):int(np.sign(res[j]['A1']['beta'])) for j in chosen})
    stability=[_stability_entry(j,[s[str(j)] for s in signs if str(j) in s],int(np.sign(rows[j]['A1']['beta'])) if rows[j]['A1'] else None,count) for j in range(29)]
    jaccard=[len(set(a)&set(b))/len(set(a)|set(b)) if set(a)|set(b) else 1.0 for a,b in itertools.combinations(subsets,2)]
    pending=[{'marker':name,'feature_id':j,'status':'PENDING_DATA','effect':None,'ci95':None,'raw_p':None,'holm_p':None} for name,j in FIXED.items()]
    result={'kind':'E1_fit_only','status':'FIT_COMPLETE_EVALUATION_PENDING','held_source':held,'engineering_only':smoke,'cohort_id':data['cohort_id'],'tv_identity':identity,'family_size':29,'failed_p_for_BH':1,'rows':rows,'selection':_select(rows),'resamples':count,'seeds':seeds,'resampled_sets':subsets,'stability':stability,'jaccard_empty_empty':1.0,'jaccard':jaccard,'evaluation_role':'development_heldout','external_fixed':pending,'external_correction':'holm_three','evaluation_status':'PENDING_DATA','A2_status':'NA','A2_reason':'verified demographics and prespecified quality not established'}
    raw=json.dumps(result,indent=2,allow_nan=False).encode(); (out/'fit.json').write_bytes(raw); (out/'fit.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    return result


def evaluate_only(data, fit_dir, output, *, smoke=False, science_approved=False):
    fit=_read_frozen(fit_dir)
    if fit.get('kind')!='E1_fit_only' or fit.get('status')!='FIT_COMPLETE_EVALUATION_PENDING' or fit.get('held_source')!='CPSC': raise ValueError('invalid frozen E1 fit')
    if bool(fit['engineering_only'])!=bool(smoke) or (not smoke and not science_approved): raise ValueError('smoke mismatch or CEO approval missing')
    ev=_eval_fold(data,fit['tv_identity']); src=data['records'].source.to_numpy(); group=data['records'].patient_group.to_numpy(); labels=np.asarray(data['labels'])[:,0]; mask=np.asarray(data['masks'])[:,0]; g=np.asarray(data['transformed_geometry']); hr=np.asarray(data['rr'])[:,0]
    items=[]
    for name,j in FIXED.items():
        row=fit['rows'][j]; ix=ev[(mask[ev]==1)&np.isfinite(g[ev,j])]
        item={'marker':name,'feature_id':j,'training_direction':int(np.sign(row['A1']['beta'])) if row['A1'] else None,'effect':None,'auroc':None,'ap':None,'failure':None,'n':len(ix),'n_positive':int(labels[ix].sum()),'support_status':'LOW_POSITIVE_SUPPORT_LT30' if labels[ix].sum()<30 else 'AT_LEAST_30_NOT_SUFFICIENCY_CLAIM'}
        try:
            if not row['A1'] or not row['sd_T']: raise ValueError('training A1 unavailable')
            item['effect']=_ols((g[ix,j]-row['mean_T'])/row['sd_T'],labels[ix],hr[ix],src[ix],group[ix],'A1')
            if len(np.unique(labels[ix]))==2:
                score=item['training_direction']*g[ix,j]; item['auroc']=float(roc_auc_score(labels[ix],score)); item['ap']=float(average_precision_score(labels[ix],score))
        except Exception as exc: item['failure']=f'{type(exc).__name__}: {exc}'
        items.append(item)
    result={'kind':'E1_evaluate_only','status':'EVALUATION_COMPLETE' if all(x['status']=='OK' for x in _holm_external(items)) else 'partial','evaluation_role':'development_heldout','held_source':'CPSC','engineering_only':smoke,'external_fixed':items,'tv_identity':fit['tv_identity'],'fit_sha256':(Path(fit_dir)/'fit.sha256').read_text().strip()}
    out=Path(output); out.mkdir(parents=True,exist_ok=False); (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)); return result


def run(data, held, output, *, smoke=False, science_approved=False, smoke_resamples=None):
    _grade(data,smoke,science_approved); fold=load_fold(data,held); tr=fold['train_indices']; ev=fold['evaluation_indices']; out=Path(output); out.mkdir(parents=True,exist_ok=False)
    count=100 if smoke_resamples is None else smoke_resamples
    if count!=100 and (not smoke or not 1<=count<=100): raise ValueError('short resampling only for smoke')
    seeds=np.random.default_rng(42).integers(0,2**32,size=100,dtype=np.uint32).astype(int).tolist()
    (out/'bootstrap_seeds.json').write_text(json.dumps(seeds,indent=2))
    rows=_family(data,tr); selection=_select(rows); subsets=[]; signs=[]
    for seed in seeds[:count]:
        idx, clusters=_draw_groups(data,tr,seed); res=_family(data,idx,cluster_override=clusters); chosen=_select(res)
        subsets.append(chosen); signs.append({str(j):int(np.sign(res[j]['A1']['beta'])) for j in chosen})
    stability=[]
    for j in range(29):
        observed=[s[str(j)] for s in signs if str(j) in s]; direction=int(np.sign(rows[j]['A1']['beta'])) if rows[j]['A1'] else None
        stability.append(_stability_entry(j,observed,direction,count))
    jaccard=[len(set(a)&set(b))/len(set(a)|set(b)) if set(a)|set(b) else 1.0 for a,b in itertools.combinations(subsets,2)]
    src=data['records'].source.to_numpy(); group=data['records'].patient_group.to_numpy(); labels=np.asarray(data['labels'])[:,0]; mask=np.asarray(data['masks'])[:,0]; g=np.asarray(data['transformed_geometry']); hr=np.asarray(data['rr'])[:,0]
    external=[]
    for name,j in FIXED.items():
        row=rows[j]; ix=ev[(mask[ev]==1)&np.isfinite(g[ev,j])]; item={'marker':name,'feature_id':j,'training_direction':int(np.sign(row['A1']['beta'])) if row['A1'] else None,'effect':None,'auroc':None,'ap':None,'failure':None,'n':len(ix),'n_positive':int(labels[ix].sum()),'support_status':'LOW_POSITIVE_SUPPORT_LT30' if labels[ix].sum()<30 else 'AT_LEAST_30_NOT_SUFFICIENCY_CLAIM'}
        try:
            if not row['A1'] or not row['sd_T']: raise ValueError('training A1 unavailable')
            item['effect']=_ols((g[ix,j]-row['mean_T'])/row['sd_T'],labels[ix],hr[ix],src[ix],group[ix],'A1')
            if len(np.unique(labels[ix]))==2:
                score=item['training_direction']*g[ix,j]; item['auroc']=float(roc_auc_score(labels[ix],score)); item['ap']=float(average_precision_score(labels[ix],score))
        except Exception as exc: item['failure']=f'{type(exc).__name__}: {exc}'
        external.append(item)
    _holm_external(external)
    result={'status':'completed','engineering_only':smoke,'admission_grade':data['admission_grade'],'held_source':held,'evaluation_role':'development_heldout','cohort_id':data['cohort_id'],'family_size':29,'failed_p_for_BH':1,'formula_A0':'geometry standardized using T ~ 1 + PVC','formula_A1':'geometry standardized using T ~ 1 + PVC + heart rate + source fixed effects','covariance':'cluster robust by verified patient else record group','d_transform':'log1p before T standardization','A2_status':'NA','A2_reason':'verified demographics and prespecified quality covariate not established','selection':selection,'resamples':count,'seed_file':'bootstrap_seeds.json','resampled_sets':subsets,'stability':stability,'jaccard_empty_empty':1.0,'jaccard':jaccard,'external_family_size':3,'external_correction':'holm','external_failed_p_for_correction':1.0,'external_fixed':external,'rows':rows}
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)); print(json.dumps({'fold':held,'family':len(rows),'resamples':count,'status':'completed','engineering_only':smoke}),flush=True); return result


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--source',choices=SOURCES,required=True); p.add_argument('--output',required=True); p.add_argument('--smoke',action='store_true'); p.add_argument('--smoke-resamples',type=int); p.add_argument('--science-approved',action='store_true'); modes=p.add_mutually_exclusive_group(); modes.add_argument('--fit-only',action='store_true'); modes.add_argument('--evaluate-only',action='store_true'); p.add_argument('--fit-dir'); a=p.parse_args()
    if a.fit_only:
        from stable_protocol import load_training_data
        fit_only(load_training_data(a.data,a.source),a.source,a.output,smoke=a.smoke,science_approved=a.science_approved,smoke_resamples=a.smoke_resamples)
    elif a.evaluate_only:
        if a.source!='CPSC' or not a.fit_dir: p.error('evaluate-only requires CPSC and --fit-dir')
        evaluate_only(load_data(a.data),a.fit_dir,a.output,smoke=a.smoke,science_approved=a.science_approved)
    else: run(load_data(a.data,allow_legacy=a.smoke),a.source,a.output,smoke=a.smoke,science_approved=a.science_approved,smoke_resamples=a.smoke_resamples)
