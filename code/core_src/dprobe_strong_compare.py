"""Read-only prediction/metric audit and paired strong-versus-stable comparison."""
import argparse,csv,hashlib,json,math,time
from pathlib import Path
import numpy as np
from stable_protocol import load_data,load_fold,TARGETS
from stable_evaluate import choose_thresholds,evaluate,paired_bootstrap

STRONG=('RibeiroResNet1D_RR','InceptionTimeSingle_RR')
OLD=('F00','F10','F01','F11')
METRICS=('auroc','ap','f1','sensitivity','specificity','ppv','brier')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def mapping(items,names):
    d={}
    for item in items:
        k,sep,v=item.partition('=')
        if not sep or k in d or k not in names:raise ValueError('invalid or duplicate model path')
        d[k]=Path(v).resolve()
    if set(d)!=set(names):raise ValueError('missing model path')
    return d

def compare_tree(a,b,path='root'):
    if isinstance(a,dict) and isinstance(b,dict):
        if set(a)!=set(b):raise ValueError('readback keys differ '+path)
        for k in a:compare_tree(a[k],b[k],path+'.'+k)
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):raise ValueError('readback list length differs '+path)
        for i,(x,y) in enumerate(zip(a,b)):compare_tree(x,y,path+f'[{i}]')
    elif isinstance(a,(float,int)) and not isinstance(a,bool) and isinstance(b,(float,int)) and not isinstance(b,bool):
        if not (math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12)):raise ValueError(f'readback numeric mismatch {path}: {a} vs {b}')
    elif a!=b:raise ValueError(f'readback value mismatch {path}: {a} vs {b}')

def read_prediction(path,data,indices,thresholds,held,phase):
    with np.load(path,allow_pickle=False) as z:
        required=('indices','record_keys','patient_group','labels','masks','scores','target_order','thresholds_f1','thresholds_spec95')
        if not set(required).issubset(z.files):raise ValueError('missing prediction fields: '+str(path))
        x={k:z[k] for k in required}
    if not np.array_equal(x['indices'],indices):raise ValueError(f'{phase} indices differ: {path}')
    rows=data['records'].iloc[indices]
    for key,expected in [('record_keys',rows.cache_key.astype(str).to_numpy()),('patient_group',rows.patient_group.astype(str).to_numpy()),
                         ('labels',np.asarray(data['labels'][indices])),('masks',np.asarray(data['masks'][indices])),('target_order',np.asarray(TARGETS))]:
        if not np.array_equal(x[key],expected):raise ValueError(f'{phase} {key} mismatch: {path}')
    if phase=='E' and not np.all(rows.source.to_numpy()==held):raise ValueError('held-source mismatch')
    if x['scores'].shape!=(len(indices),4) or not np.isfinite(x['scores']).all() or np.any((x['scores']<0)|(x['scores']>1)):raise ValueError('invalid prediction scores')
    for name in ('f1','spec95'):
        expected=np.asarray([np.nan if t[name] is None else t[name] for t in thresholds],float)
        if not np.array_equal(x['thresholds_'+name],expected,equal_nan=True):raise ValueError('saved threshold mismatch: '+str(path))
    return x

def read_model(name,directory,fit_dir,data,fold,held):
    result=json.loads((directory/'result.json').read_text()); fit=json.loads((fit_dir/'result.json').read_text()) if fit_dir else result
    exit_file=directory.parent/(directory.name+'.exit.json')
    if name in STRONG:
        exit_info=json.loads(exit_file.read_text())
        if exit_info.get('exit_code')!=0 or exit_info.get('name')!=directory.name:raise ValueError('strong fit process did not exit successfully '+name)
    if result.get('method')!=name or result.get('status') not in ('completed','EVALUATION_COMPLETE') or result.get('smoke') is not False:raise ValueError('result identity, status or science scope mismatch '+name)
    cohort=result.get('cohort_id',result.get('evaluation_cohort_id'))
    if cohort!=data['cohort_id'] or result.get('fold',result.get('held'))!=held:raise ValueError('result cohort/fold mismatch '+name)
    if fit_dir and (fit.get('status')!='FIT_COMPLETE_EVALUATION_PENDING' or fit.get('method')!=name or fit.get('held')!=held or fit.get('smoke') is not False):raise ValueError('frozen fit identity mismatch '+name)
    if fit_dir:
        compare_tree(result.get('tv_identity'),fit.get('tv_identity'),'frozen_TV_identity')
        if not result.get('tv_identity'):raise ValueError('missing frozen T/V identity '+name)
    else:
        for prefix,key in (('T','train_indices'),('V','inner_val_indices'),('E','evaluation_indices')):
            digest=hashlib.sha256(np.asarray(fold[key],dtype='<i8').tobytes()).hexdigest()
            if result.get(prefix+'_sha256')!=digest:raise ValueError('saved split identity mismatch '+name+' '+prefix)
    thresholds=result['thresholds'];compare_tree(thresholds,fit['thresholds'],'thresholds')
    val=read_prediction(directory/'V_predictions.npz',data,fold['inner_val_indices'],thresholds,held,'V')
    ev=read_prediction(directory/'E_predictions.npz',data,fold['evaluation_indices'],thresholds,held,'E')
    compare_tree(choose_thresholds(val['labels'],val['masks'],val['scores']),thresholds,'V_thresholds')
    v_metrics=evaluate(val['labels'],val['masks'],val['scores'],thresholds);e_metrics=evaluate(ev['labels'],ev['masks'],ev['scores'],thresholds)
    compare_tree(v_metrics,fit['V_metrics'],'V_metrics');compare_tree(e_metrics,result['E_metrics'],'E_metrics')
    return {'V':val,'E':ev,'V_metrics':v_metrics,'E_metrics':e_metrics,'thresholds':thresholds,
            'inputs':{str(p):sha(p) for p in (directory/'result.json',directory/'V_predictions.npz',directory/'E_predictions.npz',*([exit_file] if name in STRONG else []))},
            'fit_result':({str(fit_dir/'result.json'):sha(fit_dir/'result.json')} if fit_dir else {})}

def metric_rows(model,phase,metrics,thresholds):
    rows=[]
    for target in (*TARGETS,'macro'):
        for threshold in ('f1','spec95'):
            item=metrics['macro'][threshold] if target=='macro' else metrics['per_target'][target][threshold]
            value=None if target=='macro' else thresholds[TARGETS.index(target)][threshold]
            rows.append({'model':model,'phase':phase,'target':target,'threshold':threshold,'threshold_value':value,'status':item.get('status','MACRO'),
                         'n':item.get('n'),'n_positive':item.get('n_positive'),**{k:item.get(k) for k in METRICS}})
    return rows

def resampling_groups(records):
    if records.empty or records['patient_id_provenance'].isna().any() or records['patient_group'].isna().any():
        raise ValueError('missing resampling group provenance or identity')
    origins=set(records.patient_id_provenance.astype(str))
    groups=records.patient_group.astype(str).to_numpy()
    if np.any(np.char.strip(groups.astype(str))==''):
        raise ValueError('empty resampling group identity')
    if origins=={'manifest_patient_id'}:
        return groups,'patient_group'
    if origins=={'record_id_only'}:
        if len(np.unique(groups))!=len(groups):raise ValueError('record groups must be unique')
        return groups,'record_group'
    raise ValueError('unknown or mixed resampling group provenance')

def run(data_root,held,strong,old,fit_dirs,out,smoke):
    start=time.time();data=load_data(data_root);fold=load_fold(data,held)
    if data['admission_grade']!='SCIENCE_READY':raise ValueError('unadmitted cohort')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    models={};metrics=[]
    for name,d in {**strong,**old}.items():
        m=read_model(name,d,fit_dirs.get(name),data,fold,held);models[name]=m
        for phase in ('V','E'):metrics.extend(metric_rows(name,phase,m[phase+'_metrics'],m['thresholds']))
        print(json.dumps({'event':'model_readback_pass','model':name}),flush=True)
    groups,unit=resampling_groups(data['records'].iloc[fold['evaluation_indices']])
    rows=[];results={}
    for s in STRONG:
        for o in OLD:
            pair=s+'-minus-'+o;z=paired_bootstrap(models[s]['E'],models[o]['E'],groups,unit,seed=42,valid_replicates=20 if smoke else 2000,max_draws=20000);results[pair]=z
            for row in z['targets']:
                item={'fold':held,'candidate':s,'baseline':o,'target':row['target'],'unit':unit,'status':row['status'],'valid_draws':row['valid_draws'],'invalid_draws':row['invalid_draws']}
                for name in ('delta_auroc','delta_ap'):
                    value=row.get(name);item[name]=value['estimate'] if isinstance(value,dict) else None
                    ci=value.get('ci95') if isinstance(value,dict) else None;item[name+'_ci_low']=ci[0] if ci else None;item[name+'_ci_high']=ci[1] if ci else None
                rows.append(item)
            print(json.dumps({'event':'pair_complete','pair':pair,'smoke':smoke}),flush=True)
    def write_csv(path,items):
        with path.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    write_csv(out/'metrics.csv',metrics);write_csv(out/'comparisons.csv',rows)
    (out/'paired.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    inputs={name:{**m['inputs'],**m['fit_result']} for name,m in models.items()}
    statuses={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})}
    status=('ENGINEERING_SMOKE_COMPLETE' if smoke else 'COMPLETED_PENDING_REVIEW') if set(statuses)=={'OK'} else 'PARTIAL_NOT_EVALUABLE'
    receipt={'status':status,'engineering_only':smoke,'fold':held,'cohort_id':data['cohort_id'],'pair_status_counts':statuses,
             'models':list(models),'pairs':len(results),'pair_target_rows':len(rows),'metric_rows':len(metrics),'resampling_unit':unit,
             'valid_bootstraps':20 if smoke else 2000,'max_draws':20000,'seed':42,'inputs_sha256':inputs,
             'data_provenance_sha256':sha(Path(data_root)/'provenance.json'),'source_sha256':sha(Path(__file__)),
             'outputs_sha256':{f:sha(out/f) for f in ('metrics.csv','comparisons.csv','paired.json')},'elapsed_seconds':time.time()-start}
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False));return receipt

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--fold',choices=('PTB-XL','Chapman-Ningbo','CPSC'),required=True)
    p.add_argument('--strong',action='append',default=[]);p.add_argument('--old',action='append',default=[]);p.add_argument('--fit',action='append',default=[])
    p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    strong=mapping(a.strong,STRONG);old=mapping(a.old,OLD);fits=mapping(a.fit,OLD) if a.fit else {}
    if (a.fold=='CPSC')!=bool(fits):raise ValueError('CPSC requires four frozen V fit result paths')
    result=run(a.data,a.fold,strong,old,fits,a.output,a.smoke)
    print(json.dumps(result),flush=True)
    if result['status'] not in ('COMPLETED_PENDING_REVIEW','ENGINEERING_SMOKE_COMPLETE'):
        raise SystemExit(1)
if __name__=='__main__':main()
