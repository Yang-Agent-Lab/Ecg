"""Run one authorized fold and automatically recompute its comparisons."""
import argparse
import contextlib
import csv
import json
import subprocess
import sys
import traceback
from pathlib import Path
import numpy as np
from stable_evaluate import PAIRS, TARGETS, evaluate, paired_bootstrap
from stable_train import train_stable_task

METHODS = ('F00','F10','F01','F11')


def run_fit_only_fold(data_path, held, output_root, *, science_authorized=False, smoke=False,
                      epochs=40, batch_size=128, smoke_device=None):
    if held != 'CPSC': raise ValueError('fit-only is limited to held=CPSC')
    if not smoke and not science_authorized: raise ValueError('explicit science authorization required')
    if not smoke and (epochs != 40 or batch_size != 128): raise ValueError('formal configuration is fixed')
    if not smoke and smoke_device is not None: raise ValueError('formal devices are fixed to cuda:0..3')
    from stable_protocol import load_training_data, build_tv_indices
    data=load_training_data(data_path,held)
    if data['admission_grade'] != 'SCIENCE_READY_TV_ONLY': raise ValueError('fit-only requires SCIENCE_READY_TV_ONLY')
    fold=data['fold']
    if set(data['records']['source']) != {'PTB-XL','Chapman-Ningbo'} or len(fold['evaluation_indices']) or fold.get('pending_source') != 'CPSC' or fold.get('evaluation_status') != 'PENDING_DATA':
        raise ValueError('fit-only requires PTB/CN T/V with CPSC pending and no E')
    expected_tr,expected_va=build_tv_indices(data['records'],held,42)
    if not np.array_equal(fold['train_indices'],expected_tr) or not np.array_equal(fold['inner_val_indices'],expected_va):
        raise ValueError('fit-only T/V must match fixed seed42 source-group split')
    output=Path(output_root); output.mkdir(parents=True,exist_ok=False)
    processes=[]; outcomes=[]
    for index,method in enumerate(METHODS):
        device = smoke_device if smoke and smoke_device else f'cuda:{index}'
        cmd=[sys.executable,str(Path(__file__).with_name('stable_train.py')),'--method',method,
             '--data',str(data_path),'--fold',held,'--output',str(output/method),'--device',device,'--fit-only']
        if smoke: cmd += ['--smoke','--epochs',str(epochs),'--batch-size',str(batch_size)]
        log=(output/f'{method}.log').open('w')
        try:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            processes.append((method,device,cmd,proc,log))
        except Exception as exc:
            log.close(); state={'method':method,'device':device,'exit_code':None,'status':'failed','error':repr(exc)}
            (output/f'{method}.exit.json').write_text(json.dumps(state,indent=2))
            outcomes.append(state)
    for method,device,cmd,proc,log in processes:
        code=proc.wait(); log.close(); result_path=output/method/'result.json'
        result=json.loads(result_path.read_text()) if result_path.exists() else {}
        status=result.get('status') if code == 0 else 'failed'
        state={'method':method,'device':device,'command':cmd,'exit_code':code,'status':status}
        (output/f'{method}.exit.json').write_text(json.dumps(state,indent=2))
        outcomes.append(state)
        print(json.dumps({'event':'fit_exit','method':method,'status':status,'exit_code':code}),flush=True)
    complete=len(outcomes)==4 and all(x['status']=='FIT_COMPLETE_EVALUATION_PENDING' for x in outcomes)
    summary={'status':'FIT_COMPLETE_EVALUATION_PENDING' if complete else 'partial', 'fit_only':True,'held':'CPSC',
             'admission_grade':data['admission_grade'],'smoke':smoke,'E_metrics':None,'E_pairs':None,
             'E_na_reason':'CPSC_INPUT_PENDING','tasks':outcomes}
    (output/'fold_result.json').write_text(json.dumps(summary,indent=2))
    return summary


def _read_predictions(path):
    with np.load(path, allow_pickle=False) as f:
        return {key:np.array(f[key]) for key in f.files}


def _metric_rows(held, method, recalculated, thresholds):
    rows=[]
    for target in TARGETS:
        for threshold in ('f1','spec95'):
            metrics=recalculated['per_target'][target][threshold]
            rows.append({'fold':held,'method':method,'target':target,'threshold_rule':threshold,
                         'threshold':thresholds[TARGETS.index(target)][threshold],**metrics})
    for threshold in ('f1','spec95'):
        macro=recalculated['macro'][threshold]
        rows.append({'fold':held,'method':method,'target':'MACRO_4','threshold_rule':threshold,
                     'status':'OK' if all(v is not None for v in macro.values()) else 'PARTIAL',**macro})
    return rows


def _write_model_results(path, rows):
    cols=['fold','method','target','threshold_rule','threshold','threshold_status','threshold_reason','status','n','n_positive','prevalence','auroc','ap','f1','f1_na_reason','sensitivity','sensitivity_na_reason','specificity','specificity_na_reason','ppv','ppv_na_reason','brier']
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)


def run_fold(data_path, held, output_root, device, *, science_authorized=False, smoke=False,
             epochs=40, batch_size=128):
    from stable_protocol import load_data, load_fold
    data=load_data(data_path, allow_legacy=True) if smoke else load_data(data_path)
    if not smoke and (not science_authorized or data['admission_grade'] != 'SCIENCE_READY'):
        raise ValueError('formal execution needs explicit science authorization and SCIENCE_READY')
    if smoke and data['admission_grade'] not in ('EXPLORATORY_LEGACY','SCIENCE_READY'):
        raise ValueError('invalid smoke admission grade')
    if not smoke and held not in ('PTB-XL','Chapman-Ningbo'):
        raise ValueError('formal continuation trains only the two remaining held sources')
    if not smoke and (epochs != 40 or batch_size != 128):
        raise ValueError('formal configuration is fixed')
    fold=load_fold(data,held); ev=np.asarray(fold['evaluation_indices'],dtype=int)
    records=data['records']; output=Path(output_root); output.mkdir(parents=True,exist_ok=False)
    failures=[]; processes=[]
    for index,method in enumerate(METHODS):
        worker_device = str(device) if smoke else f'cuda:{index}'
        cmd=[sys.executable,str(Path(__file__).with_name('stable_train.py')),'--method',method,
             '--data',str(data_path),'--fold',held,'--output',str(output/method),'--device',worker_device]
        if smoke: cmd+=['--smoke','--epochs',str(epochs),'--batch-size',str(batch_size)]
        log=(output/f'{method}.log').open('w')
        try:
            processes.append((method,worker_device,cmd,subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT),log))
        except Exception as exc:
            log.close(); state={'method':method,'status':'failed','exit_code':None,'device':worker_device,'error':repr(exc)}
            failures.append(state); (output/f'{method}.exit.json').write_text(json.dumps(state,indent=2))
    for method,worker_device,cmd,process,log in processes:
        code=process.wait(); log.close(); result_path=output/method/'result.json'
        try:
            result=json.loads(result_path.read_text()) if result_path.exists() else {}
            completed=code==0 and result.get('status')=='completed' and result.get('method')==method and result.get('fold')==held and result.get('smoke') is smoke
            state={'method':method,'status':'completed' if completed else 'failed','exit_code':code,'device':worker_device,'command':cmd}
        except Exception as exc:
            state={'method':method,'status':'failed','exit_code':code,'device':worker_device,'command':cmd,'error':repr(exc)}
        if state['status']!='completed': failures.append(state)
        (output/f'{method}.exit.json').write_text(json.dumps(state,indent=2))
        print(json.dumps({'event':'task_exit',**{k:v for k,v in state.items() if k != 'traceback'}}),flush=True)
    rows=[]; preds={}; encoder_identities=[]
    for method in METHODS:
        if any(x['method']==method for x in failures): continue
        original=json.loads((output/method/'result.json').read_text())
        encoder_identities.append(original['encoder_initial_sha256'])
        check_error=None; validation_thresholds=None
        for split,ix in (('V',np.asarray(fold['inner_val_indices'],dtype=int)),('E',ev)):
            p=_read_predictions(output/method/f'{split}_predictions.npz')
            if not np.array_equal(p['target_order'],np.asarray(TARGETS)) or not np.array_equal(p['indices'],ix) or not np.array_equal(p['labels'],np.asarray(data['labels'][ix]),equal_nan=True) or not np.array_equal(p['masks'],np.asarray(data['masks'][ix])):
                check_error=f'{split} predictions do not align with frozen data'; break
            thresholds=[{'f1':None if not np.isfinite(p['thresholds_f1'][i]) else float(p['thresholds_f1'][i]),
                         'spec95':None if not np.isfinite(p['thresholds_spec95'][i]) else float(p['thresholds_spec95'][i])} for i in range(4)]
            if thresholds != [{k:t[k] for k in ('f1','spec95')} for t in original['thresholds']]:
                check_error=f'{split} thresholds differ from saved threshold metadata'; break
            if split == 'V': validation_thresholds=thresholds
            elif thresholds != validation_thresholds:
                check_error='E thresholds do not match V thresholds'; break
            recalculated=evaluate(p['labels'],p['masks'],p['scores'],original['thresholds'])
            if recalculated != original[f'{split}_metrics']:
                check_error=f'saved {split} metrics differ from recomputation'; break
        if check_error:
            failures.append({'method':method,'status':'failed_recompute','error':check_error}); continue
        preds[method]=p
        rows.extend(_metric_rows(held,method,recalculated,thresholds))
    if len(encoder_identities)==4 and len(set(encoder_identities)) != 1:
        failures.append({'status':'failed','error':'four initial encoder identities differ'})
    _write_model_results(output/'model_results.csv', rows)
    comparisons=[]
    for a,b in PAIRS:
        if a not in preds or b not in preds:
            comparisons.append({'pair':f'{a}-{b}','status':'NOT_EVALUABLE_MISSING_TASK'}); continue
        groups=np.asarray(records['patient_group'].iloc[ev].astype(str))
        provenance=np.asarray(records['patient_id_provenance'].iloc[ev].astype(str))
        if any(g.lower() in ('', 'nan', 'none', 'unknown') for g in groups):
            failures.append({'pair':f'{a}-{b}','status':'failed','error':'missing group identity'}); continue
        if held == 'PTB-XL' and not np.all(provenance == 'manifest_patient_id'):
            failures.append({'pair':f'{a}-{b}','status':'failed','error':'PTB-XL patient provenance unavailable'}); continue
        if held == 'PTB-XL':
            patient_ids=np.asarray(records['patient_id'].iloc[ev].astype(str))
            if any(g != held+':'+patient or patient.lower() in ('','nan','none','unknown') for g,patient in zip(groups,patient_ids)):
                failures.append({'pair':f'{a}-{b}','status':'failed','error':'PTB-XL group and patient identity mismatch'}); continue
        if np.all(provenance == 'manifest_patient_id'): unit='patient_group'
        elif np.all(provenance == 'record_id_only'):
            if len(set(groups)) != len(groups):
                failures.append({'pair':f'{a}-{b}','status':'failed','error':'record group IDs must be unique'}); continue
            unit='record_group'
        else:
            failures.append({'pair':f'{a}-{b}','status':'failed','error':'unknown or mixed group provenance'}); continue
        try:
            compare=paired_bootstrap(preds[a],preds[b],groups,unit,
                                     valid_replicates=20 if smoke else 2000,
                                     max_draws=200 if smoke else 20000)
            compare.update({'candidate':a,'baseline':b,'fold':held,'cohort_id':data['cohort_id'],
                            'group_provenance':sorted(set(provenance))})
            (output/f'{a}-minus-{b}.json').write_text(json.dumps(compare,indent=2,allow_nan=False))
            comparisons.append({'pair':f'{a}-{b}','status':'completed' if all(x['status']=='OK' for x in compare['targets']) else 'partial'})
        except Exception as exc:
            failures.append({'pair':f'{a}-{b}','status':'failed','error':repr(exc)})
            comparisons.append({'pair':f'{a}-{b}','status':'failed'})
        print(json.dumps({'event':'pair_complete','fold':held,'pair':f'{a}-{b}','status':comparisons[-1]['status']}),flush=True)
    status='completed' if not failures and len(comparisons)==4 and all(x['status']=='completed' for x in comparisons) else 'partial'
    summary={'status':status,'fold':held,'smoke':smoke,'admission_grade':data['admission_grade'],
             'science_result':not smoke,'failures':failures,'comparisons':comparisons,'model_rows':len(rows)}
    (output/'fold_result.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    return summary


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--fold',required=True)
    p.add_argument('--output',required=True); p.add_argument('--device',required=True)
    p.add_argument('--science-authorized',action='store_true'); p.add_argument('--smoke',action='store_true')
    p.add_argument('--fit-only',action='store_true')
    p.add_argument('--epochs',type=int,default=40); p.add_argument('--batch-size',type=int,default=128)
    args=p.parse_args()
    if args.fit_only:
        result=run_fit_only_fold(args.data,args.fold,args.output,science_authorized=args.science_authorized,smoke=args.smoke,epochs=args.epochs,batch_size=args.batch_size)
        expected='FIT_COMPLETE_EVALUATION_PENDING'
    else:
        result=run_fold(args.data,args.fold,args.output,args.device,science_authorized=args.science_authorized,smoke=args.smoke,epochs=args.epochs,batch_size=args.batch_size)
        expected='completed'
    if result['status'] != expected: raise SystemExit(1)


if __name__ == '__main__': main()
