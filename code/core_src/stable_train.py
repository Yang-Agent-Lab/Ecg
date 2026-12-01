"""E4-A training: T-only transforms, V-only selection, E final evaluation."""
import hashlib
import json
import os
import random
import time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from stable_models import StableModel, masked_bce, STRUCTURES
from stable_evaluate import TARGETS, choose_thresholds, evaluate

S3 = (0, 6, 28)


def _extra_stats(x, train):
    fit = np.asarray(x[train], dtype=np.float64)
    finite = np.isfinite(fit); count = finite.sum(0)
    if np.any(count == 0): raise ValueError('no finite training values for feature')
    fill = np.where(finite, fit, 0).sum(0)/count
    clean = np.where(finite, fit, fill)
    mean = clean.mean(0); std = clean.std(0); std[std == 0] = 1
    return fill, mean, std


def _identity(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def _validate_input_identity(data):
    if tuple(data.get('target_order', ())) != TARGETS:
        raise ValueError('target_order must be PVC, PAC, AF, RBBB')
    allowed = {'EXPLORATORY_LEGACY':'column 28 log1p; legacy engineering only',
               'SCIENCE_READY':'column 28 log1p', 'SCIENCE_READY_TV_ONLY':'column 28 log1p'}
    expected = allowed.get(data.get('admission_grade'))
    if expected is None or data.get('geometry_transform') != expected:
        raise ValueError('missing or unrecognized column 28 log1p geometry_transform identity')
    raw, transformed = np.asarray(data['raw_geometry']), np.asarray(data['transformed_geometry'])
    if raw.ndim != 2 or raw.shape[1] != 29 or transformed.shape != raw.shape:
        raise ValueError('raw and transformed geometry must be matching N x 29')
    d = raw[:,28]; actual = transformed[:,28]
    if np.isinf(d).any() or np.isinf(actual).any() or np.any(d[np.isfinite(d)] < 0):
        raise ValueError('invalid raw or transformed dispersion')
    if not np.allclose(actual, np.log1p(d), rtol=1e-10, atol=1e-12, equal_nan=True):
        raise ValueError('column 28 does not match frozen log1p(d)')


def tv_identity(data, train_indices, val_indices):
    """Content hashes over T/V by stable record key; independent of E rows."""
    provenance = data['provenance']
    required_meta = ('processed_units', 'processed_lead_order', 'label_rule_version')
    if any(not provenance.get(k) for k in required_meta): raise ValueError('missing T/V physical or label identity')
    if provenance['processed_units'] != 'mV' or provenance['processed_lead_order'] != ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']:
        raise ValueError('T/V physical unit or lead order mismatch')
    feature_version = data.get('feature_version')
    if not isinstance(feature_version, str) or feature_version in ('','unknown'):
        raise ValueError('missing frozen feature_version')
    records = data['records']
    required_records = ('source','record_id','patient_id','patient_group','patient_id_provenance','cache_key',
                        'raw_fs_hz','raw_sample_count','valid_length_source','raw_units_json','raw_lead_order_json',
                        'unit_conversion_provenance','header_sha256','source_identity_evidence','label_provenance')
    if any(k not in records.columns for k in required_records): raise ValueError('missing T/V record identity fields')
    tv_keys = [str(records.iloc[int(i)]['cache_key']) for i in np.concatenate((train_indices,val_indices))]
    if len(set(tv_keys)) != len(tv_keys): raise ValueError('duplicate T/V record key')
    metadata = {k:provenance[k] for k in required_meta}
    metadata.update(feature_version=feature_version, geometry_transform=data['geometry_transform'], target_order=list(TARGETS))
    hashes = {k:hashlib.sha256() for k in ('records','signals','labels','features','split')}
    for split, indices in (('T',train_indices),('V',val_indices)):
        selected = sorted((str(records.iloc[int(i)]['cache_key']), int(i)) for i in indices)
        if len({k for k,_ in selected}) != len(selected): raise ValueError('duplicate T/V record key')
        for key, i in selected:
            row = records.iloc[i]
            ident = {field:str(row[field]) for field in required_records}
            if any(value.strip().lower() in ('','nan','none','unknown') for value in ident.values()):
                raise ValueError('missing T/V record identity')
            prefix = (split+'\0'+key+'\0').encode()
            hashes['split'].update(prefix)
            hashes['records'].update(prefix + json.dumps(ident,sort_keys=True,separators=(',',':')).encode())
            for category, fields in (('signals',('signals','valid_samples')),('labels',('labels','masks')),
                                     ('features',('rr','morphology','window_masks','raw_geometry','transformed_geometry'))):
                hashes[category].update(prefix)
                for field in fields:
                    value=np.ascontiguousarray(data[field][i])
                    hashes[category].update((field+'\0'+value.dtype.str+'\0'+str(value.shape)+'\0').encode())
                    hashes[category].update(value.tobytes())
    return {'metadata':metadata, 'counts':{'T':len(train_indices),'V':len(val_indices)},
            'sha256':{k:h.hexdigest() for k,h in hashes.items()}}


def train_stable_task(method, data_path, held, output_dir, device, *, smoke=False, fit_only=False,
                      epochs=40, patience=8, batch_size=128, seed=42, lr=.001, weight_decay=.01):
    started = time.perf_counter()
    import stable_protocol
    from stable_protocol import load_data, load_fold
    if method not in STRUCTURES or held not in ('PTB-XL', 'Chapman-Ningbo', 'CPSC'): raise ValueError('unapproved task')
    if not smoke and (epochs, patience, batch_size, seed, lr, weight_decay) != (40,8,128,42,.001,.01):
        raise ValueError('formal configuration is fixed')
    if fit_only:
        if held != 'CPSC': raise ValueError('fit-only is authorized only for held=CPSC')
        loader = getattr(stable_protocol, 'load_training_data', None)
        if loader is None: raise ValueError('load_training_data interface is not available')
        data = loader(data_path, held)
        if data['admission_grade'] != 'SCIENCE_READY_TV_ONLY': raise ValueError('fit-only requires SCIENCE_READY_TV_ONLY')
    else:
        data = load_data(data_path, allow_legacy=True) if smoke else load_data(data_path)
        if data['admission_grade'] != 'SCIENCE_READY' and not (smoke and data['admission_grade'] == 'EXPLORATORY_LEGACY'):
            raise ValueError('science admission required; legacy is allowed only for explicit engineering smoke')
    _validate_input_identity(data)
    fold = data['fold'] if fit_only else load_fold(data, held)
    tr, va, ev = (np.asarray(fold[k], dtype=int) for k in ('train_indices', 'inner_val_indices', 'evaluation_indices'))
    n = len(data['records'])
    all_indices = np.concatenate((tr, va, ev))
    if not len(tr) or not len(va) or (not fit_only and not len(ev)) or (fit_only and len(ev)) or len(np.unique(all_indices)) != len(all_indices) or np.any(all_indices < 0) or np.any(all_indices >= n):
        raise ValueError('invalid or overlapping T/V/E indices')
    records = data['records']; sources = np.asarray(records['source']); groups = np.asarray(records['patient_group'].astype(str))
    if fit_only and (set(sources) != {'PTB-XL','Chapman-Ningbo'} or fold.get('pending_source') != 'CPSC' or fold.get('evaluation_status') != 'PENDING_DATA'):
        raise ValueError('fit-only requires exactly PTB-XL and Chapman-Ningbo, CPSC pending')
    if fit_only and (len(all_indices) != n or set(sources[tr]) != set(sources) or set(sources[va]) != set(sources)):
        raise ValueError('fit-only requires exhaustive T/V and both sources in each')
    if fit_only:
        expected_tr, expected_va = stable_protocol.build_tv_indices(records, held, seed)
        if not np.array_equal(tr, expected_tr) or not np.array_equal(va, expected_va):
            raise ValueError('fit-only T/V must match fixed seed42 source-group split')
    if not np.all(sources[ev] == held) or np.any(sources[tr] == held) or np.any(sources[va] == held): raise ValueError('invalid held-source split')
    group_ids = np.char.add(np.char.add(sources.astype(str), ':'), groups.astype(str))
    if set(group_ids[tr]) & set(group_ids[va]) or set(group_ids[tr]) & set(group_ids[ev]) or set(group_ids[va]) & set(group_ids[ev]):
        raise ValueError('patient/record group crosses split')
    fit_identity = tv_identity(data,tr,va) if fit_only else None
    labels, masks = data['labels'], data['masks']
    if labels.shape != (n,4) or masks.shape != (n,4): raise ValueError('expected four label and mask columns')
    # Only T/V labels are inspected before the model and thresholds are frozen.
    vm = np.asarray(masks[va,0], dtype=bool); vy = np.asarray(labels[va,0])[vm]
    if len(np.unique(vy)) != 2: raise ValueError('V PVC lacks positive or negative support')
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if str(device).startswith('cuda'): torch.cuda.manual_seed_all(seed)
    total = np.zeros(12); squares = np.zeros(12); count = 0
    for offset in range(0, len(tr), batch_size):
        ix = tr[offset:offset+batch_size]
        x = np.asarray(data['signals'][ix], dtype=np.float64)
        valid = np.asarray(data['valid_samples'][ix], dtype=bool)[:,None,:]
        if not np.isfinite(x[np.broadcast_to(valid, x.shape)]).all(): raise ValueError('nonfinite valid training signal')
        x = np.where(valid, x, 0.)
        total += x.sum((0,2)); squares += (x*x).sum((0,2)); count += int(valid.sum())
    if not count: raise ValueError('no valid training samples')
    signal_mean = total/count; signal_std = np.sqrt(np.maximum(squares/count-signal_mean**2,0))+1e-6
    extras = np.asarray(data['rr'])
    if extras.shape != (n,7): raise ValueError('RR must be N x 7')
    if method in ('F01','F11'):
        geometry = data['transformed_geometry']
        if geometry.shape != (n,29): raise ValueError('transformed geometry must be N x 29')
        extras = np.concatenate((extras, np.asarray(geometry)[:,S3]), axis=1)
    fill, center, scale = _extra_stats(extras,tr)
    model = StableModel(method).to(device)
    encoder_sha = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.encoder.parameters())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    mean = torch.tensor(signal_mean,dtype=torch.float32,device=device)[None,:,None]
    std = torch.tensor(signal_std,dtype=torch.float32,device=device)[None,:,None]
    def batch(ix):
        valid = np.asarray(data['valid_samples'][ix], dtype=bool)
        x = np.array(data['signals'][ix],dtype=np.float32,copy=True)
        if not np.isfinite(x[np.broadcast_to(valid[:,None,:], x.shape)]).all(): raise ValueError('nonfinite valid signal')
        x = torch.as_tensor(x,device=device)
        z = np.asarray(extras[ix],dtype=np.float64)
        z = torch.tensor((np.where(np.isfinite(z),z,fill)-center)/scale,dtype=torch.float32,device=device)
        d = {'x':(x-mean)/std,'valid_samples':torch.as_tensor(valid,device=device),
             'window_masks':torch.as_tensor(np.array(data['window_masks'][ix],copy=True),device=device),'rr':z[:,:7]}
        if method in ('F01','F11'): d['marker'] = z[:,7:]
        return d
    def predict(ix):
        model.eval(); parts=[]
        with torch.no_grad():
            for offset in range(0,len(ix),batch_size): parts.append(torch.sigmoid(model(batch(ix[offset:offset+batch_size]))).cpu().numpy())
        pred=np.concatenate(parts)
        if not np.isfinite(pred).all(): raise ValueError('nonfinite prediction')
        return pred
    setup_seconds=time.perf_counter()-started
    best=-float('inf'); stale=0; curve=[]; fit_seconds=0.; val_seconds=0.
    print(json.dumps({'event':'train_start','method':method,'fold':held,'fit':len(tr),'val':len(va),'grade':data['admission_grade'],'smoke':smoke}),flush=True)
    for epoch in range(epochs):
        model.train(); order=rng.permutation(tr); losses=[]; t=time.perf_counter()
        for offset in range(0,len(tr),batch_size):
            ix=order[offset:offset+batch_size]
            y=torch.as_tensor(np.array(labels[ix],dtype=np.float32,copy=True),device=device)
            m=torch.as_tensor(np.array(masks[ix],dtype=np.float32,copy=True),device=device)
            loss=masked_bce(model(batch(ix)),y,m)
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise ValueError('nonfinite gradient')
            optimizer.step(); losses.append(float(loss.detach().cpu()))
        fit_seconds += time.perf_counter()-t; t=time.perf_counter(); val_scores=predict(va)
        auc=float(roc_auc_score(vy,val_scores[vm,0])); val_seconds+=time.perf_counter()-t
        curve.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'V_PVC_AUROC':auc})
        if auc > best:
            best=auc; stale=0
            torch.save({'model_state':model.state_dict(),'method':method,'signal_mean':signal_mean,'signal_std':signal_std,
                        'extra_fill':fill,'extra_mean':center,'extra_std':scale,'epoch':epoch+1,'encoder_initial_sha256':encoder_sha},out/'best.pt')
        else: stale+=1
        print(json.dumps({'event':'epoch_end','method':method,'fold':held,'epoch':epoch+1,'loss':curve[-1]['loss'],'lr':float(optimizer.param_groups[0]['lr']),'V_PVC_AUROC':auc,'best':best,'stale':stale,'elapsed':time.perf_counter()-started}),flush=True)
        if stale >= patience: break
    checkpoint=torch.load(out/'best.pt',map_location=device,weights_only=False); model.load_state_dict(checkpoint['model_state'])
    t=time.perf_counter(); val_scores=predict(va); final_val_seconds=time.perf_counter()-t
    thresholds=choose_thresholds(np.asarray(labels[va]),np.asarray(masks[va]),val_scores)
    if fit_only:
        source_sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [Path(__file__),Path(__file__).with_name('stable_models.py'),Path(__file__).with_name('stable_evaluate.py'),Path(__file__).with_name('explore_models.py'),Path(stable_protocol.__file__)]}
        checkpoint['fit_contract']={'mode':'fit_only','held':'CPSC','method':method,'tv_identity':fit_identity,
                                    'thresholds':thresholds,'source_sha256':source_sha,'cohort_id_at_fit':data['cohort_id']}
        torch.save(checkpoint,out/'best.pt')
        checkpoint_sha=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest()
        np.savez_compressed(out/'V_predictions.npz',indices=va,record_keys=np.asarray(records.iloc[va]['cache_key'].astype(str),dtype=str),
                            labels=np.asarray(labels[va]),masks=np.asarray(masks[va]),scores=val_scores,
                            thresholds_f1=np.asarray([t['f1'] if t['f1'] is not None else np.nan for t in thresholds]),
                            thresholds_spec95=np.asarray([t['spec95'] if t['spec95'] is not None else np.nan for t in thresholds]),
                            patient_group=groups[va].astype(str),target_order=np.asarray(TARGETS))
        result={'status':'FIT_COMPLETE_EVALUATION_PENDING','method':method,'held':'CPSC','fit_only':True,
                'smoke':smoke,'admission_grade':data['admission_grade'],'science_evaluation':False,
                'E_metrics':None,'E_pairs':None,'E_na_reason':'CPSC_INPUT_PENDING',
                'cohort_id_at_fit':data['cohort_id'],'data_root':str(Path(data_path).resolve()),
                'input_provenance':data['provenance'],'tv_identity':fit_identity,'checkpoint_sha256':checkpoint_sha,
                'source_sha256':source_sha,'encoder_initial_sha256':encoder_sha,'best_epoch':checkpoint['epoch'],
                'V_PVC_AUROC':best,'thresholds':thresholds,'curve':curve,
                'V_metrics':evaluate(np.asarray(labels[va]),np.asarray(masks[va]),val_scores,thresholds),
                'parameters':sum(p.numel() for p in model.parameters()),'head_parameters':sum(p.numel() for p in model.head.parameters()),
                'optimizer':{'name':'AdamW','lr':lr,'weight_decay':weight_decay,'schedule':'constant','batch_size':batch_size,'epochs':epochs,'patience':patience,'seed':seed},
                'setup_seconds':setup_seconds,'fit_seconds':fit_seconds,'validation_seconds':val_seconds,
                'final_validation_inference_seconds':final_val_seconds,'wall_seconds':time.perf_counter()-started}
        (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print(json.dumps({'event':'complete','method':method,'fold':held,'status':result['status'],'path':str(out/'result.json')}),flush=True)
        return result
    # E labels/masks are not indexed before this point.
    t=time.perf_counter(); eval_scores=predict(ev); eval_inference_seconds=time.perf_counter()-t
    for name,ix,pred in (('V',va,val_scores),('E',ev,eval_scores)):
        yy=np.asarray(labels[ix]); mm=np.asarray(masks[ix])
        np.savez_compressed(out/f'{name}_predictions.npz',indices=ix,record_keys=np.asarray(records.iloc[ix]['cache_key'].astype(str),dtype=str),labels=yy,masks=mm,scores=pred,
                            thresholds_f1=np.asarray([t['f1'] if t['f1'] is not None else np.nan for t in thresholds]),
                            thresholds_spec95=np.asarray([t['spec95'] if t['spec95'] is not None else np.nan for t in thresholds]),
                            patient_group=groups[ix].astype(str),target_order=np.asarray(TARGETS))
    source_sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path(__file__),Path(__file__).with_name('stable_models.py'),Path(__file__).with_name('stable_evaluate.py'),Path(stable_protocol.__file__)]}
    result={'status':'completed','method':method,'fold':held,'cohort_id':data['cohort_id'],'admission_grade':data['admission_grade'],
            'smoke':smoke,'science_result':not smoke,'target_order':list(TARGETS),'S3_columns':list(S3) if method in ('F01','F11') else [],
            'source_sha256':source_sha,'data_root':str(Path(data_path).resolve()),'cache_policy':'no learned feature cache',
            'feature_version':data.get('feature_version','unknown'),
            'geometry_transform':data.get('geometry_transform','unknown'),
            'input_leads':data['provenance'].get('lead_order','unknown'),
            'selected_edge_nodes':['I','II','V6'] if method in ('F01','F11') else [],
            'selected_edges':['I-II','I-V6'] if method in ('F01','F11') else [],
            'global_features':['beat_cov_airm_dispersion_log1p'] if method in ('F01','F11') else [],
            'required_leads_for_all_features':'12 ECG leads; order from input provenance',
            'T_sha256':_identity(tr),'V_sha256':_identity(va),'E_sha256':_identity(ev),'encoder_initial_sha256':encoder_sha,
            'parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'head_parameters':sum(p.numel() for p in model.head.parameters()),'best_epoch':checkpoint['epoch'],'V_PVC_AUROC':best,
            'thresholds':thresholds,'curve':curve,'V_metrics':evaluate(np.asarray(labels[va]),np.asarray(masks[va]),val_scores,thresholds),
            'E_metrics':evaluate(np.asarray(labels[ev]),np.asarray(masks[ev]),eval_scores,thresholds),
            'optimizer':{'name':'AdamW','lr':lr,'weight_decay':weight_decay,'schedule':'constant','batch_size':batch_size,'epochs':epochs,'patience':patience,'seed':seed},
            'setup_seconds':setup_seconds,'fit_seconds':fit_seconds,'validation_seconds':val_seconds,
            'final_validation_inference_seconds':final_val_seconds,'evaluation_inference_seconds':eval_inference_seconds,
            'wall_seconds':time.perf_counter()-started,'method_specific_cold_seconds':'unknown',
            'provenance':data['provenance']}
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda x: x.item() if hasattr(x,'item') else str(x)))
    print(json.dumps({'event':'complete','method':method,'fold':held,'path':str(out/'result.json')}),flush=True)
    return result


def main():
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--method',required=True); parser.add_argument('--data',required=True)
    parser.add_argument('--fold',required=True); parser.add_argument('--output',required=True); parser.add_argument('--device',required=True)
    parser.add_argument('--fit-only',action='store_true'); parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--epochs',type=int,default=40); parser.add_argument('--batch-size',type=int,default=128)
    args=parser.parse_args()
    train_stable_task(args.method,args.data,args.fold,args.output,args.device,fit_only=args.fit_only,
                      smoke=args.smoke,epochs=args.epochs,batch_size=args.batch_size)


if __name__ == '__main__': main()
