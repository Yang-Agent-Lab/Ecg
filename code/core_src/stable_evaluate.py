"""Validation thresholds, development evaluation and paired bootstrap."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

TARGETS = ('PVC', 'PAC', 'AF', 'RBBB')
PAIRS = (('F10', 'F00'), ('F01', 'F00'), ('F11', 'F10'), ('F11', 'F01'))


def choose_thresholds(labels, masks, scores):
    labels, masks, scores = map(np.asarray, (labels, masks, scores))
    if labels.shape != scores.shape or masks.shape != scores.shape or scores.ndim != 2 or scores.shape[1] != 4:
        raise ValueError('threshold input must have matching N x 4 arrays')
    if not np.isin(masks, (0,1)).all(): raise ValueError('masks must be binary')
    result = []
    for c in range(4):
        keep = masks[:, c].astype(bool); y, p = labels[keep, c], np.asarray(scores[keep, c], dtype=np.float64)
        if not np.isfinite(p).all() or not np.isin(y, (0, 1)).all(): raise ValueError('invalid threshold inputs')
        if len(np.unique(y)) != 2:
            reason = 'V_NO_OBSERVED_LABELS' if not len(y) else ('V_NO_POSITIVES' if not np.any(y == 1) else 'V_NO_NEGATIVES')
            result.append({'f1': None, 'spec95': None, 'status': 'NOT_EVALUABLE_SUPPORT',
                           'threshold_status': {'f1':'NOT_EVALUABLE_SUPPORT', 'spec95':'NOT_EVALUABLE_SUPPORT'},
                           'threshold_reason': {'f1':reason, 'spec95':reason}}); continue
        candidates = np.append(np.unique(p).astype(np.float64), np.nextafter(float(np.max(p)), np.inf))
        metrics = []
        for threshold in candidates:
            pred = p >= threshold
            tp = int(np.sum(pred & (y == 1))); fp = int(np.sum(pred & (y == 0)))
            fn = int(np.sum(~pred & (y == 1))); tn = int(np.sum(~pred & (y == 0)))
            f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
            metrics.append((float(threshold), f1, tp/(tp+fn), tn/(tn+fp)))
        f1 = max(metrics, key=lambda v: (v[1], v[0]))
        spec = max((v for v in metrics if v[3] >= .95), key=lambda v: (v[2], v[3], v[0]))
        result.append({'f1': f1[0], 'spec95': spec[0], 'status': 'OK',
                       'threshold_status': {'f1':'OK', 'spec95':'OK'},
                       'threshold_reason': {'f1':None, 'spec95':None}})
    return result


def score_metrics(y, p, threshold, threshold_status=None, threshold_reason=None):
    y, p = np.asarray(y), np.asarray(p, dtype=np.float64)
    if threshold is None:
        threshold_status = threshold_status or 'NOT_EVALUABLE_THRESHOLD'
        threshold_reason = threshold_reason or 'THRESHOLD_NOT_PROVIDED'
    else:
        threshold_status = threshold_status or 'OK'
        if threshold_status != 'OK' or threshold_reason is not None: raise ValueError('threshold metadata conflicts with threshold')
    if not len(y):
        return {'status': 'NOT_EVALUABLE_NO_LABELS', 'threshold_status': threshold_status,
                'threshold_reason': threshold_reason, 'f1':None, 'sensitivity':None, 'specificity':None, 'ppv':None,
                'f1_na_reason':'E_NO_OBSERVED_LABELS', 'sensitivity_na_reason':'E_NO_OBSERVED_LABELS',
                'specificity_na_reason':'E_NO_OBSERVED_LABELS', 'ppv_na_reason':'E_NO_OBSERVED_LABELS'}
    if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all(): raise ValueError('invalid observed label or score')
    pred = p >= threshold if threshold is not None else None
    pos = int(y.sum()); neg = len(y)-pos
    metrics = {'status':'OK' if pos and neg else 'NOT_EVALUABLE_SUPPORT', 'threshold_status':threshold_status,
               'threshold_reason':threshold_reason, 'n':len(y), 'n_positive':pos,
               'prevalence':float(np.mean(y)), 'auroc':float(roc_auc_score(y,p)) if pos and neg else None,
               'ap':float(average_precision_score(y,p)) if pos else None,
               'brier':float(np.mean((p-y)**2))}
    if pred is None:
        metrics.update(f1=None, sensitivity=None, specificity=None, ppv=None,
                       f1_na_reason=threshold_reason, sensitivity_na_reason=threshold_reason,
                       specificity_na_reason=threshold_reason, ppv_na_reason=threshold_reason)
    else:
        tp = int(np.sum(pred & (y == 1))); fp = int(np.sum(pred & (y == 0)))
        fn = pos-tp; tn = neg-fp
        metrics.update(f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                       sensitivity=tp/pos if pos else None, specificity=tn/neg if neg else None,
                       ppv=tp/(tp+fp) if tp+fp else None,
                       f1_na_reason=None if 2*tp+fp+fn else 'NO_POSITIVE_LABELS_OR_PREDICTIONS',
                       sensitivity_na_reason=None if pos else 'NO_POSITIVE_LABELS',
                       specificity_na_reason=None if neg else 'NO_NEGATIVE_LABELS',
                       ppv_na_reason=None if tp+fp else 'NO_POSITIVE_PREDICTIONS')
    edges = np.linspace(0,1,11); bins = []
    for i in range(10):
        sel = (p >= edges[i]) & ((p < edges[i+1]) if i < 9 else (p <= edges[i+1]))
        bins.append({'lower':float(edges[i]), 'upper':float(edges[i+1]), 'n':int(sel.sum()),
                     'mean_score':float(p[sel].mean()) if sel.any() else None,
                     'observed_rate':float(y[sel].mean()) if sel.any() else None})
    metrics['calibration_bins'] = bins
    return metrics


def evaluate(labels, masks, scores, thresholds):
    labels, masks, scores = map(np.asarray, (labels, masks, scores))
    if scores.ndim != 2 or scores.shape[1] != 4 or labels.shape != scores.shape or masks.shape != scores.shape or len(thresholds) != 4:
        raise ValueError('evaluation arrays must be matching N x 4')
    if not np.isin(masks, (0,1)).all(): raise ValueError('masks must be binary')
    per_target = {}
    for c, name in enumerate(TARGETS):
        keep = masks[:,c].astype(bool)
        per_target[name] = {k: score_metrics(labels[keep,c], scores[keep,c], thresholds[c][k],
                                             thresholds[c].get('threshold_status', {}).get(k),
                                             thresholds[c].get('threshold_reason', {}).get(k)) for k in ('f1', 'spec95')}
    macro = {}
    for threshold_type in ('f1', 'spec95'):
        macro[threshold_type] = {}
        for metric in ('auroc','ap','f1','sensitivity','specificity','ppv','brier'):
            v = [per_target[n][threshold_type].get(metric) for n in TARGETS]
            macro[threshold_type][metric] = float(np.mean(v)) if all(x is not None for x in v) else None
    return {'per_target':per_target, 'macro':macro}


def paired_bootstrap(a, b, groups, unit, seed=42, valid_replicates=2000, max_draws=20000):
    for key in ('indices', 'labels', 'masks'):
        if not np.array_equal(a[key], b[key], equal_nan=True): raise ValueError(f'paired {key} mismatch')
    scores_a, scores_b = np.asarray(a['scores']), np.asarray(b['scores'])
    labels, masks = np.asarray(a['labels']), np.asarray(a['masks'])
    if scores_a.shape != scores_b.shape or labels.shape != scores_a.shape or masks.shape != labels.shape or labels.ndim != 2 or labels.shape[1] not in (1,4):
        raise ValueError('paired prediction shapes mismatch')
    expected_order = np.asarray(TARGETS if labels.shape[1] == 4 else ('PVC',))
    if 'target_order' not in a or 'target_order' not in b or not np.array_equal(a['target_order'], expected_order) or not np.array_equal(b['target_order'], expected_order):
        raise ValueError('paired target order mismatch or missing')
    groups = np.asarray(groups)
    if len(groups) != len(labels) or len(groups) == 0: raise ValueError('missing group identity')
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(int(inverse.max())+1)]
    names = TARGETS if labels.shape[1] == 4 else ('PVC',)
    rng = np.random.default_rng(seed); results = []
    for col, name in enumerate(names):
        observed = masks[:,col].astype(bool); y = labels[observed,col]
        aa, bb = scores_a[observed,col], scores_b[observed,col]
        row = {'target':name, 'unit':unit, 'status':'OK', 'valid_draws':0, 'invalid_draws':0}
        if not np.isin(y, (0,1)).all() or not np.isfinite(aa).all() or not np.isfinite(bb).all(): raise ValueError('invalid paired inputs')
        if len(np.unique(y)) != 2:
            row.update(status='NOT_EVALUABLE_SUPPORT', delta_auroc=None, delta_ap=None); results.append(row); continue
        point = [float(roc_auc_score(y,aa)-roc_auc_score(y,bb)), float(average_precision_score(y,aa)-average_precision_score(y,bb))]
        values = []
        for _ in range(max_draws):
            idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
            idx = idx[observed[idx]]; yy = labels[idx,col]
            if len(np.unique(yy)) != 2:
                row['invalid_draws'] += 1; continue
            values.append((roc_auc_score(yy,scores_a[idx,col])-roc_auc_score(yy,scores_b[idx,col]),
                           average_precision_score(yy,scores_a[idx,col])-average_precision_score(yy,scores_b[idx,col])))
            if len(values) == valid_replicates: break
        row['valid_draws'] = len(values)
        if len(values) < valid_replicates: row['status'] = 'NOT_EVALUABLE_INSUFFICIENT_BOOTSTRAPS'
        for k, metric in enumerate(('delta_auroc','delta_ap')):
            row[metric] = {'estimate':point[k], 'percentage_points':100*point[k],
                           'ci95':np.percentile(np.asarray(values)[:,k], [2.5,97.5]).tolist() if len(values) == valid_replicates else None}
        results.append(row)
    return {'seed':seed, 'requested_valid_draws':valid_replicates, 'max_draws':max_draws, 'targets':results,
            'interpretation':'conditional on selected models; not a p value or correction for selection'}


def evaluate_only(fit_dir, data_path, output_dir, device, batch_size=128, *, smoke=False):
    """Apply a frozen CPSC fit to independently admitted three-source data."""
    import torch
    import stable_protocol
    from stable_models import StableModel
    from stable_train import tv_identity, _validate_input_identity
    fit_dir = Path(fit_dir)
    result = json.loads((fit_dir/'result.json').read_text())
    checkpoint_path = fit_dir/'best.pt'
    if result.get('status') != 'FIT_COMPLETE_EVALUATION_PENDING' or not result.get('fit_only') or result.get('held') != 'CPSC':
        raise ValueError('expected frozen CPSC fit-only result')
    if result.get('smoke') and not smoke:
        raise ValueError('engineering smoke checkpoint cannot be used for science evaluation')
    if not result.get('smoke') and smoke:
        raise ValueError('smoke evaluation requires an engineering smoke checkpoint')
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if digest != result.get('checkpoint_sha256'): raise ValueError('frozen checkpoint SHA mismatch')
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    contract = checkpoint.get('fit_contract', {})
    if contract.get('mode') != 'fit_only' or contract.get('held') != 'CPSC' or contract.get('method') != result.get('method'):
        raise ValueError('checkpoint fit identity mismatch')
    if contract.get('tv_identity') != result.get('tv_identity') or contract.get('thresholds') != result.get('thresholds'):
        raise ValueError('result and checkpoint fit contract disagree')
    for name in ('stable_models.py', 'explore_models.py'):
        path = Path(__file__).with_name(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != contract['source_sha256'].get(name):
            raise ValueError(f'frozen model source mismatch: {name}')
    data = stable_protocol.load_data(data_path)
    if data['admission_grade'] != 'SCIENCE_READY': raise ValueError('SCIENCE_READY three-source data required')
    _validate_input_identity(data)
    if set(data['records']['source']) != {'PTB-XL','Chapman-Ningbo','CPSC'}: raise ValueError('expected all three admitted sources')
    fold = stable_protocol.load_fold(data, 'CPSC')
    tr, va, ev = (np.asarray(fold[k], dtype=int) for k in ('train_indices','inner_val_indices','evaluation_indices'))
    joined=np.concatenate((tr,va,ev)); n=len(data['records'])
    if len(joined)!=n or len(np.unique(joined))!=n or np.any(joined<0) or np.any(joined>=n):
        raise ValueError('T/V/E partition is not exhaustive and disjoint')
    if not len(ev) or not np.all(np.asarray(data['records']['source'])[ev] == 'CPSC'):
        raise ValueError('CPSC evaluation data unavailable')
    groups=np.asarray(data['records']['patient_group'].astype(str))
    if set(groups[tr]) & set(groups[va]) or set(groups[tr]) & set(groups[ev]) or set(groups[va]) & set(groups[ev]):
        raise ValueError('T/V/E group overlap')
    if tv_identity(data,tr,va) != contract['tv_identity']: raise ValueError('frozen T/V record, signal, label, feature, split or schema identity mismatch')
    model = StableModel(contract['method']).to(device); model.load_state_dict(checkpoint['model_state']); model.eval()
    mean = torch.tensor(checkpoint['signal_mean'], dtype=torch.float32, device=device)[None,:,None]
    std = torch.tensor(checkpoint['signal_std'], dtype=torch.float32, device=device)[None,:,None]
    fill, center, scale = (checkpoint[k] for k in ('extra_fill','extra_mean','extra_std'))
    preds = []
    with torch.no_grad():
        for start in range(0,len(ev),batch_size):
            ix = ev[start:start+batch_size]
            valid = np.asarray(data['valid_samples'][ix],dtype=bool)
            x = np.array(data['signals'][ix],dtype=np.float32,copy=True)
            if not np.isfinite(x[np.broadcast_to(valid[:,None,:],x.shape)]).all(): raise ValueError('nonfinite valid E signal')
            extras = np.asarray(data['rr'][ix])
            if contract['method'] in ('F01','F11'):
                extras = np.concatenate((extras,np.asarray(data['transformed_geometry'][ix])[:,(0,6,28)]),axis=1)
            z = torch.tensor((np.where(np.isfinite(extras),extras,fill)-center)/scale,dtype=torch.float32,device=device)
            inputs = {'x':(torch.as_tensor(x,device=device)-mean)/std,'valid_samples':torch.as_tensor(valid,device=device),
                      'window_masks':torch.as_tensor(np.array(data['window_masks'][ix],copy=True),device=device),'rr':z[:,:7]}
            if contract['method'] in ('F01','F11'): inputs['marker'] = z[:,7:]
            preds.append(torch.sigmoid(model(inputs)).cpu().numpy())
    scores = np.concatenate(preds)
    if not np.isfinite(scores).all(): raise ValueError('nonfinite E score')
    thresholds = contract['thresholds']; labels = np.asarray(data['labels'][ev]); masks = np.asarray(data['masks'][ev])
    out = Path(output_dir); out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'E_predictions.npz', indices=ev, record_keys=np.asarray(data['records'].iloc[ev]['cache_key'].astype(str)),
                        labels=labels, masks=masks, scores=scores, target_order=np.asarray(TARGETS),
                        patient_group=np.asarray(data['records'].iloc[ev]['patient_group'].astype(str)),
                        thresholds_f1=np.asarray([t['f1'] if t['f1'] is not None else np.nan for t in thresholds]),
                        thresholds_spec95=np.asarray([t['spec95'] if t['spec95'] is not None else np.nan for t in thresholds]))
    report = {'status':'EVALUATION_COMPLETE','method':contract['method'],'held':'CPSC','fit_checkpoint_sha256':digest,'smoke':smoke,'science_result':not smoke,
              'fit_cohort_id':contract['cohort_id_at_fit'],'evaluation_cohort_id':data['cohort_id'],
              'evaluation_source_sha256':{Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                           Path(stable_protocol.__file__).name:hashlib.sha256(Path(stable_protocol.__file__).read_bytes()).hexdigest()},
              'tv_identity':contract['tv_identity'],'thresholds':thresholds,'E_metrics':evaluate(labels,masks,scores,thresholds),
              'E_record_count':len(ev),'evaluation_provenance':data['provenance']}
    (out/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=str))
    return report


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--evaluate-only',action='store_true',required=True); parser.add_argument('--fit-dir',required=True); parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True); parser.add_argument('--device',required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    result=evaluate_only(args.fit_dir,args.data,args.output,args.device,smoke=args.smoke)
    print(json.dumps({'status':result['status'],'output':str(Path(args.output)/'result.json')}),flush=True)


if __name__ == '__main__': main()
