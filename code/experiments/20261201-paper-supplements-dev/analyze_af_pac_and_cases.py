#!/usr/bin/env python3
"""Partial, development-only PAC threshold diagnosis from stored predictions.

No model fitting or reconstruction. This script intentionally emits a partial
artifact until the remaining requested analyses have been implemented.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_curve, confusion_matrix

ROOT = Path('<SERVER_DATA_ROOT>/07_paper_supplements_dev/part_b_af_pac_radius_cases')
ARMS = ('dual_no_riem_sham', 'unified_strong_base_disagree_arb')
HELD = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')

def cutoff(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros_like(thresholds), where=(precision[:-1] + recall[:-1]) != 0)
    return float(thresholds[np.argmax(f1)])

def stats(y, p, threshold):
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return dict(n=len(y), tp=int(tp), fp=int(fp), fn=int(fn), precision=precision,
                recall=recall, f1=f1, quantiles=dict(zip(('p50','p90','p95','p99','max'),
                    np.quantile(p, (.5,.9,.95,.99,1)).tolist())))

def main():
    a = np.load(ROOT / 'batch_h_val_and_tgt_preds.npz', allow_pickle=False)
    assert len(a['rows']) == 7112 and set(a['role']) <= {'T', 'V'}
    report = {'status':'partial', 'definition':'Six-seed mean probabilities, per-held-source validation F1 threshold; ties choose lowest threshold.',
              'limitation':'Validation predictions reuse existing Stage 2 checkpoints and calibration; not full-pipeline patient-level out-of-fold.',
              'folds':{}}
    for held in HELD:
        key = f'101__{held}'
        val, tgt = a[key+'__val_idx'], a[key+'__tgt_idx']
        assert np.all(a['role'][val] == 'V') and np.all(a['role'][tgt] == 'V')
        assert not set(a['source'][val]) & set(a['source'][tgt])
        fold = {}
        for arm in ARMS:
            oof = np.mean([a[f'{s}__{held}__{arm}__oof'][:,1] for s in range(101,107)], axis=0)
            pred = np.mean([a[f'{s}__{held}__{arm}__pred'][:,1] for s in range(101,107)], axis=0)
            threshold = cutoff(a['y4'][val,1], oof)
            fold[arm] = {'threshold':threshold, 'validation_sources':{}, 'target_sites':{}}
            for source in np.unique(a['site'][val]):
                m = a['site'][val] == source
                fold[arm]['validation_sources'][str(source)] = stats(a['y4'][val[m],1], oof[m], threshold)
            for site in np.unique(a['site'][tgt]):
                m = a['site'][tgt] == site
                fold[arm]['target_sites'][str(site)] = stats(a['y4'][tgt[m],1], pred[m], threshold)
        report['folds'][held] = fold
    path = ROOT / 'partial_pac_threshold_diagnosis.json'
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'status':'partial', 'output':str(path)}, ensure_ascii=False))

if __name__ == '__main__':
    main()
