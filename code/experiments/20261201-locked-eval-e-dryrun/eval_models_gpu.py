#!/usr/bin/env python3
"""Frozen inference helpers and development-only self-test."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_key, '1')
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit

BASE = Path('<SERVER_DATA_ROOT>')
PREP = BASE / '06_locked_eval_e/prep'
SCRATCH = BASE / '03_core_batches_scratch'
HELD = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')
SEEDS = tuple(range(101, 107))
sys.path[:0] = [str(BASE/'04_code_results_logs/releases/exploration-20261104-batch-v1'),
                str(BASE/'04_code_results_logs/src'), str(BASE/'02_pretrained_weights/ecgfounder'),
                str(SCRATCH)] + [str(p) for p in SCRATCH.iterdir() if p.is_dir()]

def run_stage1_gpu(signals, valid_samples, sources, device):
    """Run held-source stage 1, with no target fitting or cache reads.

    This function is unvalidated; callers must independently enforce row roles.
    """
    import multitask_confounder_highpass_stage1_6seed_20261124 as mt
    spec = importlib.util.spec_from_file_location('ecg_fm_inference', SCRATCH/'20261125-fm-riem-cal-6seed/fm_riem_cal_6seed_20261125.py')
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)
    fm.CHECKPOINT = BASE/'02_pretrained_weights/ecgfounder/12_lead_ECGFounder.pth'
    sources = np.asarray(sources)
    n = len(sources)
    assert signals.shape == (n, 12, 1000) and set(sources) <= set(HELD)
    valid_samples = np.asarray(valid_samples)
    lengths = valid_samples.sum(axis=1).astype(int) if valid_samples.ndim == 2 else valid_samples.astype(int)
    assert lengths.shape == (n,) and np.all((lengths >= 30) & (lengths <= 1000))
    mask = np.arange(1000)[None, :] < lengths[:, None]
    waves = np.zeros((n, 12, 1000), dtype=np.float32)
    for i in range(n):
        waves[i, :, :lengths[i]] = mt.highpass(signals[i], int(lengths[i]))[:, :lengths[i]]
    receipt = json.loads((PREP/'weight_export_receipt.json').read_text())
    paths = {(r['seed'], r['held']): Path(r['weight_path']) for r in receipt['folds']}
    assert len(paths) == 18
    z = np.full((6, n, 4), np.nan, np.float32)
    h = np.full((6, n, 256), np.nan, np.float32)
    fm_probs = np.full((6, n, 4), np.nan, np.float64)
    fm_dir = SCRATCH/'20261125-fm-riem-cal-6seed'
    perm = json.loads((fm_dir/'lead_audit.json').read_text())['fm_channel_indices']
    # Historical calibration metadata are separate from target feature/prediction caches.
    for si, seed in enumerate(SEEDS):
        for held in HELD:
            ix = np.flatnonzero(sources == held)
            state = torch.load(paths[seed, held], map_location='cpu', weights_only=False)
            mean, std = np.asarray(state['w_mean']), np.asarray(state['w_std'])
            x = ((waves[ix] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
            x *= mask[ix, None, :]
            model = mt.Stage1BiGRUMT(4).to(device).eval()
            model.load_state_dict(state['state_dict'])
            with torch.inference_mode():
                for batch in np.array_split(np.arange(len(ix)), max(1, int(np.ceil(len(ix)/128)))):
                    zz, hh = model.extract_frozen(torch.as_tensor(x[batch], device=device))
                    z[si, ix[batch]], h[si, ix[batch]] = zz.cpu().numpy(), hh.cpu().numpy()
            del model
            old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
            try:
                fm.configure(seed)
                model, head = fm.make_backbone(device), fm.make_head(device)
                prefix = fm_dir/f'stage1/seed{seed}/{held}__fm_ft_mt4'
                checkpoint = torch.load(str(prefix)+'.pt', map_location='cpu', weights_only=True)
                model.stage_list[-1].load_state_dict(checkpoint['top'])
                head.load_state_dict(checkpoint['head']); model.eval(); head.eval()
                with np.load(fm_dir/f'predictions/seed{seed}/{held}__fm_ft_mt4.npz', allow_pickle=False) as saved:
                    temperature = saved['temperature'].copy()
                with torch.inference_mode():
                    for batch in fm.chunked(ix):
                        xx = np.stack([fm.fm_wave(signals[i], lengths[i], perm) for i in batch])
                        logits = head(model(torch.as_tensor(xx, device=device))).cpu().numpy()
                        fm_probs[si, batch] = expit(logits / temperature)
                del model, head
            finally:
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = old
    assert np.isfinite(z).all() and np.isfinite(h).all() and np.isfinite(fm_probs).all()
    return {'z_bigru': z, 'h_bigru': h, 'fm_ft_mt4_only': fm_probs}

def run_stage2_heads(stage1_out, features_dict, sources, device):
    from riem_component_shrinkage_6seed_20261123 import SingleConcatHead
    sources = np.asarray(sources); n = len(sources)
    z, h = stage1_out['z_bigru'], stage1_out['h_bigru']
    names = ('bigru_mt4_base', 'bigru_mt4_3axis_riem_raw', 'bigru_mt4_3axis_euc_raw',
             'crossband_intra_only', 'crossband_euc_whitened', 'fixed_w_riem_ref', 'fixed_w_euc_exact')
    output = {name: np.full((6,n,4) if name.startswith('bigru_') else (6,n), np.nan) for name in names}
    temperatures = json.loads((PREP/'dryrun/bigru_baseline_temperatures.json').read_text())['temperatures']
    for si, seed in enumerate(SEEDS):
        for held in HELD:
            ix = np.flatnonzero(sources == held)
            output['bigru_mt4_base'][si,ix] = expit(z[si,ix].astype(np.float64)/np.asarray(temperatures[held][str(seed)]))
            for name in names[1:]:
                kind = 'dual_v2_heads' if name.startswith('bigru_') else ('batch_c_heads' if name.startswith('crossband_') else 'batch_j_part1')
                feat = np.asarray(features_dict[name][held])[ix]
                tasks = range(4) if kind == 'dual_v2_heads' else (0,)
                for task in tasks:
                    suffix = '__'+('PVC','PAC','AF','RBBB')[task] if kind == 'dual_v2_heads' else ''
                    path = PREP/f'exported_weights/{kind}/seed{seed}__{held}__{name}{suffix}.pt'
                    state = torch.load(path,map_location='cpu',weights_only=False)
                    mean = np.asarray(state['mean']); scale = np.asarray(state['scale'] if kind == 'dual_v2_heads' else state['std'])
                    x = np.concatenate((h[si,ix],(feat-mean)/scale),axis=1).astype(np.float32)
                    head = SingleConcatHead(x.shape[1]).to(device).eval(); head.load_state_dict(state['state_dict'])
                    with torch.inference_mode():
                        logits = head(torch.as_tensor(z[si,ix,task],device=device),torch.as_tensor(x,device=device)).cpu().numpy().astype(np.float64)
                    p = expit(logits / float(state['temperature']))
                    if kind == 'dual_v2_heads': output[name][si,ix,task] = p
                    else: output[name][si,ix] = p
    assert all(np.isfinite(v).all() for v in output.values())
    return output

def self_test_dev():
    import csv, time
    root = BASE/'01_core_datasets/data-science-three-source-20261106-v1'
    splits = Path('<SERVER_CODE_ROOT>/execution/pvc-sourcewise-development-20261116-v1/splits')
    with (root/'records.csv').open(newline='') as f: records = list(csv.DictReader(f))
    dev, val = [], []
    for source in HELD:
        s = json.loads((splits/(source+'.json')).read_text())['splits']
        vv, tt, ee = (s[x]['row_indices'] for x in ('V','T','E'))
        assert set(vv).isdisjoint(ee) and set(tt).isdisjoint(ee)
        assert all(records[i]['source'] == source and int(records[i]['row_index']) == i and 'georgia' not in str(records[i]).lower() for i in vv)
        val.extend(vv); dev.extend(vv); dev.extend(tt)
    axis_cache = SCRATCH/'20261125-riem-tta-3axis-4disease-6seed/axis2_mats_cache.npz'
    with np.load(axis_cache,allow_pickle=False) as f:
        cache_rows = f['rows'].astype(int)
    assert len(cache_rows) == len(set(cache_rows)) == 7112
    assert set(cache_rows) == set(dev)
    pos = np.flatnonzero(np.isin(cache_rows, val))
    dev = cache_rows; rows = dev[pos]
    assert len(rows) == len(set(rows)) == 1764 and set(rows) == set(val)
    src = np.array([records[i]['source'] for i in rows])
    waves = np.load(root/'signals.npy',mmap_mode='r',allow_pickle=False)[rows]
    mask = np.load(root/'valid_samples.npy',mmap_mode='r',allow_pickle=False)[rows]
    assert waves.shape == (1764,12,1000)
    t = time.monotonic(); print('starting stage1',flush=True)
    result = run_stage1_gpu(waves, mask, src, torch.device('cuda:0'))
    print('stage1 complete',flush=True)
    v2 = SCRATCH/'20261126-dual-engine-4disease-fusion-6seed-v2'
    sys.path.insert(0,str(v2)); import model as geometry
    geometry.AXIS = SCRATCH/'20261125-riem-tta-3axis-4disease-6seed'
    geo = geometry.clean_geometry(dev)
    features = {name:{held:geo[name][pos] for held in HELD} for name in ('bigru_mt4_3axis_riem_raw','bigru_mt4_3axis_euc_raw')}
    cdir = SCRATCH/'20261127-crossband-spd-and-geodesic-inflection-6seed'
    jdir = SCRATCH/'20261127-subband25-pure-metric-and-learnable-w-6seed'
    with np.load(cdir/'features_batch_c.npz',allow_pickle=False) as f:
        assert np.array_equal(f['rows'],dev)
        for name in ('crossband_intra_only','crossband_euc_whitened'):
            features[name] = {held:f[name+'__'+held][pos] for held in HELD}
    with np.load(jdir/'features_part1.npz',allow_pickle=False) as f:
        assert np.array_equal(f['rows'],dev)
        for name in ('fixed_w_riem_ref','fixed_w_euc_exact'):
            features[name] = {held:f[name][hi,pos] for hi,held in enumerate(HELD)}
    output = run_stage2_heads(result,features,src,torch.device('cuda:0'))
    errors = {name:0.0 for name in ('z_bigru','h_bigru','fm_ft_mt4_only',*output)}
    for si,seed in enumerate(SEEDS):
        for held in HELD:
            ix = np.flatnonzero(src==held); dev_ix = pos[ix]
            path = SCRATCH/f'20261124-multitask-confounder-highpass-stage1-6seed/frozen_bigru/hp_aug_mt4_s1__seed{seed}__{held}.npz'
            with np.load(path,allow_pickle=False) as f:
                for key,ref in (('z_bigru','z_all'),('h_bigru','h_all')):
                    errors[key] = max(errors[key],float(np.max(np.abs(result[key][si,ix]-f[ref][dev_ix]))))
            with np.load(v2/f'formal_{seed}_{held}.npz',allow_pickle=False) as f:
                assert np.array_equal(f['target_rows'],rows[ix])
                for name in ('fm_ft_mt4_only','bigru_mt4_base','bigru_mt4_3axis_riem_raw','bigru_mt4_3axis_euc_raw'):
                    observed = result[name][si,ix] if name == 'fm_ft_mt4_only' else output[name][si,ix]
                    errors[name] = max(errors[name],float(np.max(np.abs(observed-f[name+'__1']))))
            for folder,names in ((cdir,('crossband_intra_only','crossband_euc_whitened')),(jdir,('fixed_w_riem_ref','fixed_w_euc_exact'))):
                for name in names:
                    with np.load(folder/f'training/seed{seed}/{held}__{name}.npz',allow_pickle=False) as f:
                        assert np.array_equal(f['tgt_idx'],dev_ix)
                        errors[name] = max(errors[name],float(np.max(np.abs(output[name][si,ix]-f['tgt_probs_cal']))))
    receipt = {'status':'passed' if all(v < (1e-6 if k in ('z_bigru','h_bigru') else 1e-5) for k,v in errors.items()) else 'failed', 'errors':errors,'n_rows':len(rows),'locked_e_accessed':False,'georgia_accessed':False,'elapsed_seconds':time.monotonic()-t}
    path = PREP/'dryrun/models_gpu_selftest_receipt.json'
    with path.open('x') as f: json.dump(receipt,f,indent=2,allow_nan=False)
    print(json.dumps(receipt),flush=True)
    if receipt['status'] != 'passed': raise SystemExit(1)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--self-test-dev',action='store_true'); args = p.parse_args()
    if not args.self_test_dev: p.error('explicit --self-test-dev required')
    self_test_dev()
