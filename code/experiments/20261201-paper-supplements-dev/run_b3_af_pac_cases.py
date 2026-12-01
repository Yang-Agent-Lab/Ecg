#!/usr/bin/env python3
"""Rebuild development-only batch H predictions; do not overwrite historical runs."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import sys, importlib.util, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

BASE = Path('<SERVER_DATA_ROOT>')
SCRATCH = BASE / '03_core_batches_scratch'
CODE = BASE / '04_code_results_logs'
OUT = BASE / '07_paper_supplements_dev/part_b_af_pac_radius_cases'
H = SCRATCH / '20261127-dual-engine-unified-081-074-6seed'
for p in sorted(SCRATCH.iterdir()):
    if p.is_dir(): sys.path.append(str(p))
sys.path[:0] = [str(SCRATCH), str(CODE/'releases/stable-geometry-continuation-20261106-r1'), str(SCRATCH/'20261126-dual-engine-4disease-fusion-6seed-v2')]
spec = importlib.util.spec_from_loader('batch_h', loader=None)
h = importlib.util.module_from_spec(spec)
sys.modules['batch_h'] = h
source = (H/'run_batch_h.py').read_text()
source = source.replace("ROOT=Path('<SERVER_CODE_ROOT>')", f"ROOT=Path({str(BASE)!r})")
source = source.replace("ROOT/'.scratch", "ROOT/'03_core_batches_scratch")
source = source.replace("ROOT/'src'", f"Path({str(CODE/'src')!r})")
source = source.replace("ROOT/'releases/", "ROOT/'04_code_results_logs/releases/")
exec(compile(source, str(H/'run_batch_h.py'), 'exec'), h.__dict__)
h.B = SCRATCH/'20261127-dual-engine-local-geo-arbitration-6seed'
h.C = SCRATCH/'20261127-crossband-spd-and-geodesic-inflection-6seed'
h.OLD = SCRATCH/'20261126-dual-engine-4disease-fusion-6seed-v2'
h.inputs.FM = SCRATCH/'20261125-fm-riem-cal-6seed'
h.inputs.GRU = SCRATCH/'20261124-multitask-confounder-highpass-stage1-6seed/frozen_bigru'
h.inputs.S2 = SCRATCH/'20261124-mt4-stage2-riemann-concat-and-mlp-6seed'
h.inputs.AXIS = SCRATCH/'20261125-riem-tta-3axis-4disease-6seed'
mt = h.inputs.mt4
mt.frozen.DATA_ROOT_REL = Path('01_core_datasets/data-science-three-source-20261106-v1')
mt.frozen.SPLIT_ROOT_REL = Path('<SERVER_CODE_ROOT>/execution/pvc-sourcewise-development-20261116-v1/splits')
def load_data():
    data = mt.load_tv_data_with_4tasks(BASE)
    assert len(data['rows']) == 7112 and set(data['role']) <= {'T', 'V'}
    data.pop('wave', None); data.pop('valid_mask', None)
    return data
h.inputs.load_data = load_data

def main():
    h.CTX = h.setup()
    data = h.CTX[0]
    tasks = [(s, source) for source in h.inputs.HELD for s in h.inputs.SEEDS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        result = list(pool.map(h.job, tasks, chunksize=1))
    arms = ('dual_no_riem_sham', 'unified_euc_matched', 'unified_strong_base_disagree_arb')
    arrays = {'rows': data['rows'], 'role': data['role'], 'source': data['source'], 'site': data['site'], 'groups': data['groups'], 'y4': data['y4']}
    vrows = np.flatnonzero(data['role'] == 'V')
    pos = {int(row): i for i, row in enumerate(vrows)}
    rebuilt = {a: np.full((6, len(vrows), 4), np.nan) for a in arms}
    for seed, held, val, tgt, oof, pred, info in result:
        key = f'{seed}__{held}'
        arrays[key+'__val_idx'] = val; arrays[key+'__tgt_idx'] = tgt
        for arm in arms:
            arrays[key+'__'+arm+'__oof'] = oof[arm]
            arrays[key+'__'+arm+'__pred'] = pred[arm]
            rebuilt[arm][seed-101, [pos[int(i)] for i in tgt], :] = pred[arm]
    with np.load(H/'target_predictions.npz', allow_pickle=False) as ref:
        assert np.array_equal(ref['rows'], data['rows'][vrows])
        errors = {arm: float(np.max(np.abs(rebuilt[arm]-ref[arm]))) for arm in arms}
    if not all(np.isfinite(x) and x < 1e-6 for x in errors.values()):
        raise RuntimeError(f'Historical prediction mismatch: {errors}')
    from sklearn.metrics import average_precision_score
    ref = json.loads((H/'summary_20261127_dual_engine_unified.json').read_text())['arms']
    mask = data['site'][vrows] != 'cpsc_supplemental'
    ap_errors = {arm: max(abs(average_precision_score(data['y4'][vrows[mask], j], rebuilt[arm][:,mask,j].mean(0))-ref[arm]['metrics'][task]['AP']) for j,task in enumerate(h.inputs.TASKS)) for arm in arms}
    if max(ap_errors.values()) >= 1e-6: raise RuntimeError(f'Historical AP mismatch: {ap_errors}')
    target = OUT/'batch_h_val_and_tgt_preds.npz'
    if target.exists(): raise FileExistsError(target)
    np.savez_compressed(target, **arrays)
    print(json.dumps({'status':'reconstruction_complete', 'prediction_errors':errors, 'ap_errors':ap_errors, 'scope':'non-target V reuses existing Stage 2 checkpoints and calibration; not full-pipeline patient-level OOF'}), flush=True)

if __name__ == '__main__': main()
