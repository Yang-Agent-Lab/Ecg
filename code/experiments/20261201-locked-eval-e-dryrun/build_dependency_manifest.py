#!/usr/bin/env python3
"""Freeze inference dependencies without opening target data or predictions."""
import hashlib
import json
from pathlib import Path

BASE = Path('<SERVER_DATA_ROOT>')
PREP = BASE / '06_locked_eval_e/prep'
HERE = PREP / 'dryrun'
SCRATCH = BASE / '03_core_batches_scratch'
FM = SCRATCH / '20261125-fm-riem-cal-6seed'
SPLITS = Path('<SERVER_CODE_ROOT>/execution/pvc-sourcewise-development-20261116-v1/splits')

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def dependencies():
    files = set()
    def add(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        files.add(path.absolute())
    for path in [PREP/'20261201-locked-eval-e-sealed-prediction-sheet.md', PREP/'stage3_freeze/frozen_stage3_params.pt', PREP/'stage3_freeze/freeze_stage3_and_thresholds.py', PREP/'weight_export_receipt.json', PREP/'extra_heads_export_receipt.json', HERE/'bigru_baseline_temperatures.json', HERE/'export_bigru_baseline_temperatures.py', HERE/'eval_models_gpu.py', HERE/'eval_features_core_cpu.py', HERE/'eval_mech_and_airm_cpu.py', HERE/'run_locked_eval_e.py', HERE/'build_dependency_manifest.py', BASE/'02_pretrained_weights/ecgfounder/12_lead_ECGFounder.pth', FM/'lead_audit.json']:
        add(path)
    for source in ('PTB-XL','Chapman-Ningbo','CPSC'): add(SPLITS/(source+'.json'))
    for path in (SCRATCH/'20261127-dual-engine-unified-081-074-6seed/target_predictions.npz', SCRATCH/'20261127-dual-engine-unified-081-074-6seed/summary_20261127_dual_engine_unified.json', SCRATCH/'20261127-subband25-pure-metric-and-learnable-w-6seed/part1_dual_2x2_predictions.npz', SCRATCH/'20261127-subband25-pure-metric-and-learnable-w-6seed/part1_dual_2x2_summary.json', PREP/'stage3_freeze/stage3_freeze_receipt.json'): add(path)
    folds = json.loads((PREP/'weight_export_receipt.json').read_text())['folds']
    if len(folds) != 18 or len({(r['seed'],r['held']) for r in folds}) != 18:
        raise ValueError('expected 18 unique BiGRU weights')
    weights = {Path(r['weight_path']).absolute() for r in folds}
    held = ('PTB-XL','Chapman-Ningbo','CPSC')
    for seed in range(101,107):
        for source in held:
            weights.add((FM/f'stage1/seed{seed}/{source}__fm_ft_mt4.pt').absolute())
            add(FM/f'predictions/seed{seed}/{source}__fm_ft_mt4.npz')
    for name, count in [('dual_v2_heads',162),('batch_c_heads',36),('batch_j_part1',36)]:
        found = list((PREP/'exported_weights'/name).glob('*.pt'))
        if len(found) != count: raise ValueError(f'{name}: expected {count}, found {len(found)}')
        weights.update(p.absolute() for p in found)
    if len(weights) != 270: raise ValueError(f'expected 270 weights, found {len(weights)}')
    for path in weights: add(path)
    # Include the entire project-local Python search space used by the inference
    # helpers. This intentionally over-includes files to cover transitive and
    # dynamic imports without executing historical code.
    roots = [SCRATCH, BASE/'04_code_results_logs/releases/exploration-20261104-batch-v1', BASE/'04_code_results_logs/releases/stable-geometry-continuation-20261106-r1', BASE/'04_code_results_logs/src', BASE/'02_pretrained_weights/ecgfounder']
    for root in roots:
        if root.is_dir():
            for path in root.rglob('*.py'): add(path)
    return sorted(files)

def main():
    entries = [{'path':str(p), 'size_bytes':p.stat().st_size, 'sha256':sha256(p)} for p in dependencies()]
    out = HERE/'frozen_dependency_manifest.json'
    tmp = out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps({'version':1,'weight_count':270,'entry_count':len(entries),'files':entries},indent=2)+'\n')
    tmp.replace(out)
    print(f'entries={len(entries)} sha256={sha256(out)}')

if __name__ == '__main__': main()
