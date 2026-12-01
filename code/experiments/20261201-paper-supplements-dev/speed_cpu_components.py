import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys, json, time, importlib.util
from pathlib import Path
import numpy as np

base = Path('<SERVER_DATA_ROOT>')
scratch = base/'03_core_batches_scratch'
out = base/'07_paper_supplements_dev/part_a_perturbation_speed'
root = Path('<SERVER_CODE_ROOT>')
sys.path[:0] = [str(base/'04_code_results_logs/releases/exploration-20261104-batch-v1'), str(base/'04_code_results_logs/src'), str(scratch)] + [str(p) for p in scratch.iterdir() if p.is_dir()]
import multitask_confounder_highpass_stage1_6seed_20261124 as mt
mt.frozen.DATA_ROOT_REL = base/'01_core_datasets/data-science-three-source-20261106-v1'
data = mt.load_tv_data_with_4tasks(root)
assert len(data['rows']) == 7112 and set(data['role']) <= {'T','V'}
assert not any('georgia' in s.lower() for s in data['source'])
v = np.flatnonzero(data['role'] == 'V'); assert len(v) == 1764
idx = np.random.default_rng(20261201).choice(v, 110, replace=False)
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
batch=load('batch_b_speed',scratch/'20261127-dual-engine-local-geo-arbitration-6seed/run_batch_b.py')
cov=load('cov_speed',scratch/'20261124-airm-record-targeted-cov-6seed/airm_record_targeted_cov_6seed_20261124.py')
timings={'cpu_local_riem25_existing_all_variants': [], 'cpu_cov_airm_full_existing_all_metrics': []}
for i in idx:
    w=data['wave'][i]; mask=data['valid_mask'][i]; row=int(data['rows'][i]); length=int(np.count_nonzero(mask))
    start=time.perf_counter_ns(); val=batch.beat_features((row,w,mask)); a=(time.perf_counter_ns()-start)/1e6
    assert np.isfinite(val[1]).all()
    start=time.perf_counter_ns(); result=cov.extract_single_short_record((row,w,length,None)); b=(time.perf_counter_ns()-start)/1e6
    assert np.isfinite(result[2]['airm']).all()
    timings['cpu_local_riem25_existing_all_variants'].append(a); timings['cpu_cov_airm_full_existing_all_metrics'].append(b)
res={'status':'partial','sample_seed':20261201,'warmup':10,'n':100,'metrics':{},'limitations':['local routine also computes Euclidean and shuffled alternatives','covariance routine also computes non-AIRM metrics; timings are upper bounds for the isolated AIRM calculation']}
for k, vals in timings.items():
    a=np.asarray(vals[10:]); res['metrics'][k]={'median_ms':float(np.median(a)),'p95_ms':float(np.percentile(a,95)),'gpu_peak_mb':None,'samples_ms':a.tolist()}
path=out/'speed_cpu_components_partial.json'
assert not path.exists(), 'refusing to overwrite'
path.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
print('CPU_COMPONENTS_COMPLETE',flush=True)
