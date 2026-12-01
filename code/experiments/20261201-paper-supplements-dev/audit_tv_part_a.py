import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
import sys
from pathlib import Path
import numpy as np

base = Path('<SERVER_DATA_ROOT>')
scratch = base / '03_core_batches_scratch'
sys.path[:0] = [str(base/'04_code_results_logs/releases/exploration-20261104-batch-v1'), str(base/'04_code_results_logs/src'), str(base/'02_pretrained_weights/ecgfounder'), str(scratch)] + [str(p) for p in scratch.iterdir() if p.is_dir()]
import multitask_confounder_highpass_stage1_6seed_20261124 as mt
mt.frozen.DATA_ROOT_REL = base/'01_core_datasets/data-science-three-source-20261106-v1'
data = mt.load_tv_data_with_4tasks(Path('<SERVER_CODE_ROOT>'))
assert len(data['rows']) == 7112 and set(data['role']) <= {'T', 'V'}
assert np.count_nonzero(data['role'] == 'V') == 1764
assert not any('georgia' in str(s).lower() for s in data['source'])
print(json.dumps({'rows': len(data['rows']), 'validation': int(np.count_nonzero(data['role']=='V')), 'sources': sorted(set(data['source'].tolist())), 'status': 'data boundary check only; not full smoke'}, ensure_ascii=False), flush=True)
