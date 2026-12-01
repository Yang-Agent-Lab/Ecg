import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,time,importlib.util
from pathlib import Path
import numpy as np
import torch
base=Path('<SERVER_DATA_ROOT>'); scratch=base/'03_core_batches_scratch'; out=base/'07_paper_supplements_dev/part_a_perturbation_speed'; root=Path('<SERVER_CODE_ROOT>')
sys.path[:0]=[str(out),str(base/'04_code_results_logs/releases/exploration-20261104-batch-v1'),str(base/'04_code_results_logs/src'),str(base/'02_pretrained_weights/ecgfounder'),str(scratch)]+[str(p) for p in scratch.iterdir() if p.is_dir()]
import multitask_confounder_highpass_stage1_6seed_20261124 as mt
spec=importlib.util.spec_from_file_location('fm',scratch/'20261125-fm-riem-cal-6seed/fm_riem_cal_6seed_20261125.py'); fm=importlib.util.module_from_spec(spec); spec.loader.exec_module(fm)
fm.CHECKPOINT=base/'02_pretrained_weights/ecgfounder/12_lead_ECGFounder.pth'; mt.frozen.DATA_ROOT_REL=base/'01_core_datasets/data-science-three-source-20261106-v1'
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1' and torch.cuda.device_count()==1
torch.set_num_threads(1); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
data=mt.load_tv_data_with_4tasks(root); assert len(data['rows'])==7112 and set(data['role'])<={'T','V'} and not any('georgia' in s.lower() for s in data['source'])
v=np.flatnonzero(data['role']=='V'); assert len(v)==1764
idx=np.random.default_rng(20261201).choice(v,110,replace=False)
perm=json.loads((scratch/'20261125-fm-riem-cal-6seed/lead_audit.json').read_text())['fm_channel_indices']
receipt=json.loads((base/'06_locked_eval_e/prep/weight_export_receipt.json').read_text())
entry=next(x for x in receipt['folds'] if x['seed']==101 and x['held']=='PTB-XL')
state=torch.load(entry['weight_path'],map_location='cpu',weights_only=True)
cpu=mt.build_mt_model('bigru',4); cpu.load_state_dict(state['state_dict']); cpu.eval()
gpu=mt.build_mt_model('bigru',4).to('cuda'); gpu.load_state_dict(state['state_dict']); gpu.eval()
mean=state['w_mean'].numpy(); std=state['w_std'].numpy()
backbone=fm.make_backbone('cuda'); head=fm.make_head('cuda')
ft=torch.load(scratch/'20261125-fm-riem-cal-6seed/stage1/seed101/PTB-XL__fm_ft_mt4.pt',map_location='cpu',weights_only=True)
backbone.stage_list[-1].load_state_dict(ft['top']); head.load_state_dict(ft['head']); backbone.eval(); head.eval()
torch.cuda.synchronize(); baseline=torch.cuda.memory_allocated()/1024**2
names=['bigru_mt4_cpu','bigru_mt4_gpu_including_preprocessing','ecgfounder_cpu_resample','ecgfounder_gpu_forward','ecgfounder_cpu_plus_gpu']; values={k:[] for k in names}
def elapsed(start): return (time.perf_counter_ns()-start)/1e6
def prep(w,mask,n): return (((mt.highpass(w,max(min(n,1000),30))-mean[:,None])/std[:,None]).astype(np.float32)*mask[None,:])
with torch.inference_mode():
 for i in idx:
    w=data['wave'][i]; mask=data['valid_mask'][i]; n=int(np.count_nonzero(mask))
    t=time.perf_counter_ns(); x=prep(w,mask,n); cpu(torch.as_tensor(x[None])); values[names[0]].append(elapsed(t))
    torch.cuda.synchronize(); t=time.perf_counter_ns(); x=prep(w,mask,n); gpu(torch.as_tensor(x[None],device='cuda')); torch.cuda.synchronize(); values[names[1]].append(elapsed(t))
    t=time.perf_counter_ns(); x=fm.fm_wave(w,n,perm); pp=elapsed(t); values[names[2]].append(pp)
    inp=torch.as_tensor(x[None],device='cuda'); torch.cuda.synchronize(); t=time.perf_counter_ns(); head(backbone(inp)); torch.cuda.synchronize(); ff=elapsed(t); values[names[3]].append(ff); values[names[4]].append(pp+ff)
torch.cuda.synchronize(); peak=torch.cuda.max_memory_allocated()/1024**2
result={'status':'partial','seed':20261201,'warmup':10,'n':100,'held':'PTB-XL','model_seed':101,'gpu_peak_allocated_mb_joint_residency':peak,'gpu_allocated_before_measurement_mb_joint_residency':baseline,'notes':['GPU peak includes both simultaneously resident model weights; per-model peak unavailable','ECGFounder combined value excludes host-to-device transfer','dual-engine full pipeline and fusion head not measured'], 'metrics':{}}
for k,vals in values.items():
 a=np.asarray(vals[10:]); result['metrics'][k]={'median_ms':float(np.median(a)),'p95_ms':float(np.percentile(a,95)),'samples_ms':a.tolist()}
p=out/'speed_gpu_components_partial.json'; assert not p.exists(); p.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); print('GPU_COMPONENTS_COMPLETE',flush=True)
