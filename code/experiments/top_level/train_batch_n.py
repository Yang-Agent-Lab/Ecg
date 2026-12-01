#!/usr/bin/env python3
"""Batch N: deterministic development-only leave-one-source-out screening."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, copy, json, random, subprocess, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT=Path('<SERVER_CODE_ROOT>')
OUT=ROOT/'.scratch/20261127-pac-dualwindow-beatmil-screen'
for p in sorted((ROOT/'.scratch').glob('*')):
    if p.is_dir(): sys.path.append(str(p))
sys.path[:0]=[str(ROOT/'.scratch'),str(ROOT/'src'),str(ROOT/'releases/stable-geometry-continuation-20261106-r1')]
import multitask_confounder_highpass_stage1_6seed_20261124 as mt4

ARMS=('full_wave_ref','morph_only','rr_only','dual_rr_shuffled','dual_mean_pool','dual_window_aligned')
HELD=('PTB-XL','Chapman-Ningbo','CPSC')

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False

class Encoder(nn.Module):
    def __init__(self, inc):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(inc,24,7,stride=2,padding=3),nn.GELU(),nn.Conv1d(24,32,5,stride=2,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(1),nn.Flatten())
    def forward(self,x): return self.net(x)

class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.beat=Encoder(24); self.global_enc=Encoder(12)
        self.fuse=nn.Sequential(nn.Linear(38,32),nn.GELU())
        self.a=nn.ModuleList([nn.Sequential(nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1)) for _ in range(2)])
        self.g=nn.ModuleList([nn.Sequential(nn.Linear(32,32),nn.Sigmoid()) for _ in range(2)])
        self.head=nn.ModuleList([nn.Linear(32,1) for _ in range(2)])
        self.global_head=nn.Linear(32,2)
    def forward(self,m,c,rr,mask,wave,arm):
        b,n,_,length=m.shape
        if arm=='full_wave_ref':
            # Uniform full-record windows use the same encoder and head budget.
            segment=nn.functional.interpolate(wave,size=n*70,mode='linear',align_corners=False)
            m=segment.reshape(b,12,n,70).permute(0,2,1,3); c=m
            rr=torch.zeros_like(rr); mask=torch.ones_like(mask)
        elif arm=='morph_only': rr=torch.zeros_like(rr)
        elif arm=='rr_only': m=torch.zeros_like(m); c=torch.zeros_like(c)
        x=self.beat(torch.cat((m,c),2).reshape(b*n,24,length)).reshape(b,n,32)
        x=self.fuse(torch.cat((x,rr),dim=2)); outputs=[]
        for a,g,head in zip(self.a,self.g,self.head):
            logits=a(torch.tanh(x)*g(x)).squeeze(-1)
            if arm=='dual_mean_pool': weights=mask.float()/mask.float().sum(1,keepdim=True).clamp_min(1)
            else: weights=torch.softmax(logits.masked_fill(~mask,-1e9),dim=1)
            outputs.append(head((weights.unsqueeze(-1)*x).sum(1)))
        whole=self.global_head(self.global_enc(wave))
        return torch.cat((outputs[0],outputs[1],whole),1)

def setup():
    receipt=json.loads((OUT/'extract_smoke.json').read_text())
    assert receipt['records']==7112 and receipt['finite'] and receipt['mask_exact_equal'] and receipt['unshifted_interior_records']==1 and receipt['rr_marginal_error']==0
    d=mt4.load_tv_data_with_4tasks(ROOT)
    assert len(d['rows'])==7112 and set(d['role']) <= {'T','V'}
    with np.load(OUT/'dual_windows_tv.npz',allow_pickle=False) as z:
        assert np.array_equal(z['rows'],d['rows']) and np.array_equal(z['rr'][:,:,4:],z['rr_shuffled'][:,:,4:])
        a={k:z[k] for k in ('morph','context','beat_mask','rr','rr_shuffled')}
    with np.load(ROOT/'.scratch/20261124-multitask-confounder-highpass-stage1-6seed/wave_hp_cache.npz') as z:
        assert np.array_equal(z['rows'],d['rows']); a['wave']=z['wave_hp']
    assert all(np.isfinite(v).all() for v in a.values()) and a['beat_mask'].any(axis=1).all()
    return d,a

def batch(a,d,ix,arm,device):
    m=torch.from_numpy(a['morph'][ix]).to(device); c=torch.from_numpy(a['context'][ix]).to(device)
    r=torch.from_numpy(a['rr_shuffled' if arm=='dual_rr_shuffled' else 'rr'][ix]).to(device)
    mask=torch.from_numpy(a['beat_mask'][ix]).to(device); wave=torch.from_numpy(a['wave'][ix]).to(device)
    y=torch.from_numpy(d['y4'][ix]).to(device); valid=torch.from_numpy(d['m4'][ix]).to(device)
    return m,c,r,mask,wave,y,valid

def masked_loss(logits,y,valid):
    v=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none')*valid
    return v.sum()/valid.sum().clamp_min(1)

def run_epoch(model,opt,d,a,idx,arm,device,order=None):
    training=opt is not None; model.train(training); pred=[]
    indices=idx if order is None else idx[order]
    with torch.set_grad_enabled(training):
        for start in range(0,len(indices),32):
            ix=indices[start:start+32]; m,c,r,mask,w,y,valid=batch(a,d,ix,arm,device)
            out=model(m,c,r,mask,w,arm); loss=masked_loss(out,y,valid)
            if not torch.isfinite(out).all() or not torch.isfinite(loss): raise RuntimeError('non-finite training')
            if training: opt.zero_grad(); loss.backward(); opt.step()
            else: pred.append(out.sigmoid().cpu().numpy())
    return None if training else np.concatenate(pred)

def score(y,mask,p):
    values=[average_precision_score(y[mask[:,j]>0,j],p[mask[:,j]>0,j]) for j in range(4) if len(np.unique(y[mask[:,j]>0,j]))==2]
    return float(np.mean(values)) if values else -1.0

def thresholds(y,mask,p):
    out=[]
    for j in range(4):
        v=mask[:,j]>0; yy=y[v,j]; pp=p[v,j]
        if len(np.unique(yy))<2: out.append(None); continue
        pr,re,t=precision_recall_curve(yy,pp); f=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-12)
        out.append(float(t[np.argmax(f)]) if len(t) else None)
    return out

def smoke(d,a,device):
    ix=np.arange(8); errors={}
    for arm in ARMS:
        predictions=[]
        for _ in range(2):
            seed_all(101); model=Model().to(device); opt=torch.optim.Adam(model.parameters(),lr=.001)
            m,c,r,mask,w,y,v=batch(a,d,ix,arm,device)
            if arm=='morph_only':
                r0=torch.zeros_like(r); assert torch.count_nonzero(r0)==0
            if arm=='rr_only':
                assert torch.count_nonzero(torch.zeros_like(m))==0 and torch.count_nonzero(torch.zeros_like(c))==0
            out=model(m,c,r,mask,w,arm); loss=masked_loss(out,y,v)
            if arm=='morph_only':
                assert torch.equal(out,model(m,c,r+7,mask,w,arm))
            if arm=='rr_only':
                assert torch.equal(out,model(m+7,c-9,r,mask,w,arm))
            assert torch.isfinite(out).all() and torch.isfinite(loss)
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): predictions.append(model(m,c,r,mask,w,arm).cpu().numpy())
        errors[arm]=float(np.max(np.abs(predictions[0]-predictions[1])))
    assert max(errors.values())==0.0
    (OUT/'smoke_train.json').write_text(json.dumps({'replay_max_abs_error':errors,'finite':True,'passed':True},indent=2)+'\n')
    print('SMOKE_COMPLETE',flush=True)

def full(d,a,device):
    assert json.loads((OUT/'smoke_train.json').read_text())['passed']
    valid_rows=np.flatnonzero(d['role']=='V'); position={int(x):i for i,x in enumerate(valid_rows)}
    preds={arm:np.full((len(valid_rows),4),np.nan,np.float32) for arm in ARMS}; cut={}; histories={}
    for fold,held in enumerate(HELD):
        train=np.flatnonzero((d['source']!=held)&(d['role']=='T'))
        val=np.flatnonzero((d['source']!=held)&(d['role']=='V'))
        target=np.flatnonzero((d['source']==held)&(d['role']=='V'))
        targetpos=np.array([position[int(i)] for i in target]); cut[held]={}; histories[held]={}
        for arm in ARMS:
            seed_all(101); rng=np.random.default_rng(101); model=Model().to(device); opt=torch.optim.Adam(model.parameters(),lr=.001)
            best=-1.; best_state=None; stale=0; history=[]
            for epoch in range(25):
                run_epoch(model,opt,d,a,train,arm,device,rng.permutation(len(train)))
                pv=run_epoch(model,None,d,a,val,arm,device); value=score(d['y4'][val],d['m4'][val],pv); history.append(value)
                if value>best: best=value; best_state=copy.deepcopy(model.state_dict()); stale=0
                else: stale+=1
            assert best_state is not None; model.load_state_dict(best_state)
            pv=run_epoch(model,None,d,a,val,arm,device); pt=run_epoch(model,None,d,a,target,arm,device)
            preds[arm][targetpos]=pt; cut[held][arm]=thresholds(d['y4'][val],d['m4'][val],pv); histories[held][arm]=history
            print(json.dumps({'fold':held,'arm':arm,'epochs':len(history),'best_val_macro_ap':best}),flush=True)
    assert all(np.isfinite(x).all() for x in preds.values())
    tau=np.array([[[np.nan if x is None else x for x in cut[held][arm]] for arm in ARMS] for held in HELD],dtype=np.float32)
    np.savez_compressed(OUT/'preds_seed101.npz',rows=d['rows'][valid_rows],thresholds=tau,threshold_folds=np.array(HELD),threshold_arms=np.array(ARMS),**preds)
    (OUT/'thresholds_seed101.json').write_text(json.dumps(cut,indent=2)+'\n')
    (OUT/'training_history.json').write_text(json.dumps(histories,indent=2)+'\n')
    print('BATCH_N_FULL_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--full',action='store_true'); args=p.parse_args()
    if not (args.smoke or args.full): p.error('choose --smoke or --full')
    inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    gpu1=dict(line.strip().split(', ',1) for line in inventory.splitlines())['1']
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('1',gpu1) or not torch.cuda.is_available(): raise RuntimeError('Requires physical GPU 1 only')
    d,a=setup(); device=torch.device('cuda:0')
    if args.smoke: smoke(d,a,device)
    if args.full: full(d,a,device)
