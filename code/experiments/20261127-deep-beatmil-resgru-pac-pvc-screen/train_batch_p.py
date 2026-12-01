import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,json,copy,argparse,subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT=Path('<SERVER_CODE_ROOT>')
OUT=ROOT/'.scratch/20261127-deep-beatmil-resgru-pac-pvc-screen'
N=ROOT/'.scratch/20261127-pac-dualwindow-beatmil-screen'
sys.path.insert(0,str(N))
import train_batch_n as base
ARMS=('deep_beatmil_rr_shuffled','deep_beatmil_wave','deep_beatmil_plus_euc','deep_beatmil_plus_riem')

class Block(nn.Module):
    def __init__(self,ci,co):
        super().__init__(); self.conv=nn.Sequential(nn.Conv1d(ci,co,5,stride=2,padding=2),nn.GroupNorm(8,co),nn.GELU(),nn.Conv1d(co,co,3,padding=1),nn.GroupNorm(8,co))
        self.skip=nn.Conv1d(ci,co,1,stride=2); self.se=nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(co,co//4,1),nn.GELU(),nn.Conv1d(co//4,co,1),nn.Sigmoid())
    def forward(self,x):
        y=self.conv(x); return nn.functional.gelu(self.skip(x)+y*self.se(y))

class Net(nn.Module):
    def __init__(self,geo):
        super().__init__(); self.geo=geo
        self.m=nn.Sequential(Block(12,32),Block(32,64),Block(64,128),nn.AdaptiveAvgPool1d(1),nn.Flatten())
        self.c=nn.Sequential(Block(12,16),Block(16,32),Block(32,64),nn.AdaptiveAvgPool1d(1),nn.Flatten())
        self.gru=nn.GRU(198+(6 if geo else 0),128,num_layers=2,bidirectional=True,batch_first=True)
        self.a=nn.ModuleList([nn.Linear(256,128) for _ in range(2)]); self.g=nn.ModuleList([nn.Linear(256,128) for _ in range(2)])
        self.s=nn.ModuleList([nn.Linear(128,1) for _ in range(2)]); self.h=nn.ModuleList([nn.Linear(256,1) for _ in range(2)])
        self.other=nn.Linear(512,2)
    def forward(self,m,c,r,mask,geo):
        b,k=m.shape[:2]; x=torch.cat((self.m(m.reshape(-1,12,70)).reshape(b,k,128),self.c(c.reshape(-1,12,70)).reshape(b,k,64),r),2)
        if self.geo: x=torch.cat((x,geo),2)
        lens=mask.sum(1).cpu(); assert (lens>0).all()
        x=nn.utils.rnn.pack_padded_sequence(x,lens,batch_first=True,enforce_sorted=False)
        x,_=self.gru(x); x,_=nn.utils.rnn.pad_packed_sequence(x,batch_first=True,total_length=k)
        outs=[]
        for a,g,s,h in zip(self.a,self.g,self.s,self.h):
            weights=torch.softmax(s(torch.tanh(a(x))*torch.sigmoid(g(x))).squeeze(-1).masked_fill(~mask,-1e9),1)
            outs.append(h((x*weights.unsqueeze(-1)).sum(1)))
        avg=(x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        mx=x.masked_fill(~mask.unsqueeze(-1),-1e9).max(1).values
        return torch.cat((*outs,self.other(torch.cat((avg,mx),1))),1)

def setup():
    d,a=base.setup()
    with np.load(OUT/'beat_geo_aligned.npz') as z:
        assert np.array_equal(z['rows'],d['rows']) and np.array_equal(z['beat_mask'],a['beat_mask'])
        for k in ('beat_riem','beat_euc','geo_valid','fold_names'): a[k]=z[k].copy()
    assert json.loads((OUT/'geo_smoke.json').read_text())['passed']
    return d,a

def step(model,opt,d,a,ids,arm,fold,device,rng):
    train=opt is not None; model.train(train); outs=[]
    with torch.set_grad_enabled(train):
        for start in range(0,len(ids),32):
            ix=ids[start:start+32]
            def tensor(x): return torch.from_numpy(x).to(device)
            m=tensor(a['morph'][ix]); c=tensor(a['context'][ix]); mask=tensor(a['beat_mask'][ix]); r=tensor(a['rr_shuffled' if arm==ARMS[0] else 'rr'][ix])
            key='beat_euc' if arm==ARMS[2] else 'beat_riem'; geo=tensor(a[key][fold,ix]); y=tensor(d['y4'][ix]); valid=tensor(d['m4'][ix])
            if train:
                scale=tensor(rng.normal(1,.025,(len(ix),1,12,1)).astype('float32')); shift=tensor(rng.normal(0,.005,(len(ix),1,12,1)).astype('float32'))
                m=m*scale+shift; c=c*scale+shift
            pred=model(m,c,r,mask,geo); loss=base.masked_loss(pred,y,valid)
            assert torch.isfinite(pred).all() and torch.isfinite(loss)
            if train: opt.zero_grad(); loss.backward(); opt.step()
            else: outs.append(pred.sigmoid().cpu().numpy())
    return None if train else np.concatenate(outs)

def smoke(d,a,dev):
    errors={}; ix=np.arange(8)
    for arm in ARMS:
        outputs=[]
        for _ in range(2):
            base.seed_all(101); net=Net(arm in ARMS[2:]).to(dev); opt=torch.optim.Adam(net.parameters(),lr=.001); rng=np.random.default_rng(101)
            step(net,opt,d,a,ix,arm,0,dev,rng); outputs.append(step(net,None,d,a,ix,arm,0,dev,rng))
        errors[arm]=float(np.max(np.abs(outputs[0]-outputs[1])))
    assert max(errors.values())==0.
    (OUT/'smoke_train.json').write_text(json.dumps({'passed':True,'replay_max_abs_error':errors,'finite':True})+'\n')

def full(d,a,dev):
    assert json.loads((OUT/'smoke_train.json').read_text())['passed']
    rows=np.flatnonzero(d['role']=='V'); pos={int(i):n for n,i in enumerate(rows)}
    pred={arm:np.full((len(rows),4),np.nan,np.float32) for arm in ARMS}; valpred={}; cuts={}; history={}
    for f,held in enumerate(base.HELD):
        assert str(a['fold_names'][f])==held
        tr=np.flatnonzero((d['source']!=held)&(d['role']=='T')); va=np.flatnonzero((d['source']!=held)&(d['role']=='V')); te=np.flatnonzero((d['source']==held)&(d['role']=='V'))
        cuts[held]={}; history[held]={}
        for arm in ARMS:
            base.seed_all(101); rng=np.random.default_rng(101); net=Net(arm in ARMS[2:]).to(dev); opt=torch.optim.Adam(net.parameters(),lr=.001); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,60)
            best=-1.; state=None; stale=0; hist=[]
            for epoch in range(60):
                step(net,opt,d,a,tr[rng.permutation(len(tr))],arm,f,dev,rng); sched.step()
                pv=step(net,None,d,a,va,arm,f,dev,rng); score=base.score(d['y4'][va],d['m4'][va],pv); hist.append(score)
                if score>best: best=score; state=copy.deepcopy(net.state_dict()); stale=0
                else: stale+=1
                if stale>=10: break
            net.load_state_dict(state); pv=step(net,None,d,a,va,arm,f,dev,rng); pt=step(net,None,d,a,te,arm,f,dev,rng)
            pred[arm][[pos[int(i)] for i in te]]=pt; valpred[held+'__'+arm]=pv; valpred[held+'__rows']=d['rows'][va]
            cuts[held][arm]=base.thresholds(d['y4'][va],d['m4'][va],pv); history[held][arm]=hist
            print(json.dumps({'held':held,'arm':arm,'epochs':len(hist),'best':best}),flush=True)
    assert all(np.isfinite(x).all() for x in pred.values())
    np.savez_compressed(OUT/'preds_seed101.npz',rows=d['rows'][rows],**pred,**valpred)
    (OUT/'thresholds_seed101.json').write_text(json.dumps(cuts,indent=2)+'\n'); (OUT/'training_history.json').write_text(json.dumps(history,indent=2)+'\n')
    print('BATCH_P_FULL_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--full',action='store_true'); args=p.parse_args()
    inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    uuid=dict(line.strip().split(', ',1) for line in inventory.splitlines())['1']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('1',uuid) and torch.cuda.is_available()
    d,a=setup(); dev=torch.device('cuda:0')
    if args.smoke: smoke(d,a,dev)
    if args.full: full(d,a,dev)
