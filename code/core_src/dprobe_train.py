"""Strong-baseline training through the frozen stable protocol, no old weights."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import stable_train
from dprobe_models import METHODS, make_model


def run(method,data_path,held,output,device,*,smoke=False,epochs=40,batch_size=128):
    if method not in METHODS: raise ValueError('unknown strong baseline')
    # Reuse the existing T/V/E training and scoring path; only model construction
    # and the accepted model IDs are replaced inside this process.
    old_model,old_ids=stable_train.StableModel,stable_train.STRUCTURES
    stable_train.StableModel=make_model; stable_train.STRUCTURES=METHODS
    try:
        result=stable_train.train_stable_task(method,data_path,held,output,device,smoke=smoke,epochs=epochs,batch_size=batch_size)
    finally:
        stable_train.StableModel=old_model; stable_train.STRUCTURES=old_ids
    out=Path(output)
    source={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('dprobe_models.py','dprobe_train.py','stable_train.py')}
    ckpt=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    ckpt['architecture']=method; ckpt['adaptation_source_sha256']=source
    torch.save(ckpt,out/'best.pt')
    result['architecture_adaptation']={'name':method,'upstream_commit':('f192e49e095708c038e4f430a41ad31fc4d3f8bd' if method.startswith('Ribeiro') else '952d115e83fb3a66d75c5858c702f8dd5eeb18b7'),
        'license':('MIT' if method.startswith('Ribeiro') else 'GPL-3.0'),'pretrained_weights':False,
        'input':'12 leads; 1000 frames, explicit validity mask','rr_inputs':7,'outputs':4,
        'adaptation':('1024 frames via 24 masked padding positions; filters 64/128/196/256/320; kernel 17, dropout .8; RR concatenated before four-output head' if method.startswith('Ribeiro') else 'single network, six modules, filters/bottleneck 32, kernels 40/20/10, residual every three, masked mean; RR concatenated before four-output head'),
        'paper_score_reproduction':False,'source_sha256':source}
    result['checkpoint_sha256']=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest()
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False,default=str))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=METHODS,required=True);p.add_argument('--data',required=True)
    p.add_argument('--fold',required=True);p.add_argument('--output',required=True);p.add_argument('--device',required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--epochs',type=int,default=40);p.add_argument('--batch-size',type=int,default=128)
    a=p.parse_args();run(a.method,a.data,a.fold,a.output,a.device,smoke=a.smoke,epochs=a.epochs,batch_size=a.batch_size)
