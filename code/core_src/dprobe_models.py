"""Protocol-specific, randomly initialized strong ECG architecture adaptations.

Ribeiro-compatible structure derives from MIT-licensed ecg-age-prediction,
Copyright (c) 2021 Emilly M Lima and Antônio H Ribeiro. Permission is hereby
granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the Software), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify,
merge, publish, distribute, sublicense, and/or sell copies of the Software,
and to permit persons to whom the Software is furnished to do so, subject to
including this notice. THE SOFTWARE IS PROVIDED AS IS, WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE AND NONINFRINGEMENT; THE AUTHORS ARE NOT LIABLE FOR ANY CLAIM.

InceptionTime structure is adapted from hfawaz/InceptionTime (GPL-3.0);
retain its license and source attribution if this adaptation is distributed.
These are protocol adaptations, not pretrained models or paper-score replicas.
"""
import torch
import torch.nn.functional as F
from torch import nn

METHODS=('RibeiroResNet1D_RR','InceptionTimeSingle_RR')


def _mask(x, valid):
    return torch.where(valid, x, torch.zeros_like(x))


class _RibeiroBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__(); self.stride=stride
        self.c1=nn.Conv1d(cin,cout,17,padding=8,bias=False)
        self.b1=nn.BatchNorm1d(cout); self.drop1=nn.Dropout(.8)
        self.c2=nn.Conv1d(cout,cout,17,stride=stride,padding=(17-stride+1)//2,bias=False)
        self.b2=nn.BatchNorm1d(cout); self.drop2=nn.Dropout(.8)
        self.skip=nn.Conv1d(cin,cout,1,bias=False) if cin!=cout else nn.Identity()
    def forward(self,x,y,valid):
        x=_mask(self.drop1(F.relu(self.b1(self.c1(x)))),valid)
        x=self.c2(x)
        if self.stride>1:
            y=F.max_pool1d(y,self.stride,stride=self.stride)
            new_valid=F.max_pool1d(valid.float(),self.stride,stride=self.stride).bool()
        else: new_valid=valid
        y=self.skip(y); x=_mask(x+y,new_valid); y=x
        x=_mask(self.drop2(F.relu(self.b2(x))),new_valid)
        return x,y,new_valid


class RibeiroResNet1D_RR(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.ModuleDict({'first':nn.Conv1d(12,64,17,padding=8,bias=False),'bn':nn.BatchNorm1d(64),
            'blocks':nn.ModuleList([_RibeiroBlock(64,64,1),_RibeiroBlock(64,128,4),
                                    _RibeiroBlock(128,196,4),_RibeiroBlock(196,256,4),_RibeiroBlock(256,320,4)])})
        self.head=nn.Linear(320*4+7,4)
    def forward(self,d):
        valid=d['valid_samples'].bool().unsqueeze(1)
        x=_mask(d['x'],valid); x=F.pad(x,(0,24)); valid=F.pad(valid,(0,24),value=False)
        x=_mask(self.encoder['bn'](self.encoder['first'](x)),valid); y=x
        for block in self.encoder['blocks']: x,y,valid=block(x,y,valid)
        return self.head(torch.cat((x.flatten(1),d['rr']),dim=1))


class _InceptionModule(nn.Module):
    def __init__(self,cin):
        super().__init__()
        self.bottleneck=nn.Conv1d(cin,32,1,bias=False)
        self.convs=nn.ModuleList([nn.Conv1d(32,32,k,padding='same',bias=False) for k in (40,20,10)])
        self.pool_projection=nn.Conv1d(cin,32,1,bias=False)
        self.bn=nn.BatchNorm1d(128)
    def forward(self,x,valid):
        b=_mask(self.bottleneck(x),valid)
        parts=[_mask(c(b),valid) for c in self.convs]
        parts.append(_mask(self.pool_projection(F.max_pool1d(x,3,stride=1,padding=1)),valid))
        return _mask(F.relu(self.bn(torch.cat(parts,dim=1))),valid)


class InceptionTimeSingle_RR(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.ModuleDict({'layers':nn.ModuleList([_InceptionModule(12)]+[_InceptionModule(128) for _ in range(5)]),
                                    'shortcuts':nn.ModuleList([nn.Sequential(nn.Conv1d(12,128,1,bias=False),nn.BatchNorm1d(128)),
                                                               nn.Sequential(nn.Conv1d(128,128,1,bias=False),nn.BatchNorm1d(128))])})
        self.head=nn.Linear(128+7,4)
    def forward(self,d):
        valid=d['valid_samples'].bool().unsqueeze(1); x=_mask(d['x'],valid); residual=x
        for i,block in enumerate(self.encoder['layers']):
            x=block(x,valid)
            if i%3==2:
                x=_mask(F.relu(x+self.encoder['shortcuts'][i//3](residual)),valid); residual=x
        mean=(x*valid).sum(-1)/valid.sum(-1).clamp_min(1)
        return self.head(torch.cat((mean,d['rr']),dim=1))


def make_model(method):
    if method=='RibeiroResNet1D_RR': return RibeiroResNet1D_RR()
    if method=='InceptionTimeSingle_RR': return InceptionTimeSingle_RR()
    raise ValueError('unknown dprobe model')
