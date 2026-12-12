"""Shared volume estimator. All learned arms receive the identical physical trial."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from itertools import product,permutations

def p(x):
    return x/(1+x/3)

class Corrector(nn.Module):
    def __init__(self):
        super().__init__()
        def stage(c,d):
            return nn.Sequential(nn.Conv3d(c,d,3,padding=1),nn.SiLU(),
                                 nn.Conv3d(d,d,3,padding=1),nn.SiLU())
        self.a=stage(16,16);self.b=stage(16,24)
        self.deep=stage(24,24)
        self.merge=stage(48,16);self.detail=stage(32,16)
        self.final=nn.Conv3d(16,1,1)
        nn.init.normal_(self.final.weight,std=.02)
        nn.init.zeros_(self.final.bias)
    def forward(self,t):
        x,h,v=t.chunk(3,dim=1)
        s=x.amax((2,3,4),keepdim=True).clamp_min(.15)
        u=x/s;f=h/s;w=v/s
        av=F.avg_pool3d(u,2)
        b=F.interpolate(av,scale_factor=2,mode='nearest')
        l=F.interpolate(av,scale_factor=2,mode='trilinear',align_corners=False)
        peak=F.max_pool3d(u,3,1,1)
        d=(w-f)
        feat=torch.cat((u,f,w,x/5.5,p(x)/1.95,p(h)/1.95,p(v)/1.95,peak,
               (u-f)*3,d*3,u-b,u-l,d-F.avg_pool3d(d,3,1,1),
               f-F.avg_pool3d(f,3,1,1),w-F.avg_pool3d(w,3,1,1),peak-w),dim=1)
        a=self.a(feat)
        z=self.b(F.avg_pool3d(a,2))
        y=self.deep(F.avg_pool3d(z,2))
        low=self.merge(torch.cat((z,F.interpolate(y,scale_factor=2,mode='nearest')),1))
        high=self.detail(torch.cat((a,F.interpolate(low,scale_factor=2,mode='nearest')),1))
        return h+s*(peak*6).clamp(0,1)*torch.tanh(self.final(high).float())

def infer(net,t):
    # Reynolds average on signed permutations, returning to the input grid.
    stack=[]
    signs=[tuple(j for j,m in zip((2,3,4),sg) if m) for sg in product((0,1),repeat=3)]
    for perm in permutations((2,3,4)):
        a=t.permute(0,1,*perm)
        inv=tuple(2+perm.index(j) for j in (2,3,4))
        pred=net(torch.cat([a.flip(k) for k in signs],0)).chunk(8)
        stack.append(torch.stack([v.flip(k) for v,k in zip(pred,signs)]).mean(0).permute(0,1,*inv))
    return torch.stack(stack).mean(0).clamp(0,5.5)

@torch.inference_mode()
def correct(root,x,h,v,arm):
    arg={'A':'transfer','X':'direct','L':'image','V':'full','RAW':'transfer','CAL':'transfer'}[arm]
    if arm=='V':root=root.parent/'trajectory'
    saved=torch.load(root/'learn'/(arg+'.pt'),map_location='cpu',weights_only=True)
    assert saved['tag']==arg and saved['steps']==(2000 if arm=='V' else 1200)
    net=Corrector()
    net.load_state_dict(saved['weights'])
    net.eval().requires_grad_(False).cuda()
    t=np.stack((x,h,v))
    assert np.isfinite(t).all() and t.min()>=-1.e-10 and t.max()<=5.5+1.e-10
    u=torch.as_tensor(t,dtype=torch.float32,device='cuda').reshape(1,3,24,24,24)
    return infer(net,u).reshape(-1).double().cpu().numpy()
