"""One network for both arms. Resolution by degree is replaced by trace/8 for X."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from itertools import product,permutations
from resolution import basis

def p(x):return x/(1+x/3)

def cells(u):
    n,c=u.shape[:2]
    return u.reshape(n,c,12,2,12,2,12,2).permute(0,1,2,4,6,3,5,7).reshape(n,c,1728,8)

def volume(u):
    n,c=u.shape[:2]
    return u.reshape(n,c,12,12,12,2,2,2).permute(0,1,2,5,3,6,4,7).reshape(n,c,24,24,24)

def maps(lev,blind):
    assert tuple(lev.shape[1:])==(8,12,12,12)
    if blind:return lev.mean(1,keepdim=True).expand(-1,4,-1,-1,-1)
    return torch.cat([t.mean(1,keepdim=True) for t in torch.split(lev,[1,3,3,1],dim=1)],1)

class Corrector(nn.Module):
    def __init__(self):
        super().__init__()
        W=basis()
        ops=np.stack([z@z.T for z in np.split(W,[1,4,7],axis=1)])
        assert np.max(abs(ops.sum(0)-np.eye(8)))<1.e-13
        # All 256 entries are integer multiples of one eighth.
        self.register_buffer('P',torch.tensor(np.rint(ops*8)/8,dtype=torch.float32))
        def stage(c,d):
            return nn.Sequential(nn.Conv3d(c,d,3,padding=1),nn.SiLU(),
                                 nn.Conv3d(d,d,3,padding=1),nn.SiLU())
        self.a=stage(32,16);self.b=stage(16,24)
        self.deep=stage(24,24)
        self.merge=stage(48,16);self.detail=stage(32,16)
        self.final=nn.Conv3d(16,4,1)
        nn.init.normal_(self.final.weight,std=.02)
        nn.init.zeros_(self.final.bias)

    def parts(self,t):
        with torch.autocast(device_type=t.device.type,enabled=False):
            return volume(torch.matmul(cells(t.float()),self.P))

    def forward(self,t):
        x,h,v=t[:,:3].chunk(3,dim=1)
        lev=t[:,3:].clamp(0.,1.).sqrt()
        s=x.amax((2,3,4),keepdim=True).clamp_min(.15)
        u=x/s;f=h/s;w=v/s
        av=F.avg_pool3d(u,2)
        b=F.interpolate(av,scale_factor=2,mode='nearest')
        l=F.interpolate(av,scale_factor=2,mode='trilinear',align_corners=False)
        peak=F.max_pool3d(u,3,1,1)
        d=(w-f)
        g=self.parts(d)
        feat=torch.cat((u,f,w,x/5.5,p(x)/1.95,p(h)/1.95,p(v)/1.95,peak,
               (u-f)*3,d*3,u-b,u-l,d-F.avg_pool3d(d,3,1,1),
               f-F.avg_pool3d(f,3,1,1),w-F.avg_pool3d(w,3,1,1),peak-w,
               g*5,self.parts(f),lev,g*lev*10),dim=1)
        a=self.a(feat)
        z=self.b(F.avg_pool3d(a,2))
        y=self.deep(F.avg_pool3d(z,2))
        low=self.merge(torch.cat((z,F.interpolate(y,scale_factor=2,mode='nearest')),1))
        high=self.detail(torch.cat((a,F.interpolate(low,scale_factor=2,mode='nearest')),1))
        r=(peak*6).clamp(0,1)*torch.tanh(self.final(high).float())
        return h+s*self.parts(r).sum(1,keepdim=True)

def infer(net,t):
    stack=[]
    signs=[tuple(j for j,m in zip((2,3,4),sg) if m) for sg in product((0,1),repeat=3)]
    for perm in permutations((2,3,4)):
        a=t.permute(0,1,*perm)
        inv=tuple(2+perm.index(j) for j in (2,3,4))
        pred=net(torch.cat([a.flip(k) for k in signs],0)).chunk(8)
        stack.append(torch.stack([v.flip(k) for v,k in zip(pred,signs)]).mean(0).permute(0,1,*inv))
    return torch.stack(stack).mean(0).clamp(0,5.5)

def assemble(t,lev,blind):
    weights=maps(lev,blind)
    return torch.cat((t,F.interpolate(weights,scale_factor=2,mode='nearest')),1)

@torch.inference_mode()
def correct(root,x,h,v,lev,blind):
    arg='blind' if blind else 'full'
    saved=torch.load(root/'learn'/(arg+'.pt'),map_location='cpu',weights_only=True)
    assert saved['tag']==arg and saved['steps']==2400
    net=Corrector()
    net.load_state_dict(saved['weights'])
    net.eval().requires_grad_(False).cuda()
    t=np.stack((x,h,v))
    assert np.isfinite(t).all() and t.min()>=-1.e-10 and t.max()<=5.5+1.e-10
    u=torch.as_tensor(t,dtype=torch.float32,device='cuda').reshape(1,3,24,24,24)
    a=assemble(u,torch.as_tensor(lev[None],dtype=torch.float32,device='cuda'),blind)
    return infer(net,a).reshape(-1).double().cpu().numpy()
