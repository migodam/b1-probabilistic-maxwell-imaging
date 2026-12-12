"""A signed-permutation equivariant 12/6/3 grid CNN with a physical proposal input."""
from ports import *
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1)
class Shell(nn.Module):
    """One trainable matrix per orbit of cubic face, edge, corner or center offsets."""
    def __init__(self,a,b):
        super().__init__()
        t=torch.arange(-1,2)**2
        shells=t[:,None,None]+t[None,:,None]+t[None,None,:]
        basis=F.one_hot(shells,num_classes=4).float().reshape(-1,4).T
        self.register_buffer('basis',basis/torch.sqrt(basis.sum(1,keepdim=True)))
        self.w=nn.Parameter(torch.randn(b,a,4)/np.sqrt(4*a))
        self.b=nn.Parameter(torch.zeros(b))
    def forward(self,x):
        return F.conv3d(x,(self.w@self.basis).reshape(*self.w.shape[:2],3,3,3),self.b,padding=1)
class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.skip=nn.Conv3d(a,b,1) if a!=b else nn.Identity()
        self.local=nn.Sequential(Shell(a,b),nn.GroupNorm(4,b),nn.SiLU(),Shell(b,b),nn.GroupNorm(4,b))
    def forward(self,x):return F.silu(self.skip(x)+self.local(x))
def up(x):
    return F.interpolate(x,scale_factor=2.,mode='trilinear',align_corners=False)
class CurrentNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('scale',torch.ones(1,12,1,1,1))
        self.a=Block(15,16)
        self.b=Block(16,24)
        self.c=Block(24,32)
        self.d=Block(56,24)
        self.e=Block(40,16)
        self.head=nn.Sequential(Shell(16,12),nn.SiLU(),nn.Conv3d(12,3,1))
    def forward(self,h,u,mode):
        x=torch.cat([h/self.scale,u,mode,torch.sqrt(u+1e-5)],1)
        a=self.a(x)
        b=self.b(F.avg_pool3d(a,2))
        c=self.c(F.avg_pool3d(b,2))
        d=self.d(torch.cat([b,up(c)],1))
        h=self.head(self.e(torch.cat([a,up(d)],1)))
        # Independent occupancy, amplitude and smooth correction at the boundary.
        raw=h[:,:1]-2.
        amplitude=5.5*torch.sigmoid(h[:,1:2])
        soft=amplitude*torch.sigmoid(raw)
        ref=soft+mode*.5*u
        out=(1-mode)*soft+mode*(.5*soft+.5*u+.3*torch.tanh(h[:,2:3]))
        return torch.clamp(out,0,5.5),raw,amplitude
def to_tensor(x,device):
    return torch.as_tensor(x,dtype=torch.float32,device=device)
def load_net(checkpoint,device='mps'):
    net=CurrentNet()
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    return net.to(device).eval()
@torch.inference_mode()
def propose(net,z,u=None):
    device=next(net.parameters()).device
    h=to_tensor(z[None],device)
    base=to_tensor(np.zeros((1,1,12,12,12)) if u is None else u.reshape(1,1,12,12,12),device)
    mode=torch.full_like(base,int(u is not None))
    y,logit,amp=net(h,base,mode)
    return tuple(a.cpu().numpy().reshape(12,12,12).astype(float) for a in [y,logit,amp])
