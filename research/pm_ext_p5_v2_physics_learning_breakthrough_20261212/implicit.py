"""An unpaired continuous coordinate prior shared by the cavity and Fresnel.

No file I/O, measurement access, pretraining or target-specific state.  Each
call fits a fresh scalar coordinate field solely to a legal physical proposal.
The caller enforces the physical feasible set and audits any changed material.
"""
from math import pi, sqrt
from time import perf_counter
import numpy as np
import torch
from torch.nn.functional import silu


class ImplicitPrior:
    seed = 5121264
    width = 48
    steps = 64

    def __init__(self, n, upper, device='cpu'):
        self.n, self.upper, self.device = int(n), float(upper), torch.device(device)
        if self.n < 4 or not np.isfinite(self.upper) or self.upper <= 0:
            raise ValueError('Require a cubic grid n >= 4 and finite positive contrast bound')
        self.last = {}
        self.fitted = None
        with torch.inference_mode(False):
            r = (torch.arange(self.n, device=self.device, dtype=torch.float32)+.5)/self.n-.5
            xyz = torch.stack(torch.meshgrid(r,r,r,indexing='ij'),dim=-1).reshape(-1,3)
            self.features = self.encode(xyz)
            # Deterministic init without mutating the caller's global RNG.
            gen = torch.Generator(device='cpu').manual_seed(self.seed)
            sizes = (self.features.shape[1],self.width,self.width,1)
            self.initial = []
            for j,(i,o) in enumerate(zip(sizes,sizes[1:])):
                W = torch.randn(i,o,generator=gen,dtype=torch.float32)*((1.35 if j<2 else .25)/sqrt(i))
                self.initial.extend((W.to(self.device), torch.zeros(o,device=self.device,dtype=torch.float32)))
            self.nparams = sum(p.numel() for p in self.initial)

    def encode(self, xyz):
        # Coordinates in the unit cube centered at the origin.
        blocks = [2*xyz]
        for q in (.5,1.,min(2.,self.n*.33),min(4.,self.n*.42)):
            phase = (2*pi*q)*xyz
            gain = 1/sqrt(max(1.,q))
            blocks.extend((gain*torch.cos(phase),gain*torch.sin(phase)))
        return torch.cat(blocks,dim=-1)

    @staticmethod
    def forward(h,p):
        h1=silu(h@p[0]+p[1])
        h2=h1+silu(h1@p[2]+p[3])
        return (h2@p[4]+p[5]).flatten()

    @torch.no_grad()
    def sample(self, xyz):
        """Sample the last continuous field before mixing with the discrete proposal."""
        if self.fitted is None:
            raise RuntimeError('Call prox once before sampling')
        coord=torch.as_tensor(xyz,dtype=torch.float32,device=self.device)
        if coord.shape[-1]!=3:
            raise ValueError('Expected (...,3) normalized coordinates')
        out=self.forward(self.encode(coord.reshape(-1,3)),self.fitted)*self.scale
        return out.reshape(coord.shape[:-1]).clamp(0.,self.upper)

    def sync(self):
        if self.device.type=='cuda':
            torch.cuda.synchronize(self.device)
        elif self.device.type=='mps':
            torch.mps.synchronize()

    @torch.inference_mode(False)
    @torch.enable_grad()
    def prox(self,x,weight=None):
        """Return an edge-retaining proposal of the same shape/dtype/device as x.

        weight optionally supplies the nonnegative diagonal of the data curvature.
        No previous call is consulted, including when the prior object is reused.
        """
        self.sync()
        start=perf_counter()
        is_tensor=torch.is_tensor(x)
        if not (x.is_floating_point() if is_tensor else np.issubdtype(x.dtype,np.floating)):
            raise TypeError('The physical proposal must be floating real contrast')
        z=torch.as_tensor(x,device=self.device,dtype=torch.float32).detach().clone().reshape(-1)
        if z.numel()!=self.n**3 or not torch.isfinite(z).all():
            raise ValueError('Input must be a complete finite cube')
        z=z.clamp(0.,self.upper)
        scale=z.amax().clamp_min(.05)
        u=z/scale
        if weight is None:
            w=torch.ones_like(u)
        else:
            # np.diag can produce a read-only view. Make it writable before
            # torch.as_tensor to avoid exposing that storage to a tensor.
            if isinstance(weight,np.ndarray) and not weight.flags.writeable:
                weight=weight.copy()
            w=torch.as_tensor(weight,device=self.device,dtype=torch.float32).detach().clone().reshape(-1)
            if w.shape!=u.shape or not torch.isfinite(w).all() or torch.any(w<0):
                raise ValueError('Expected a nonnegative finite curvature for every cell')
            w=(w/w.mean().clamp_min(1e-18)).sqrt().clamp(.25,4.)
        # Empirical variance normalization retains sparse foreground in a large empty box.
        w=w*(1+2*u)
        w=w/w.sum()
        p=[a.clone().requires_grad_(True) for a in self.initial]
        m=[torch.zeros_like(a) for a in p]
        v=[torch.zeros_like(a) for a in p]
        for t in range(1,self.steps+1):
            out=self.forward(self.features,p)
            loss=(w*(out-u).square()).sum()
            grads=torch.autograd.grad(loss,p)
            lr=.009 if t<=40 else .003
            with torch.no_grad():
                for a,b,c,g in zip(p,m,v,grads):
                    b.mul_(.9).add_(g,alpha=.1)
                    c.mul_(.99).addcmul_(g,g,value=.01)
                    a.addcdiv_(b,c.sqrt().add_(1e-8),value=-lr*sqrt(1-.99**t)/(1-.9**t))
        with torch.no_grad():
            self.fitted=[a.detach() for a in p]
            self.scale=scale
            raw=self.forward(self.features,self.fitted)
            fitted=(scale*raw).clamp(0.,self.upper)
            # Positive mass correction and a smaller displacement near strong edges.
            fitted=(fitted*(z.sum()/fitted.sum().clamp_min(1e-12)).clamp(.5,2.)).clamp(0.,self.upper)
            cube=u.reshape((self.n,)*3)
            edge=torch.zeros_like(cube)
            for i in range(3):
                d=cube.diff(dim=i).square()
                edge.narrow(i,0,self.n-1).add_(d)
                edge.narrow(i,1,self.n-1).add_(d)
            mix=.12+.48/(1+edge.flatten()/(6*.15**2))
            y=(z+mix*(fitted-z)).clamp(0.,self.upper)
            if not torch.isfinite(y).all():
                raise ArithmeticError('Nonfinite implicit proposal')
            self.last=dict(steps=self.steps,seed=self.seed,width=self.width,parameters=self.nparams,
                           fit_weighted_mse=float((w*(raw-u).square()).sum()),
                           displacement=float(torch.linalg.vector_norm(y-z)),
                           relative_displacement=float(torch.linalg.vector_norm(y-z)/torch.linalg.vector_norm(z).clamp_min(1e-12)),
                           blend_mean=float(mix.mean()),device=str(self.device))
            y=y.reshape(x.shape)
            answer=y.to(device=x.device,dtype=x.dtype) if is_tensor else y.cpu().numpy().astype(x.dtype)
            self.sync()
            self.last['seconds']=perf_counter()-start
            return answer
