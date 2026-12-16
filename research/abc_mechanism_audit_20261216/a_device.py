"""Instrumented local linearization. All user data stay on this machine."""
import os,sys,platform,json,time as tm,resource,itertools
from pathlib import Path
import numpy as np
ROOT=Path(os.environ.get('ABC_A',Path.cwd()));IN=ROOT/'input';OUT=ROOT/'run'
sys.path[:0]=[str(IN),str(IN/'source'),str(IN/'source/vpd_evidence')]
import design as de
import compare as en
import optimizer as op
from fast import *
assert Path(en.__file__).resolve()==IN/'source/vpd_evidence/compare.py'
assert Path(op.__file__).resolve()==IN/'source/optimizer.py'
OUT.mkdir(exist_ok=True,parents=True)
def gpu():
    return dict(device=t.cuda.get_device_name() if DEVICE=='cuda' else platform.machine(),torch=t.__version__,cuda=t.version.cuda,
        numpy=np.__version__,py=platform.python_version(),gpu_mb=t.cuda.max_memory_allocated()/1e6 if DEVICE=='cuda' else 0.,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024))
def key(b,r):return f'yee_{b}_cal_{r}'
def name(b,r,m):return key(b,r)+'_'+m
def write(out,**kw):
    out.with_suffix('.json').write_text(json.dumps(dict(**gpu(),**kw)))
def setup(b,held=False):
    de.set_box(de.L0);ix=de.IX[b]
    f=de.freq(de.L0)*de.R[ix if held else ix[:-1]]
    return System([de.fld.build(8,300,f=f)],f) if held else en.calibrated(300,f,8)
class Pair(en.Matched):
    """Dynamic vector residual and acceptance in BOTH arms. Only the right tangent changes."""
    refresh=False
    def reduced(self,st):
        if not self.refresh or not self.h:return super().reduced(st)
        tr,L=D(st.T,self.h)
        R=D(self.target.squeeze(2),self.h)[1]
        scale=self.scale.squeeze(2)
        y=pair((tr-self.goal.squeeze(2))*scale)
        p=(st.W@L.mT).unflatten(-2,(-1,3));v=(st.W@R).unflatten(-2,(-1,3))
        J=t.einsum('bfnki,bfnkj->bfnij',p,v)*(scale*self.sys.alpha).unsqueeze(2)
        J=J.movedim(2,-1).flatten(1,3)
        return t.cat((J.real,J.imag),1),t.cat((y.real,y.imag),1),st.error
def begin():
    sync()
    if DEVICE=='cuda':t.cuda.reset_peak_memory_stats()
    return tm.perf_counter()
def cpu(x):return x.detach().cpu().numpy()
def details(H,g,x,lam):
    """Same mixed precision solves as proj. Retain the free step, clamp, alternative, and trust scale."""
    d=H.diagonal(dim1=-1,dim2=-2)
    reg=d.mean(-1).clamp_min(1.e-12)*lam
    a=H+t.diag_embed(reg[:,None].expand_as(g))
    def update(aa,rhs):return (inv(aa.float()).double()@rhs[...,None]).squeeze(-1)
    free=-update(a,g)
    at=((x+free<0)&(g>0))|((x+free>12)&(g<0))
    u=t.where(at,(x+free).clamp(0,12)-x,0.)
    aa=t.where(at[:,:,None]|at[:,None,:],0.,a)+t.diag_embed(at.double())
    p=u-update(aa,t.where(at,0.,g+(a@u[...,None]).squeeze(-1)))
    p=(x+p).clamp(0.,12.)-x
    w=(x-g/(d+reg[:,None])).clamp(0.,12.)-x
    def opt(v):
        num=-(v*g).sum(-1);den=(v*(a@v[...,None]).squeeze(-1)).sum(-1)
        tt=(num/den.clamp_min(1e-28)).clamp(0,1)
        return tt,tt*(num-.5*tt*den)
    st,q=opt(p);sw,z=opt(w);use=q>=z
    scale=t.where(use,st,sw)
    step=t.where(use[:,None],p,w)*scale[:,None]
    actual=op.proj(H,g,x,lam)
    assert (step-actual).abs().max().item()<1e-10
    return dict(gradient=2*g,free=free,projected=p,diagonal=w,step=step,reg=reg,scale=scale,used=use,active=at.double().mean(-1),damping=lam)
