"""P4-v2 freq/mechanism.py evidence; real/vec from P4 c_freq/inverse.py."""
import numpy as np
from scipy.stats import chi2
def real(z):return np.concatenate((z.real,z.imag),axis=-1)
def vec(a,b):return (a@b[...,None])[...,0]
def rotate(v,t):
    h=v.shape[-1]//2
    c,s=np.cos(t)[...,None],np.sin(t)[...,None]
    return np.concatenate((c*v[...,:h]+s*v[...,h:],c*v[...,h:]-s*v[...,:h]),axis=-1)

def evidence(front,c,alpha_sweep=.001,gain=1.):
    I=np.arange(len(c))
    d=c.shape[-1]*(c.shape[-1]+1)
    h=d//2
    valid=front['valid']
    L=front['factor']
    b=front['mean']
    raw=real(c[:,*np.triu_indices(c.shape[-1])])
    offsets=np.array([0,-1,1])
    def residual(x):
        return vec(L,b-x)
    def scores(x):
        return np.where(valid,(residual(x)**2).sum(axis=-1),np.inf)
    med=np.array([np.median(scores(np.roll(raw,s,axis=0)[:,None,:]).min(axis=1)[1:-1]) for s in offsets])
    best=1+med[1:].argmin()
    shift_score=min(med[0]/(2*d),med[0]/(4*max(med[best],1e-30)))
    shift=int(offsets[best]) if shift_score>1 else 0
    absent=(I-shift<0)|(I-shift>=len(I))
    shifted=np.roll(raw,shift,axis=0)[:,None,:]
    q0=scores(shifted)
    # Profile in the measured real/imaginary plane. R(-t)y = cos(t)y - sin(t) iy.
    rho=np.broadcast_to(shifted,b.shape)
    cosine=(b*rho).sum(axis=-1)
    sine=(b[...,:h]*rho[...,h:]-b[...,h:]*rho[...,:h]).sum(axis=-1)
    t=np.clip(np.arctan2(sine,cosine),-np.pi/4,np.pi/4)
    for _ in range(8):
        y=rotate(rho,t)
        a=vec(L,np.concatenate((y[...,h:],-y[...,:h]),axis=-1))
        slope=(residual(y)*a).sum(axis=-1)
        dt=slope/np.maximum((a*a).sum(axis=-1),1e-30)
        t=np.clip(t+dt,-np.pi/4,np.pi/4)
    q1=scores(rotate(rho,t))
    j0=q0.argmin(axis=1)
    j1=q1.argmin(axis=1)
    u0=q0[I,j0]
    u1=q1[I,j1]
    alpha=alpha_sweep/len(I)
    threshold0=gain*chi2.isf(alpha,d)
    threshold1=gain*chi2.isf(alpha,1)
    phase_score=np.minimum(u0/threshold0,np.maximum(0.,u0-u1)/threshold1)
    phase_score[(u1>threshold0)|absent]=0
    jump=phase_score>1
    fallback=(u0>threshold0)&~jump&~absent
    phase=np.where(jump,t[I,j1],0)
    order=np.where(jump,j1,j0)
    order[absent|fallback]=0
    return dict(shift=shift,shift_score=shift_score,offset_scores=med,jump=jump,phase=phase,
                score=phase_score,e0=u0,e1=u1,absent=absent,drop=fallback,index=order,
                thresholds=np.array([threshold0,threshold1]))

