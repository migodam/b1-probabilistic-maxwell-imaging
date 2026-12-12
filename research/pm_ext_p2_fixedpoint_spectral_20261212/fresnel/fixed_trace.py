"""Matched incident wave, trained material, and recovered original propagation."""
import numpy as np

def probe(b,x,arm,reference,t,cap=160):
    # The first training source and every virtual mode. No fit updates.
    E=b.e[:,:1]; F=np.c_[E,b.B]; xc=x.repeat(3)[:,None]
    Y0=np.linalg.solve(np.eye(len(xc))-xc*b.g,xc*E)
    J=np.zeros_like(F);Upsi=J.copy();psi=J.copy(); W=F
    gamma=.5
    s=(1+1j*gamma*xc)/(1-1j*gamma*xc)
    beta={'Born':0.,'CIE':.5,'CIE6':6.,'DR':0.}[arm]
    R=xc/(1+beta*xc)
    rows=[]
    n=np.linalg.norm
    for i in range(1,cap+1):
        if arm=='DR':
            psi=.5*(psi+(s-1)*F+s*Upsi)
            Upsi=b.U@psi
            J=(psi-Upsi)/(2j*gamma)
            W=F+.5*(psi+Upsi)
        else:
            J=R*(W+beta*J)
            W=F+b.gv@J
        Y=J[:,:1]; cond=1.
        if b.B.shape[1]:
            V=J[:,1:]
            small=np.eye(b.B.shape[1])-1j*b.B.T@V
            cond=np.linalg.cond(small)
            Y=Y+V@np.linalg.solve(small,1j*b.B.T@Y)
        orig=n(Y-xc*(E+b.g@Y))/n(xc*E)
        err=n(Y-Y0)/n(Y0)
        loaded=n(J-xc*W)/n(xc*F)
        stop='target' if max(loaded,orig)<1e-8 else 'growth' if max(loaded,orig)>1e8 else 'cap' if i==cap else ''
        rows.append(dict(target=t,arm=arm,reference=reference,step=i,loaded=loaded,original=orig,
                         current_error=err,schur_condition=cond,stop=stop))
        if stop:break
    return rows
