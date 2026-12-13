"""Post-freeze non-ideal stress. Full coherent feedback and a shunt branch circuit."""
import numpy as np
import design as d,hardware as h,model
def termination(f,codes,route,t,c_pf=.15,Q=50):
    l,ix=h.states(f,codes,route,Q)
    active=np.zeros_like(l.real,dtype=bool)
    ids=np.arange(len(ix))[:,None]
    active[ids,ix]=True
    branch=h.components(f,Q)
    use=np.argmin(np.abs(l.imag[:,:,None]-branch.imag),2)
    if c_pf:
        zoff=branch-1.5+1/(1j*2*np.pi*f*c_pf*.001)
        yo=np.sum(1/zoff)-1/zoff[use]
    else:yo=np.zeros_like(l)
    u=1/(1+l*yo)
    g=u[ids,ix]
    constant=1-100*(yo*u)[ids,ix]
    return l*u,ix,g,constant
def extended(name,f,c_pf=.15,db=None):
    codes,r,w=h.plan(name,f)
    loss=(.4 if f<=3 else .5) if db is None else db
    t=10**(-loss/20) if name=='S3' else 1.
    l,ix,g,C=termination(f,codes,r,t,c_pf)
    return l,ix,w,t,g,C
def solve(z,cfg):
    l,ix,w,t,g,C=cfg
    B=h.I[ix].transpose(0,2,1)
    currents=2*np.sqrt(50)*np.linalg.solve(z[None]+l[:,:,None]*h.I,B*g[:,None,:])
    s=C[:,:,None]*np.eye(4)-np.sqrt(50)*g[:,:,None]*(B.transpose(0,2,1)@currents)
    return s*t**2,currents*t
def check():
    rows=[]
    import stage
    from pathlib import Path
    import json
    target=json.loads((d.DATA/'frozen_layout.json').read_text())['chosen']
    for name in ['S1','S2','S3']:
        for f in h.FS:
            a=model.model('S1' if name=='S1' else 'S2',f)
            z=a[0];zb=stage.cal('S1' if name=='S1' else target,f)[1]
            c,r,w=h.plan(name,f)
            s0,j0=solve(z,extended(name,f,0,.45))
            s,i=h.block(z,h.config(name,f));assert d.rel(h.upper(s0),s)<1e-12 and d.rel(i,j0)<1e-12
            for cp in [0,.015,.05,.1,.15]:
                cfg=extended(name,f,cp)
                S,J=solve(z,cfg)
                L,ix=h.states(f,c,r)
                # Independent Kirchhoff check at the 12 strip feed nodes.
                y=1/cfg[0]-1/L
                current=J+y[:,:,None]*(z@J)
                rhs=h.I[ix].transpose(0,2,1)*2*np.sqrt(50)*cfg[3]
                err=d.rel(z@J+L[:,:,None]*current,rhs)
                s2=cfg[3]**2*np.eye(4)-np.sqrt(50)*cfg[3]*h.I[ix]@current
                assert d.rel(S,s2)<1e-12 and err<1e-12
                sig=h.upper(solve(zb,cfg)[0]-S)
                pball=np.sum(w[:,None]*abs(sig)**2)/200
                jac=d.jac(a[1],J,a[-1])*np.repeat(np.sqrt(w),10)[:,None]/h.SIG
                sv=d.la.svdvals(d.real(jac))*.1*np.sqrt(512)
                rows.append(dict(arm=name,f=f,Coff=cp,ball=10*np.log10(pball),rank=int(sum(sv>=1)),maxS=np.linalg.svd(S,compute_uv=False).max(),kcl=err,remin=cfg[0].real.min()))
            del a
    d.table(d.DATA/'pin_sweep.csv',rows)
if __name__=='__main__':check()

