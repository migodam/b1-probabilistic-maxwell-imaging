"""Post-seal controls following the archived passivity and affine Fisher comparison.
A reciprocal Z parameterization and convex real PSD step, with 2 ohm regularization.
"""
import scipy.linalg as la
import numpy as np
import vvna as net,invert as v,design as d,hardware as h,instrument as ins
from vvna import R,C,unpack
def psd(x):
    w,V=la.eigh(x,check_finite=False)
    return (V*np.maximum(w,0))@V.T
def passive(z0,c,y):
    w=np.sqrt(c[2])[:,None]/h.SIG
    y0=h.block(z0,c)[0]
    z0=(z0+z0.T)/2
    x=np.zeros(78,complex);mu=1.;factor=1.+(R!=C);n=len(x)
    log=[];history=[];base=z0.real
    for i in range(32):
        z=z0+unpack(x);s,I=h.block(z,c)
        W=net.derivative(I)*np.repeat(w,10,axis=0)
        r=((s-y0-y)*w).ravel()
        obj=la.norm(r)**2+.25*la.norm(x)**2
        # Convex tangent step in absolute offset y with Re(z0+unpack(y)) PSD.
        g=W.conj().T@(W@x-r)+mu*x
        H=W.conj().T@W+(.25+mu)*np.eye(n)
        rho=3.
        M=np.block([[H.real,-H.imag],[H.imag,H.real]])
        M[np.arange(n),np.arange(n)]+=rho*factor
        lu=la.cho_factor(M,check_finite=False)
        t=z.real;dual=np.zeros_like(t)
        for j in range(160):
            b=g+rho*factor*(t-base-dual)[R,C]
            u=la.cho_solve(lu,np.r_[b.real,b.imag],check_finite=False)
            V=base+unpack(u[:n]).real
            old=t;t=psd(V+dual)
            dual+=V-t
            tol=max(la.norm(V-t),rho*la.norm(old-t))
            if tol<1.e-6:break
        trial=(t-base)[R,C]+1j*u[n:]
        snew=h.block(z0+unpack(trial),c)[0]
        cand=la.norm((snew-y0-y)*w)**2+.25*la.norm(trial)**2
        log.append([obj,cand,j+1,tol,mu])
        if cand<obj:
            x=trial;mu*=.4
            if obj-cand<1.e-8*max(obj,1.):break
        else:mu*=8.
    out=z0+unpack(x)
    assert np.linalg.eigvalsh(out.real)[0]>-1.e-9
    return out,np.array(log)
class Strong(v.Raw):
    def __init__(self,m,cfg,packet,j,cal,method):
        super().__init__(m,cfg,packet,j,cal,'S1')
        self.vv=[];self.trace=[]
        for k,(a,c) in enumerate(zip(self.models,self.cfg)):
            z0=a[0];y=self.y[k]
            if method=='affine':
                z,_,cost=net.network(z0,c,y)
                stats=[cost[1],0,0,0]
            else:
                z,log=passive(z0,c,y)
                stats=[len(log),log[:,2].sum(),log[-1,3],log[:,3].max()]
            s,I=h.block(z,c);w=np.sqrt(c[2])[:,None]/h.SIG
            W=net.derivative(I)*np.repeat(w,10,axis=0)
            Q,B=la.qr(W,mode='economic',check_finite=False)
            r=((s-self.s0[k]-y)*w).ravel()
            b=Q.conj().T@r if method!='passive' else np.zeros(78,complex)
            self.vv.append((z,B,b))
            self.trace.append([*stats,la.norm(r),np.linalg.eigvalsh(z.real)[0]])
    def evaluate(self,x):
        J,r,z,s,err=super().evaluate(x)
        return J,r+d.real(np.concatenate([a[2] for a in self.vv])),z,s,err
def run(e,k,cal,method):
    st=d.clock();m,c=v.build('VV',e,cal)
    pre=d.runtime(st)
    pkt=dict(np.load(ins.runpath('S1',e,k)))
    for j in range(len(pkt['y'])):
        dest=v.fitpath('VV',e,k,method,cal,j)
        if dest.exists():continue
        dest.parent.mkdir(exist_ok=True,parents=True)
        st=d.clock();problem=Strong(m,c,pkt,j,cal,method)
        fit=v.solve(problem,method,48)
        np.savez_compressed(dest,**fit,**d.runtime(st),setup_sec=pre['sec'],setup_cpu=pre['cpu'],limit=48,
            zvv=np.array([a[0] for a in problem.vv]),vlog=np.array(problem.trace))
        print(k,method,e,cal,j+1,fit['stop'],flush=True)
if __name__=='__main__':
    for k in ('new','confirm','old'):
        for method in ('corrected','affine','passive'):run('main',k,'empty',method)
    for e,cal in [('tol100','survey'),('tol100','empty'),('fine','known'),('fine','anchor'),('split','known')]:run(e,'new',cal,'corrected')

