"""Safeguarded block Anderson type II, in the energy wave metric."""
from pathlib import Path
import csv,sys,os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
from time import perf_counter
import numpy as np
D=Path(__file__).resolve().parents[1]
P2=D.parent/'pm_ext_p2_fixedpoint_spectral_20261212'
sys.path.insert(0,str(P2))
def sync(xp):
    if xp is not np:xp.cuda.Stream.null.synchronize()
    return perf_counter()
def run(xp,x,g0,b,c,u,alpha,mem=6,limit=260):
    x,g0,b,c,u=map(xp.asarray,(x,g0,b,c,u))
    n,m=b.shape
    I=xp.eye(n,dtype=complex);ip=xp.eye(m,dtype=complex)
    g=g0-b@u@c
    X=(x*alpha)[:,None]
    rhs=X*b
    A=I-X*g;A0=I-X*g0
    norm=xp.linalg.norm
    den=norm(rhs)
    ref=xp.linalg.solve(A0,rhs)
    for kind in (['Z'] if mem>6 else ['Z','unit']):
        t0=sync(xp)
        z=(.20+1j)/xp.sqrt(1+x) if kind=='Z' else 1j*xp.ones_like(x)
        right=xp.linalg.inv(g+xp.diag(z))*xp.sqrt(z.imag)[None,:]
        left=(1j*xp.sqrt(z.imag))[:,None]/(1+z.conj()[:,None]*X)
        f=left*rhs
        d=(left*A)@right
        setup=sync(xp)-t0
        # Hermitian energy gap and field of values. Exclude spectrum cost from solver timing.
        hd=d.conj().T
        dd=hd@d
        H=d+hd
        lam=lambda x:float(xp.linalg.eigvalsh(x)[0])
        fov=lam(H)*.5
        gap=lam(H-dd)
        lo=lam(dd)
        hi=-lam(dd*(-1))
        meta=dict(shift=kind,fov=fov,gap=gap,smin2=lo,smax2=hi,setup_s=setup,eig_s=sync(xp)-t0-setup)
        print(meta,flush=True)
        start=sync(xp)
        hist=[];p=xp.zeros_like(f);r=f.copy()
        slips=0;adj=0;calls=0
        for k in range(limit+1):
            if k%4==0 or k in (1,2,limit):
                j=right@p
                r=left*(rhs-A@j)
                jo=xp.linalg.solve((ip-u@c@j).T,j.T).T
                ro=rhs-A0@jo
                loaded,physical,err,wr=map(float,(norm(rhs-A@j)/den,norm(ro)/den,norm(jo-ref)/norm(ref),norm(r)/norm(f)))
                ok=max(loaded,physical)<1e-8
                yield dict(**meta,step=k,mem=mem,loaded=loaded,physical=physical,current_error=err,
                    wave=wr,passed=int(ok),D_calls=calls,safeguard=slips,adj=adj,solve_s=sync(xp)-start)
                if ok or k==limit or not np.isfinite(loaded):break
            if hist:
                dr=xp.concatenate([v-r for u0,v in hist],axis=1)
                dp=xp.concatenate([u0-p for u0,v in hist],axis=1)
                a=dr.conj().T
                gram=a@dr
                w=xp.linalg.solve(gram+1e-12*xp.trace(gram).real/len(gram)*xp.eye(len(gram)),a@r)
                rp=r-dr@w
                pp=p-dp@w
                if float(norm(rp))>float(norm(r)):pp,rp=p,r
            else:pp,rp=p,r
            hist.append((p,r))
            if len(hist)>mem:hist.pop(0)
            v=d@rp;calls+=1
            pt,rt=pp+rp,rp-v
            # Keep Type II if it passes. Otherwise take an optimal scalar minimal
            # residual step. If it stagnates, take a scaled adjoint descent step.
            if float(norm(rt))>.999*float(norm(rp)):
                slips+=1
                t=xp.vdot(v,rp)/xp.vdot(v,v)
                pt,rt=pp+t*rp,rp-t*v
                if float(norm(rt))>.999*float(norm(rp)):
                    a=hd@rp
                    y=d@a
                    t=xp.vdot(a,a)/xp.vdot(y,y)
                    pt,rt=pp+t*a,rp-t*y
                    adj+=1;calls+=2
            p,r=pt,rt
def main():
    import cupy as cp,spectrum3d as sp
    dev=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    path=D.parents[1]/'.artifacts'/P2.name/'acquisition/vault'
    with Path(sys.argv[1]).open('x') as fd:
        writer=None
        for case in sp.EXTRA:
            fx=sp.Fixture(12,3.)
            with np.load(path/(case+'.npz')) as q:x,g,b,fft=sp.matrices(fx,q['x_projected'])
            for matched in (1,0):
                for row in run(cp,x,g,b,fx.port_factor*b.T,matched*fx._P,fx.alpha,*map(int,sys.argv[2:])):
                    row.update(device=dev,cupy=cp.__version__,case=case,matched=matched,n=len(x),fft_check=fft)
                    if writer is None:
                        writer=csv.DictWriter(fd,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);fd.flush()
                    if row['passed'] or row['step']%100==0:print(case,matched,row['shift'],row['step'],row['physical'],flush=True)
            cp.get_default_memory_pool().free_all_blocks()
if __name__=='__main__':main()
