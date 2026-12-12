"""Complex128 block residual mixing on the exact P2 cropped Maxwell stencil."""
from pathlib import Path
import os,sys,csv
from time import perf_counter
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import numpy as np
D=Path(__file__).resolve().parents[1]
P2=D.parent/'pm_ext_p2_fixedpoint_spectral_20261212'
sys.path.insert(0,str(P2))
def sync(xp):
    if xp is not np: xp.cuda.Stream.null.synchronize()
    return perf_counter()

def run(xp,x,g0,b,c,u,alpha,methods):
    x,g0,b,c,u=map(xp.asarray,(x,g0,b,c,u))
    n,p=b.shape
    eye=xp.eye(n,dtype=g0.dtype)
    port=xp.eye(p,dtype=g0.dtype)
    X=(alpha*x)[:,None]
    rhs=X*b
    A0=eye-X*g0
    g=g0-b@u@c
    A=eye-X*g
    norm=xp.linalg.norm
    den=norm(rhs)
    start=sync(xp)
    ref=xp.linalg.solve(A0,rhs)
    direct_s=sync(xp)-start
    for method,limit,interval in methods:
        t0=sync(xp)
        z=1j*xp.ones_like(x,dtype=complex)
        if method.endswith('Z'):z=(.20+1j)/xp.sqrt(1+x)
        if method.endswith('small'):z=0.30*z
        if method!='block-I':
            K=g+xp.diag(z)
            M=xp.linalg.inv(K)*(1j*z.imag/(1+z.conj()*X[:,0]))[None,:]
        else:M=None
        j=xp.zeros_like(rhs)
        r=rhs.copy()
        block=method.startswith('block')
        scalar=method.startswith('scalar')
        if block:
            width=min(n,p*limit)
            Q=xp.empty((n,width),complex,order='F')
            H=xp.empty_like(Q)
            d=0
        if scalar:
            Q=xp.empty((n*p,12),complex,order='F');H=xp.empty_like(Q)
            d=0
        setup=sync(xp)-t0
        audit=0.
        rank=0
        for step in range(limit+1):
            if step%interval==0 or step in (1,2,limit):
                t1=sync(xp)
                r=rhs-A@j
                jo=xp.linalg.solve((port-u@c@j).T,j.T).T
                ro=rhs-A0@jo
                loaded,physical,err,worst,worstj=map(float,(norm(r)/den,norm(ro)/den,
                    norm(jo-ref)/norm(ref),xp.max(norm(ro,axis=0)/norm(rhs,axis=0)),
                    xp.max(norm(jo-ref,axis=0)/norm(ref,axis=0))))
                t2=sync(xp)
                audit+=t2-t1
                passed=max(loaded,physical)<1e-8
                yield dict(method=method,step=step,loaded=loaded,physical=physical,current_error=err,
                    worst=worst,worst_error=worstj,passed=int(passed),rank=rank,direct_s=direct_s,
                    setup_s=setup,iter_s=t2-t0-audit-setup,audit_s=audit,elapsed_s=t2-t0)
                if passed or step==limit or not np.isfinite(loaded) or loaded>1e8:break
            Z=M@r if M is not None else r
            Y=A@Z
            if block or scalar:
                if scalar:
                    Z=Z.reshape(-1,1);Y=Y.reshape(-1,1)
                    if d==12:d=0
                elif d==width:d=0
                if d:
                    qt=Q[:,:d].conj().T
                    for _ in range(2):
                        a=qt@Y
                        Y=Y-Q[:,:d]@a
                        Z=Z-H[:,:d]@a
                if scalar:
                    s=norm(Y)
                    Y=Y/s;Z=Z/s
                    k=1
                else:
                    # Orthogonalize the new 16-column block. Drop near-dependent directions.
                    w,V=xp.linalg.eigh(Y.conj().T@Y)
                    k=min(width-d,int(xp.sum(w>1e-12*w[-1])))
                    if not k:break
                    V=V[:,-k:]/xp.sqrt(w[-k:])
                    Y=Y@V;Z=Z@V
                    for _ in range(1):
                        L=xp.linalg.cholesky(Y.conj().T@Y)
                        R=xp.linalg.inv(L).conj().T
                        Y=Y@R;Z=Z@R
                Q[:,d:d+k]=Y;H[:,d:d+k]=Z
                d+=k
                rank=d
                coeff=Y.conj().T@(r.reshape(-1,1) if scalar else r)
                j+=(Z@coeff).reshape(j.shape)
                r-=(Y@coeff).reshape(r.shape)
            else:
                j+=Z
                r-=Y

def main():
    smoke='--smoke' in sys.argv
    if smoke:
        rng=np.random.default_rng(13)
        b=rng.standard_normal((59,4))*.03
        g=rng.normal(size=(59,59))*.01
        g=g+g.T+.6j*np.eye(len(g))
        methods=[(m,160,4) for m in ['DR','block-I','block-Z','block-DR','scalar-DR']]
        for r in run(np,np.ones(59),g,b,.1j*b.T,np.eye(4),1+.02j,methods):
            if r['passed'] or r['step']==160:print(r['method'],r['step'],r['physical'])
        return
    import cupy as cp, spectrum3d as sp
    dev=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    print(dev,cp.__version__)
    cp.linalg.inv(cp.eye(24,dtype=complex))
    path=D.parents[1]/'.artifacts'/P2.name/'acquisition/vault'
    out=Path(sys.argv[1])
    methods=[('block-DR',212,4),('block-I',212,4),('block-Z',212,4),
             ('block-small',212,4),('scalar-DR',800,8),('DR',2112,32)]
    with out.open('x') as fd:
        writer=None
        for case in sp.EXTRA:
            fx=sp.Fixture(12,3.)
            with np.load(path/(case+'.npz')) as q:x,g,b,fft=sp.matrices(fx,q['x_projected'])
            print(case,len(x),flush=True)
            for matched in (0,1):
                for row in run(cp,x,g,b,fx.port_factor*b.T,matched*fx._P,fx.alpha,methods):
                    row.update(device=dev,cupy=cp.__version__,case=case,matched=matched,n=len(x),fft_check=fft)
                    if writer is None:
                        writer=csv.DictWriter(fd,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);fd.flush()
                    if row['step']==0 or row['passed'] or row['step'] in (212,800,2112):
                        print(case,matched,row['method'],row['step'],row['physical'],round(row['elapsed_s'],3),flush=True)
            cp.get_default_memory_pool().free_all_blocks()
if __name__=='__main__':main()
