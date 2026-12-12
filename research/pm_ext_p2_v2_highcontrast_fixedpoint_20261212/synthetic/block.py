"""Faster block residual minimization. Directions are built jointly over the 16 sources."""
from vie import *

def block_solve(grid,x,b,e,xa,fac,apply,tol,limit=36):
    nf,p,N=b.shape
    normb=grid.normb[:nf]
    q=t.empty((nf,p*limit,N),dtype=b.dtype,device=b.device)
    z=t.empty_like(q)
    r=b-apply(e)
    best=e.clone()
    rel=t.linalg.vector_norm(r,dim=-1,keepdim=True)/normb
    err=rel.amax((1,2),keepdim=True)
    active=err>tol*.5
    I=eye(p,t.complex64)[None]
    for j in range(limit):
        d=j*p
        # In row layout Y=A Z. Orthogonalize Y and apply the same map to Z.
        Z=r*fac
        Y=apply(Z)
        if d:
            Q=q[:,:d]
            U=z[:,:d]
            a=Y@Q.mH
            Y=Y-a@Q
            Z=Z-a@U
            if j>12:
                a=Y@Q.mH
                Y=Y-a@Q
                Z=Z-a@U
        # Cholesky QR with a small floor for numerically dependent directions.
        gram=Y@Y.mH
        floor=gram.diagonal(dim1=-2,dim2=-1).real.amax(1).clamp_min(1e-18)*1e-5
        L,info=t.linalg.cholesky_ex(gram+floor[:,None,None]*I)
        U=t.linalg.solve_triangular(L,I.expand(nf,p,p),upper=False)
        Y=U@Y
        Z=U@Z
        q[:,d:d+p]=Y
        z[:,d:d+p]=Z
        a=r@Y.mH
        e=t.where(active,e+a@Z,e)
        r=r-a@Y
        if j%4==3:
            rr=b-apply(e)
            rel=t.linalg.vector_norm(rr,dim=-1,keepdim=True)/normb
            trial=rel.amax((1,2),keepdim=True)
            best=t.where(trial<err,e,best)
            err=t.minimum(err,trial)
            active=err>tol*.67
            if not bool(active.any()): break
    return best
