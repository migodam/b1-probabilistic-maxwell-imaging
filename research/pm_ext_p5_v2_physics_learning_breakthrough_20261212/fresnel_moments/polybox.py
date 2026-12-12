"""Euclidean box projection at fixed moments. Only NumPy and dimensionless cell centres."""
import numpy as np

SETTINGS=dict(monomials=["1","x","y","z","xx","xy","xz","yy","yz","zz"],
              svd_relative=1.e-12,absolute_hessian_cut=1.e-13,armijo_c=1.e-4,
              max_halving_trials=40,tolerance=1.e-12,max_newton=128,
              projection="box_moment_projection")


def rows(n):
    p=(2*np.arange(n,dtype=float)+1-n)/n
    x,y,z=np.meshgrid(p,p,p,indexing="ij")
    return np.stack((np.ones_like(x),x,y,z,x*x,x*y,x*z,y*y,y*z,z*z)).reshape(10,-1)


def project(z,proposal,A):
    """Return the feasible update, the dual in the original ten rows, and diagnostics."""
    cfg=SETTINGS
    assert z.shape==proposal.shape and A.shape==(10,z.size)
    support=np.flatnonzero(z)
    b=z.ravel()[support]
    v=proposal.ravel()[support]
    assert np.count_nonzero(proposal)==np.count_nonzero(v)
    cols=A[:,support]
    scale=max(1.,np.linalg.norm(b))
    mass=max(1.,b.sum())
    tol=cfg["tolerance"]
    diag=dict(rank=0,converged=False,iterations=0,backtracks=0,gradient_fallbacks=0,
              orthogonal_error=None,row_error=None,status="empty",free=0)
    if not b.size:
        diag.update(converged=True,orthogonal_error=0.,row_error=0.)
        return z.copy(),np.zeros(10),diag
    try:
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            U,s,Vt=np.linalg.svd(cols,full_matrices=False)
            rank=int(np.sum(s>s[0]*cfg["svd_relative"]))
            Q=Vt[:rank]
            t=Q@(b-v)
            diag.update(rank=rank,status="iteration_limit")
            for turn in range(cfg["max_newton"]+1):
                diag["iterations"]=turn
                a=v+Q.T@t
                y=np.clip(a,0.,7.)
                g=Q@(y-b)
                e=float(np.max(abs(g))/scale)
                m=float(np.max(abs(cols@(y-b)))/mass)
                free=(a>0.)&(a<7.)
                diag.update(orthogonal_error=e,row_error=m,free=int(np.sum(free)))
                if max(e,m)<=tol:
                    out=np.zeros_like(z)
                    out.ravel()[support]=y
                    dual=U[:,:rank]@(t/s[:rank])
                    diag.update(converged=True,status="solved")
                    return out,dual,diag
                if turn==cfg["max_newton"]:break
                F=Q[:,free]
                eig,W=np.linalg.eigh(F@F.T)
                w=W.T@g
                good=eig>cfg["absolute_hessian_cut"]
                w[good]/=eig[good]
                d=-(W@w)
                slope=float(g@d)
                direction=Q.T@d
                # Stable dual increment, using the exact integrated clipping remainder.
                step=1.
                for j in range(cfg["max_halving_trials"]):
                    new=a+step*direction
                    p=np.clip(new,0.,7.)
                    delta=p-y
                    change=step*slope+float((new-p)@delta+.5*(delta@delta))
                    if change<=cfg["armijo_c"]*step*slope:
                        t+=step*d
                        break
                    diag["backtracks"]+=1
                    step*=.5
                else:
                    t-=g
                    diag["gradient_fallbacks"]+=1
    except (np.linalg.LinAlgError,FloatingPointError) as error:
        diag["status"]=error.__class__.__name__
    # On non-convergence make no prior correction. Never accept an inexact projection.
    return z.copy(),np.zeros(10),diag
