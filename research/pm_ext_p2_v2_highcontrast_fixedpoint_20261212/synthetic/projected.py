"""Projected Levenberg–Marquardt step with a common scaled quadratic program."""
from vie import *

def consensus_qp(H,g,x,damp,iterations=56):
    """Scaled ADMM solves the local convex box QP. Retain a Cauchy-step lower bound."""
    A=H.clone()
    A.diagonal().add_(damp)
    scale=A.diagonal().clamp_min(1e-8).sqrt()
    D=scale.reciprocal()
    B=A*D[:,None]*D[None,:]
    rho=.10
    B.diagonal().add_(rho)
    C,info=t.linalg.cholesky_ex(B)
    inverse=t.cholesky_inverse(C)
    q=-(inverse@(D*g))
    R=rho*inverse
    dual=t.zeros_like(q)
    z=t.zeros_like(q)
    lo=-x*scale
    hi=(12-x)*scale
    for _ in range(iterations):
        y=q+R@(z-dual)
        w=1.6*y-.6*z+dual
        z=w.clamp(lo,hi)
        dual=w-z
    u=D*z
    fallback=(-g/A.diagonal()+x).clamp(0,12)-x
    coef=(-g@fallback/(fallback@(A@fallback)).clamp_min(1e-15)).clamp(0,1)
    d=fallback*coef
    return t.where(((2*g+A@u)@u < (2*g+A@d)@d),u,d)
