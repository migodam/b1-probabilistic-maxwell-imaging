"""Core LU with repeated exact weak-current corrections, and subsequent full-domain audit."""
from vie import *

def split_solve(grid,x,b,warm,xa,tol):
    nf=len(b)
    count=int((x>.07).sum())
    if count>875 or count==0: return None
    ids=t.nonzero(x.repeat(3)>.07).ravel()
    chi=xa[...,ids]
    weak=xa.clone()
    weak[:,:,ids]=0
    systems=[]
    for i in range(nf):
        sub=grid.finite_matrix(i)[ids[:,None],ids[None,:]]
        A=-sub*chi[i]
        A.diagonal().add_(1)
        lu,piv,info=t.linalg.lu_factor_ex(A)
        systems.append((lu,piv))
    y=warm
    for k in range(6):
        j=weak*y
        rhs=(b+grid.green(j))[:,:,ids]
        for i,(lu,piv) in enumerate(systems):
            j[i,:,ids]=chi[i]*t.linalg.lu_solve(lu,piv,rhs[i].mT).mT
        y=b+grid.green(j)
        if k in (2,4):
            r=(y-b-grid.green(xa*y))
            rel=t.linalg.vector_norm(r,dim=-1,keepdim=True)/grid.normb[:nf]
            if bool((rel<tol).all()): break
    return y
