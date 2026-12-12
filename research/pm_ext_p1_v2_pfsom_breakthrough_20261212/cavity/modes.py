"""Interface coordinates from two constrained minimum-energy extensions."""
import numpy as np
from scipy import linalg, sparse

def variance(M,rows):
    # a has one or two signed entries. Only diag and neighbour elements are used.
    f=linalg.cho_factor(M,check_finite=False)
    V=linalg.cho_solve(f,np.eye(len(M)),check_finite=False)
    v=np.sum((rows@V)*rows.toarray(),axis=1)
    if not np.all(v>0): raise ValueError('nonpositive material variance')
    return v

class Interface:
    def __init__(self,L,K,mode):
        self.L=sparse.csr_matrix(L)
        self.c=np.asarray(abs(self.L).max(axis=1).toarray()).ravel()
        self.A=sparse.diags(1/self.c)@self.L
        if mode=='root-unit':
            self.g=np.ones(self.A.shape[0])
            self.root=True
            return
        Q=(self.L.T@self.L).toarray()
        v0=variance(Q,self.A)
        v=variance(Q+K.T@K,self.A)
        g=np.maximum(0,1/v-1/v0)
        if mode=='root-diag':
            g=((self.A@K.T)**2).sum(axis=1)/self.A.getnnz(axis=1)**2
        if mode in ('avg','root-avg','root-med','root-perm'):
            rng=np.random.default_rng(20261212)
            for n in (1,2):
                idx=self.A.getnnz(axis=1)==n
                if mode=='root-med': g[idx]=np.median(g[idx])
                elif mode=='root-perm':g[idx]=rng.permutation(g[idx])
                else:g[idx]=g[idx].mean()
        self.g=g
        self.root=mode.startswith('root')
    def loss(self,x):
        d=self.A@x
        u=self.g*d*d
        if self.root: loss=2*d*d/(1+np.sqrt(1+u))
        else: loss=np.divide(np.log1p(u),self.g,out=d*d,where=self.g>0)
        return (self.c*self.c)@loss
    def local(self,x):
        w=1/(1+self.g*(self.A@x)**2)
        if self.root: w=np.sqrt(w)
        return (self.L.T@sparse.diags(w)@self.L).toarray(),0.
