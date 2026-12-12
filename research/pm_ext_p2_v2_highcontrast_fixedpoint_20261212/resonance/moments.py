"""Exact cell integrals of the finite PEC mode products in a cosine moment basis."""
from pathlib import Path
import sys,os
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cavity'))
from model import *
HERE=Path(__file__).resolve().parent
from scipy.sparse import coo_matrix
from itertools import product
ROOT=BASE.parent/'resonance'
def catalog(extra):
    trans=[];grad=[]
    for ix in np.ndindex(6,6,6):
        idx=np.array(ix,dtype=int)
        if np.count_nonzero(idx)<2:continue
        k=idx/L;u=k/norm(k)
        if np.all(idx):
            d=np.cross(u,[1.,0.,0.]);d/=norm(d)
            pol=[d,np.cross(u,d)]
            grad.append((norm(k),idx,u))
        else:pol=[(idx==0).astype(float)]
        for b in pol:trans.append((norm(k),idx,b))
    t=sorted(trans,key=lambda r:r[0])[:20+extra]
    g=sorted(grad,key=lambda r:r[0])[:6+extra]
    lam=np.r_[[(1.5*k)**2 for k,_,_ in t],np.zeros(len(g))]
    idx=np.stack([s[1] for s in t+g])
    pol=np.stack([s[2]*np.sqrt(np.prod(np.where(s[1]==0,1.,2.)/L)) for s in t+g])
    return lam,idx,pol
class Cosine:
    """For a density x on [-1/2,1/2]^3, V=E*int x(u) prod cos(pi*k*(1/2+box*u/L))du."""
    def __init__(self,k=114):
        assert k>=26 and (k-26)%2==0
        self.k=k
        self.lam,idx,pol=catalog((k-26)//2)
        assert len(idx)==k
        self.shape=tuple(2*idx.max(0)+1)
        self.i,self.j=i,j=np.triu_indices(k)
        u=idx[i];v=idx[j]
        coeff=pol[i]*pol[j]*(BOX**3/8.)
        inds=[];values=[]
        for signs in product([1,-1],repeat=3):
            s=np.array(signs,dtype=int)
            # cos-cos contributes + on both branches; sin-sin is negative on the sum.
            inds.append(np.ravel_multi_index(abs(u+v*s).T,self.shape))
            values.append(coeff@(np.prod(s)*s))
        a=coo_matrix((np.concatenate(values),(np.tile(np.arange(len(i)),8),np.concatenate(inds))),
                     shape=(len(i),np.prod(self.shape))).tocsr()
        a.eliminate_zeros()
        self.used=np.unique(a.indices)
        self.harm=np.stack(np.unravel_index(self.used,self.shape),axis=1)
        self.map=a[:,self.used].tocsr()
        self.adj=self.map.T.tocsr()
        self.mapfull=a
        self.adjfull=a.T.tocsr()
        self.weights=1.+(i!=j).astype(float)
        self.cells={}
    def cell(self,n,rule='exact'):
        if (n,rule) in self.cells:return self.cells[n,rule]
        tables=[]
        for j,size in enumerate(self.shape):
            omega=np.arange(size)*np.pi
            theta=.5+BOX/L[j]*((np.arange(n)+.5)/n-.5)
            sinc=np.sinc(omega*BOX/(2*np.pi*L[j]*n)) if rule=='exact' else np.ones_like(omega)
            if rule=='xyz3':
                sinc=(1+2*np.cos(omega*BOX/(3*L[j]*n)))/3
            if rule not in ('point','xyz3','exact'):raise ValueError(rule)
            tables.append(np.ascontiguousarray(np.cos(np.outer(omega,theta))*(sinc/n)[:,None]))
        self.cells[n,rule]=tables
        return tables
    def full(self,v):
        r=np.empty((self.k,self.k),dtype=v.dtype)
        r[self.i,self.j]=r[self.j,self.i]=v
        return r
    @staticmethod
    def project(a,b,c,x):
        # Contractions of three small one-dimensional tables.
        t=a@x.reshape(a.shape[1],-1)
        t=t.reshape(a.shape[0],b.shape[1],c.shape[1])
        return (b@t@c.T).ravel()
    def material(self,x,n,rule='exact'):
        y=self.project(*self.cell(n,rule),x)
        return self.full(self.mapfull@y)
    def transpose(self,A,n,rule='exact'):
        # Real Frobenius inner product, accepts non-symmetric upstream gradients.
        w=(A[self.i,self.j]+A[self.j,self.i])*(self.weights*.5)
        return self.project(*(t.T for t in self.cell(n,rule)),self.adjfull@w)
def test():
    rng=np.random.default_rng(29056)
    out=[]
    for k in [26,70,114]:
        op=Cosine(k);n=4
        x=rng.uniform(.2,9.,n**3)
        A=rng.normal(size=(k,k))
        for rule,r in [('point',1),('xyz3',3)]:
            phi,lam=basis(n*r,(k-26)//2)
            ref=aggregate(phi,n).reshape(len(x),-1)
            exact=(x@ref).reshape(k,k)
            err=norm(op.material(x,n,rule)-exact)/norm(exact)
            assert np.array_equal(op.lam,lam) and err<3e-14
            print('modal transfer',k,rule,len(op.used),err)
            out.append(dict(k=k,basis=len(op.used),rule=rule,relative=err))
        analytic=op.material(x,n)
        ad=op.transpose(A,n)
        err=abs(x@ad-np.sum(analytic*A))/max(abs(x@ad),1.)
        assert err<1e-12
        out.append(dict(k=k,basis=len(op.used),rule='exact_adjoint',relative=err))
        # A constant must be independent of the grid used to represent it.
        const=op.material(np.ones(n**3),n)
        err=norm(const-op.material(np.ones(1),1))/norm(const)
        assert err<1e-13
        out.append(dict(k=k,basis=len(op.used),rule='exact_constant',relative=err))
    save_csv(ROOT/'moment_check.csv',out)
if __name__=='__main__':test()
