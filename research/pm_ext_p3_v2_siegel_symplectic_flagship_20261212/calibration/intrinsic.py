# P3 parent calibration/geometry.py. Retain the intrinsic update and analytic products.
"""Right-Cayley calibration at N^T J N = -2J. No labels, archived fits or truth here."""
import numpy as np
from numpy.linalg import inv, norm, solve
from scipy.sparse.linalg import LinearOperator, lsmr
from scipy.linalg import lstsq
from parent_array import joint_diag_eigenvectors
from collections import namedtuple
Chart = namedtuple("Chart", "a k q")


def T(x):
    return x.swapaxes(-1,-2)


def sym(x):
    return (x+T(x))/2


def J(n):
    I=np.eye(n)
    Z=np.zeros_like(I)
    return np.block([[Z,I],[-I,Z]])


def blocks(x):
    n=x.shape[-1]//2
    return x[:n,:n], x[:n,n:], x[n:,:n], x[n:,n:]


def chart_matrix(chart):
    a,k,q=chart.a, chart.k, chart.q
    c=inv(k.T)
    return np.sqrt(2.)*np.block([[a@c,a@c@q+k],[c,c@q]])


def matrix_chart(M):
    A,_,C,D=blocks(M)
    G=inv(C)
    return Chart(sym(A@G),np.sqrt(2.)*G.T,sym(G@D))


def lft(M,y):
    A,B,C,D=blocks(M)
    return (A@y+B)@inv(C@y+D)


class Tangent:
    """Both derivatives are a congruence E^T H E in an orthonormal complex-symmetric basis.
    Intrinsic H=J Ω. Additive H=[[da,dk],[dk.T,-dq]]."""
    def __init__(self,point,y,mode):
        n=len(y[0]);self.n=n
        if mode=='sp':
            _,_,c,d=blocks(point)
            G=inv(c@y+d)
            self.E=np.sqrt(2.)*np.concatenate((y@G,G),axis=1)
        elif mode=='eu':
            L=inv(point.q+y)@point.k.T
            self.E=np.concatenate((np.broadcast_to(np.eye(n),L.shape),L),axis=1)
        self.i,self.j=np.triu_indices(2*n)
        self.u,self.v=np.triu_indices(n)
        self.wt=np.where(self.i==self.j,1.,np.sqrt(2.))
        self.shape=(len(y)*len(self.u),len(self.i))

    def unpack(self,x):
        H=np.empty((2*self.n,2*self.n),complex)
        H[self.i,self.j]=H[self.j,self.i]=x/self.wt
        return H

    def matvec(self,x):
        B=T(self.E)@(self.unpack(x.ravel())@self.E)
        return B[:,self.u,self.v].ravel()

    def rmatvec(self,r):
        Ebar=self.E.conj()
        M=np.zeros((len(Ebar),self.n,self.n),complex)
        M[:,self.u,self.v]=r.reshape(len(M),-1)
        H=sym((Ebar@M@T(Ebar)).sum(0))
        return H[self.i,self.j]*self.wt

    def dense(self):
        E=self.E
        b=E[:,self.i[:,None],self.u]*E[:,self.j[:,None],self.v]
        c=E[:,self.j[:,None],self.u]*E[:,self.i[:,None],self.v]
        return (T((b+c)*(.5*self.wt)[None,:,None])).reshape(self.shape)


def update(point,H,mode):
    if mode=='sp':
        omega=-J(len(H)//2)@H
        I=np.eye(len(H))
        return point@solve(I-.5*omega,I+.5*omega)
    a,k,_,q=blocks(H)
    return Chart(point.a+a,point.k+k,point.q-q)


def gn(y,w,seed,mode="sp",outer_limit=3,inner_limit=15,point_out=False):
    assert mode=="sp" and len(y[0])==64
    n=len(y[0]); upper=np.triu_indices(n)
    p=chart_matrix(seed) if mode=='sp' else seed
    def residual(point):
        value=lft(point,y) if mode=='sp' else point.apply(y)
        return (value-w)[:,*upper].ravel()
    r=residual(p); costs=[norm(r)]
    stop='cap'; tests=0; niter=0; itcond=np.nan
    for step in range(outer_limit if n>4 else 18):
        jac=Tangent(p,y,mode)
        if n>4:
            op=LinearOperator(jac.shape,jac.matvec,jac.rmatvec,dtype=complex)
            ans=lsmr(op,-r,maxiter=inner_limit,atol=1.e-8,btol=1.e-8)
            h=ans[0];niter+=ans[2];itcond=ans[6]
        else:
            h=lstsq(jac.dense(),-r,lapack_driver='gelsy')[0]
        H=jac.unpack(h)
        if norm(h)<1.e-11:
            stop='step';break
        for k in range(10):
            tests+=1
            try:
                trial=update(p,H*(.5**k),mode)
                d=residual(trial)
            except np.linalg.LinAlgError:
                continue
            c=norm(d)
            if np.isfinite(c) and c<costs[-1]:
                p=trial;r=d;costs.append(c);break
        else:
            stop='no_decrease';break
        if costs[-2]-costs[-1]<1.e-10*costs[-2]:
            stop='cost';break
    M=p if mode=='sp' or point_out else chart_matrix(p)
    return M,dict(stop=stop,gn_steps=len(costs)-1,attempts=tests,lsmr_iters=niter,
                  lsmr_condition=itcond,initial_fit=costs[0],end_fit=costs[-1]),np.asarray(costs)
