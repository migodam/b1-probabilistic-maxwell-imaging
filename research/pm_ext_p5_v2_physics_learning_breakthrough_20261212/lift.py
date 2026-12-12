"""Conservative subcell gradients for exact 24^3 physics with only 12^3 parameters."""
from ports import *
from dataclasses import dataclass
C=np.arange(NV).reshape((N,)*3)
CELL=np.repeat(np.repeat(np.repeat(C,2,0),2,1),2,2).ravel()
SIGNS=((np.indices((2*N,)*3).reshape(3,-1)%2)*2.-1.).T
def diff(axis):
    g=np.pad(C,1,mode='edge')
    lo=[slice(1,-1)]*3;hi=lo.copy()
    lo[axis]=slice(None,-2)
    hi[axis]=slice(2,None)
    A=sparse.csr_matrix((np.ones(NV),(np.arange(NV),g[tuple(hi)].ravel())),(NV,NV))
    B=sparse.csr_matrix((np.ones(NV),(np.arange(NV),g[tuple(lo)].ravel())),(NV,NV))
    return A-B
D=[diff(a) for a in range(3)]
I=sparse.eye(NV,format='csr')
@dataclass
class Lift:
    material:np.ndarray
    jac:sparse.csr_matrix
    mean_err:float
    def pullback(self,J):
        return (self.jac.T@J.T).T
def conservative(x,slope=.219):
    x=x.ravel()
    delta=np.stack([slope*(d@x) for d in D],axis=1)
    radius=np.abs(delta).sum(1)
    width=np.minimum(x,5.5-x)
    clamp=radius>width
    scale=np.ones_like(x)
    scale[clamp]=width[clamp]/radius[clamp]
    # Semismooth derivative. At a zero-radius box face use a constant tile.
    scale[(radius==0)&(width==0)]=0.
    inc=(SIGNS*delta[CELL]).sum(1)
    xf=np.clip(x[CELL]+scale[CELL]*inc,0.,5.5)
    meanerr=float(abs(mean12(xf)-x.reshape(N,N,N)).max())
    assert meanerr<1e-12
    def diag(w):return sparse.diags(w,format='csr')
    rat=clamp/np.maximum(radius,1e-40)
    grad=diag(rat*np.sign(2.75-x))
    for i,d in enumerate(D):
        grad-=diag(rat*scale*np.sign(delta[:,i])*slope)@d
    mat=I[CELL]+diag(inc)@grad[CELL]
    for i,d in enumerate(D):
        mat+=diag(scale[CELL]*SIGNS[:,i]*slope)@d[CELL]
    return Lift(xf.reshape(24,24,24),mat.tocsr(),meanerr)
def audit_lift():
    g=np.random.default_rng(51931)
    u=g.uniform(.12,5.31,NV);v=g.standard_normal(NV)
    lifted=conservative(u)
    h=1e-6
    diff=(conservative(u+h*v).material-conservative(u-h*v).material)/(2*h)
    error=rel(diff.ravel(),lifted.jac@v)
    U0=g.standard_normal((4,24**3))
    w=g.standard_normal(4)
    dual=abs(w@(lifted.pullback(U0)@v)-v@(lifted.jac.T@(U0.T@w)))
    return dict(mean=lifted.mean_err,min=float(lifted.material.min()),max=float(lifted.material.max()),
                differential=error,dual=float(dual))
if __name__=='__main__':print(audit_lift())
