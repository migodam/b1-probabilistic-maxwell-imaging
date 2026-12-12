"""Direct support solve on small coarse systems, with a full-domain complex128 residual."""
from ports import *
from scipy.fft import fftn,ifftn
from scipy.linalg.lapack import cgetrf,cgetrs
def direct(m,x,source):
    tic=clock()
    active=np.flatnonzero(x)
    n=len(active)
    dims=m.shape
    idx=np.stack(np.unravel_index(active,dims),-1)
    delta=(idx[:,None,:]-idx[None,:,:])%m.pad
    take=np.ravel_multi_index(delta.transpose(2,0,1),(m.pad,)*3)
    K=m._stencil.reshape(6,-1)
    chi=(m.alpha*x[active]).astype(np.complex64)
    A=np.empty((3*n,3*n),np.complex64,order='F')
    for i,row in enumerate(((0,1,2),(1,3,4),(2,4,5))):
        for j,k in enumerate(row):
            A[i*n:i*n+n,j*n:j*n+n]=-K[k][take]*chi[None,:]
    A.flat[::3*n+1]+=1.
    rhs=source.reshape(len(source),3,-1)[:,:,active]
    mat,piv,info=cgetrf(A,overwrite_a=True)
    if info:raise ArithmeticError('singular VIE restriction')
    field,info=cgetrs(mat,piv,np.asfortranarray(rhs.reshape(len(source),-1).T),overwrite_b=True)
    if info:raise ArithmeticError('invalid LU factor')
    # Extend E to all air cells. Because X=0 there, only the support residual can be nonzero.
    if not hasattr(m,'_lu_kernel'):
        m._lu_kernel=fftn(m._stencil.astype(complex),axes=(-3,-2,-1),workers=1)
    B=source.astype(complex)
    err=np.zeros(len(source))
    for it in range(3):
        work=np.zeros_like(B)
        v=field.T.reshape(len(source),3,n)
        work.reshape(len(source),3,-1)[:,:,active]=v*(m.alpha*x[active])
        out=B+m._apply_green(work,kernel=m._lu_kernel)
        box=out.reshape(len(source),3,-1)
        gap=(box[:,:,active]-v).reshape(len(source),-1)
        err=m._norms(gap)/m._norms(B)
        if np.isfinite(err).all() and max(err)<1e-6:break
        if it<2:
            d,info=cgetrs(mat,piv,np.asfortranarray(gap.T,dtype=np.complex64),overwrite_b=True)
            if info:raise ArithmeticError('invalid LU residual correction')
            field+=d
    if not np.isfinite(err).all() or max(err)>1.e-5:raise ArithmeticError('restricted LU residual')
    box[:,:,active]=v
    m.ledger['lu_solves']+=1
    m.ledger['lu_refinements']+=it
    m.ledger['forward_solve_rhs']+=len(source)
    m.ledger['solve_wall_s']+=clock()-tic
    return out,err
def choose_factory():
    from data.strong_mps import StrongMPSFixture
    class Hybrid(StrongMPSFixture):
        def _field_solutions(self,x,source,initial,*,matched=False):
            if self.n==12 and not matched and 0<np.count_nonzero(x)<=490:
                return direct(self,x,source)
            return super()._field_solutions(x,source,initial,matched=matched)
    return Hybrid
def check_lu():
    p=J/'data/val/0011.npz'
    with np.load(p) as d:x=d['x12'].ravel()
    m=Fixture(12,4.6)
    t=clock()
    fields,err=direct(m,x,m._B)
    elapsed=clock()-t
    residual=fields-m._B-m._apply_green(fields*(m.alpha*x.reshape(m.shape)),kernel=m._lu_kernel)
    return dict(n=len(x),active=int(np.count_nonzero(x)),relative_error=max(m._norms(residual)/m._norms(m._B)),
                elapsed_s=elapsed,reported=max(err),steps=int(m.ledger['lu_refinements']))
if __name__=='__main__':
    obj=check_lu()
    print(obj)
    write_json(E/'support.json',obj)
