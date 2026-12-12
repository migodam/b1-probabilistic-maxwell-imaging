"""Coarse volume preconditioner for high contrast. Final audits always use fine VIE."""
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.fft import fftn, ifftn
from scipy.sparse import csr_matrix

def build_coarse(model, x, stride):
    """Galerkin projection of the fine Green tensor onto constant macro-cells.

    Use a full cell for the Green kernel, a contrast-weighted restriction on
    incident fields, and the true fine source in every original residual.
    """
    p = model.pad
    centers = np.stack(np.unravel_index(np.flatnonzero(x),model.shape),axis=1)
    groups = centers//stride
    u, idx = np.unique(groups,axis=0,return_inverse=True)
    idx = idx.ravel()
    weights = x[np.flatnonzero(x)]
    volume = np.bincount(idx, weights=weights)
    n = len(u)
    restriction = csr_matrix((weights/volume[idx], (idx, np.arange(len(idx)))),
                             shape=(n,len(idx)),dtype=np.complex64)
    # Autocorrelation of cube pulses, normalized by the test-cell volume.
    pulse = np.zeros((p,)*3,dtype=np.float32)
    pulse[:stride,:stride,:stride]=1
    corr = np.abs(fftn(pulse))**2/stride**3
    offsets = ((u[:,None,:]-u[None,:,:])*stride) % p
    inds=tuple(np.moveaxis(offsets,2,0))
    W = np.empty((3,n,3,n),dtype=np.complex64,order='F')
    for k,(i,j) in enumerate(zip(*np.triu_indices(3))):
        tab = ifftn(model._kernel[k]*corr)
        W[i,:,j,:] = W[j,:,i,:] = (-model.alpha*volume/stride**3 * tab[inds])
    W = np.asfortranarray(W.reshape(3*n,3*n))
    W[np.diag_indices(3*n)] += 1.
    lu = lu_factor(W, overwrite_a=True, check_finite=False)
    def pre(z):
        z = z.reshape(3,-1)
        coarse = (restriction @ z.T).T.copy().ravel()
        correction = lu_solve(lu,coarse,check_finite=False)-coarse
        return (z + correction.reshape(3,n)[:,idx]).ravel()
    return pre, n

def test(parent, n, f, stride):
    from fine import CheckedFixture, fine_material
    from scipy.sparse.linalg import LinearOperator, gmres
    from time import perf_counter
    model=CheckedFixture(n,f,fine=True,held=True,fft_workers=1)
    x=fine_material(model.points,model.h,parent).ravel()
    t=perf_counter()
    pre,nc = build_coarse(model,x,stride)
    print(parent,n,f,stride,nc,'setup',perf_counter()-t,flush=True)
    crop, kernel = model._crop(x)
    chi = (model.alpha * x).reshape((1,1)+model.shape)[crop].astype(np.complex64)
    ind = np.flatnonzero(chi)
    z = np.zeros((1,3)+chi.shape[-3:],np.complex64)
    def op(v):
        z.reshape(3,-1)[:,ind]=v.reshape(3,-1)
        return v-model._apply_green(chi*z,kernel=kernel).reshape(3,-1)[:,ind].ravel()
    b = model._B[crop][0].reshape(3,-1)[:,ind].ravel()
    N=len(b)
    A=LinearOperator((N,N),matvec=op,dtype=np.complex64)
    M=LinearOperator((N,N),matvec=pre,dtype=np.complex64)
    start=perf_counter()
    errs=[]
    sol,info=gmres(A,b,M=M,rtol=1.5e-6,restart=96,maxiter=5,callback=errs.append,callback_type='pr_norm')
    print('residual',np.linalg.norm(A@sol-b)/np.linalg.norm(b),'info',info,'steps',len(errs),
          'seconds',perf_counter()-start,'recurrence',np.array(errs[::40]),flush=True)
if __name__ == '__main__':
    for parent,n,stride in [('eccentric_core_shell',24,2),('hollow_cube',24,2),('hollow_cube',32,3)]:
        test(parent,n,4.6,stride)
