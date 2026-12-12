"""Fine VIE via contrast weighted exact Galerkin Schur projection."""
from fine import *
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import gmres
import ctypes
import subprocess
import tempfile

def exact_groups(model, x, stride):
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
    order = np.argsort(idx)
    w = np.ascontiguousarray((weights/np.sqrt(volume[idx]))[order],dtype=np.float32)
    loc = np.ascontiguousarray((centers @ np.array([p*p,p,1]))[order], dtype=np.int64)
    starts = np.r_[0,np.cumsum(np.bincount(idx))].astype(np.int64)
    center = int(model.n-1)
    tab = np.ascontiguousarray(np.roll(model._stencil, center, axis=(1,2,3)).transpose(1,2,3,0))
    coeff = np.empty((6,n,n),dtype=np.complex64)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as d:
        lib = Path(d)/"libassemble.so"
        subprocess.run(["cc","-O3","-fPIC","-shared",str(HERE/"galerkin.c"),"-o",str(lib)],check=True)
        f = ctypes.CDLL(str(lib)).assemble
        f.argtypes = [ctypes.c_int]+4*[ctypes.c_void_p]+[ctypes.c_longlong,ctypes.c_void_p]
        f.restype = None
        f(n,starts.ctypes.data,loc.ctypes.data,w.ctypes.data,tab.ctypes.data,
          center*(p*p+p+1),coeff.ctypes.data)
    W=np.empty((3*n,3*n),order="F",dtype=np.complex64)
    for k,(i,j) in enumerate(zip(*np.triu_indices(3))):
        W[i*n:(i+1)*n,j*n:(j+1)*n] = W[j*n:(j+1)*n,i*n:(i+1)*n] = (
            -np.complex64(model.alpha)*coeff[k])
    W[np.diag_indices(3*n)] += 1.
    lu=lu_factor(W, overwrite_a=True, check_finite=False)
    scale = np.sqrt(volume).astype(np.float32)
    def project(z):
        coarse = (restriction @ z.reshape(3,-1).T).T.copy()
        correction = lu_solve(lu,(coarse*scale).ravel(),check_finite=False)
        return (correction.reshape(3,n)/scale)[:,idx].ravel()
    return project, n

def test(parent, n, f, stride):
    model=CheckedFixture(n,f,fine=True,held=True,fft_workers=1)
    x=fine_material(model.points,model.h,parent).ravel()
    t=perf_counter()
    project,nc = exact_groups(model,x,stride)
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
    # Use right preconditioning, solve for the original residual directly.
    def M(v):
        return v+project(v-op(v))
    A=LinearOperator((N,N),matvec=lambda v: op(M(v)),dtype=np.complex64)
    start=perf_counter()
    errs=[]
    sol,info=gmres(A,b,rtol=2.e-6,restart=80,maxiter=3,callback=errs.append,callback_type='pr_norm')
    print('residual',np.linalg.norm(A@sol-b)/np.linalg.norm(b),'info',info,'steps',len(errs),
          'seconds',perf_counter()-start,'recurrence',np.array(errs[::20]),flush=True)
if __name__ == '__main__':
    for parent,n,stride in [('eccentric_core_shell',24,2),('hollow_cube',24,2),('hollow_cube',32,3)]:
        test(parent,n,4.6,stride)
