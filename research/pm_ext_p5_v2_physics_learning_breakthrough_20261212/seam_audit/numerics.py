"""Pure algebra for a truth-assisted post-seal diagnostic. No I/O or scene data."""
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import log_ndtr

A = np.array([0,4,8,12])
B = np.setdiff1d(np.arange(16), A)
TRI = np.triu_indices(4)


def upper(x):
    return x[...,TRI[0],TRI[1]].reshape(-1)


def real_rows(x):
    return np.concatenate((x.real,x.imag),axis=0)


def load_matrices(s,gamma):
    """L=(I-Diag(gamma) S)^(-1) A, dL=D dS L, with zero loading on active ports."""
    s = s[:16,:16]
    U = gamma[:,:,None]*s[np.ix_(B,B)]
    D = np.zeros((len(gamma),16,16),complex)
    D[:,B[:,None],B] = np.linalg.solve(np.eye(12)-U,gamma[:,:,None]*np.eye(12))
    L = np.eye(16)[:,A]+D@s[:,A]
    return L,D


def tangent_columns(s,gamma,T,factor):
    """Upper coded columns at free voxels, exact reciprocal material formula."""
    P = (np.eye(16)-s[:16,:16])*.5
    L,D = load_matrices(s,gamma)
    left = 2*(np.eye(16)[A]+s[A,:16]@D)@P
    right = (P@L).transpose(0,2,1)
    v = T[:16].reshape(16,-1)
    E = (left.reshape(-1,16)@v).reshape(len(gamma),4,3,-1)
    F = (right.reshape(-1,16)@v).reshape(len(gamma),4,3,-1)
    y = factor*np.einsum('kirc,kjrc->kijc',E,F)
    return y[:,TRI[0],TRI[1]].reshape(len(gamma)*10,-1)


def directional_impedance(T,factor,d):
    """16 physical excitation columns, plus the open receiving rows on the left."""
    return factor*((T*d[None,None,:]).reshape(18,-1)@T[:16].reshape(16,-1).T)


def terminal_direction(s,gamma,dZ,held=True):
    """Use the matrix derivative, including the change in the load transfer."""
    P = (np.eye(16)-s[:16,:16])*.5
    L,D = load_matrices(s,gamma)
    dS = 2*P@dZ[:16]@P
    dL = D@dS@L
    coded = upper(dS[A]@L+s[A,:16]@dL)
    if not held:
        return coded
    h = s[16:,:16]
    dh = (dZ[16:]-h@dZ[:16])@P
    return coded,(dh@L+h@dL).reshape(-1)


def solve_step(J,r,limit_lo,limit_hi,relative=1.e-4,pace=lambda:None):
    """Minimize ||Jd-r||²/2 + (relative*mean squared column norm) ||d||²/2 in a box."""
    n = J.shape[1]
    if not (n>0 and r.shape==(len(J),) and np.all(limit_lo<=limit_hi)):
        raise ValueError('Empty or invalid compensation variables')
    H = J.T@J
    b = J.T@r
    mean = float(np.trace(H)/n)
    if not np.isfinite(mean) or mean<=0:
        raise ArithmeticError('A finite positive mean tangent energy is required')
    H /= mean
    H.flat[::n+1] += relative
    b /= mean
    scale = max(1.,float(np.abs(b).max()))
    lo,hi = limit_lo,limit_hi
    calls = 0
    def project(d):
        return np.clip(d,lo,hi)
    def obj(d):
        nonlocal calls
        calls += 1
        if calls%160==0:
            pace()
        v = H@d
        return float((.5*v-b)@d),v-b
    def pg(d):
        _,g = obj(d)
        return float(np.max(np.abs(d-project(d-g))))/scale
    def polish(d):
        """Primal-dual active sets and exact reduced positive definite solves."""
        visited = set()
        for i in range(32):
            if i%6==0:
                pace()
            _,g = obj(d)
            if pg(d)<=1.e-10:
                return d,i
            proposal = d-g
            left,right = proposal<=lo,proposal>=hi
            key = left.tobytes()+right.tobytes()
            if key in visited:
                return d,i
            visited.add(key)
            bound = left|right
            free = ~bound
            z = np.zeros_like(d)
            z[left] = lo[left]
            z[right] = hi[right]
            if free.any():
                c = b[free]-H[np.ix_(free,bound)]@z[bound]
                z[free] = solve(H[np.ix_(free,free)],c,assume_a='pos',check_finite=False)
            d = project(z)
        return d,32
    pace()
    d = project(solve(H,b,assume_a='pos',check_finite=False))
    warm = d.copy()
    d,count = polish(d)
    status = 'active_set'
    nit = 0
    if pg(d)>1.e-10:
        start = min([d,warm,project(np.zeros_like(d))],key=lambda v:obj(v)[0])
        ans = minimize(obj,start,jac=True,method='L-BFGS-B',bounds=list(zip(lo,hi)),
                       options=dict(maxiter=3000,maxcor=30,ftol=1.e-15,gtol=1.e-10,maxls=60))
        nit = int(ans.nit)
        status = 'lbfgsb_'+str(ans.status)
        candidate,num = polish(project(ans.x))
        count += num
        d = candidate if pg(candidate)<pg(project(ans.x)) else project(ans.x)
    assert np.all(d>=lo) and np.all(d<=hi)
    kkt = pg(d)
    assert np.isfinite(kkt)
    info = dict(n=int(n),energy=mean,damping=relative*mean,normalized_pg=kkt,
                status=status,kkt_ok=kkt<=1.e-7,active_rounds=count,lbfgsb_rounds=nit,
                mean_bound_hits=int(np.sum((d<=lo+1.e-8)|(d>=hi-1.e-8))),
                linear_norm=float(np.linalg.norm(J@d-r)),step_norm=float(np.linalg.norm(d)))
    return d,info


def hypothesis(r,sigma):
    """Raw real-component Gaussian scale. Each complex entry has variance 2*sigma²."""
    m = int(r.size)
    norm = float(np.linalg.norm(r))
    D = norm/sigma
    logp = float(log_ndtr(-.5*D))
    return dict(complex_keys=m,sigma=float(sigma),norm=norm,D=D,
                rms_sigma=D/np.sqrt(2*m),bayes=float(np.exp(logp)),log10_bayes=logp/np.log(10.))
