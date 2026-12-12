"""Real-coordinate Gauss–Newton model, DST preconditioning and vector TV splitting."""
import os

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name] = "1"

from time import perf_counter
import numpy as np
from scipy import linalg, sparse
from scipy.fft import dstn
from b_model import BASE, TAU, EPS0, FREQ, contract

METHODS = ("const", "ind", "debye_L2", "debye_JTV", "multi_JTV")
N = 16
NG = N - 2
SIZE = NG**3
PITCH = 1.25 / N
GRID = (np.arange(N) + .5 - N/2)*PITCH
IDX = np.arange(N**3).reshape(N, N, N)
IX = IDX[1:-1, 1:-1, 1:-1].ravel()
assert len(IX) == SIZE and np.count_nonzero(np.abs(GRID) <= .52) == NG
POLES_PS = np.array([8., 20.])
TV = 1.15
GROUP = .29
BETAE = .015
BETAS = .01
RHO_G = 7.
RHO_X = 75.
N_INNER = 24
SVD_CUTOFF = .20
SVD_CAP = 64
SCALES = {"const": [24., 12.], "ind": [24., 12.], "debye_L2": [12.,32.,1.5],
          "debye_JTV": [12.,32.,1.5], "multi_JTV": [12.,24.,24.,1.5]}


def difference():
    """Forward differences at every full-grid site with zero exterior."""
    rows, left, right = [], [], []
    for axis in range(3):
        v = np.moveaxis(IDX, axis, 0)
        left.append(v[:-1].ravel())
        right.append(v[1:].ravel())
        rows.append(3*left[-1]+axis)
    i = np.concatenate(rows)
    matrix = sparse.coo_matrix((np.r_[-np.ones(i.size), np.ones(i.size)],
                                (np.tile(i,2), np.r_[np.concatenate(left),np.concatenate(right)])),
                               shape=(N**3 * 3, N**3))
    return matrix.tocsr()[:, IX].tocsr()


D = difference()
DT = D.T.tocsr()
L = (DT @ D).tocsr()
EV1 = 2. - 2.*np.cos(np.arange(1, NG+1)*np.pi/(NG+1))
EV = (EV1[:,None,None] + EV1[None,:,None] + EV1[None,None,:]).ravel()


def sine(y):
    shape = y.shape
    return dstn(y.reshape(-1,NG,NG,NG), axes=(-3,-2,-1), type=1,
                norm="ortho", workers=1).reshape(shape)


def expand(values):
    out = np.zeros((len(values), N**3), dtype=values.dtype)
    out[:, IX] = values
    return out.reshape(-1, N,N,N)


def model(method, ids):
    """x is parameter-major, each channel normalized by a material scale."""
    w = 2*np.pi*1e9*np.array([FREQ[i] for i in ids])
    units = np.asarray(SCALES[method])
    if method in ("const", "ind"):
        physical = np.tile([1.,1j], (len(w),1))
        lower, upper = [1-BASE,0], [128.,80.]
    else:
        tau = POLES_PS*1e-12 if method == "multi_JTV" else np.array([TAU])
        part = 1./(1.-1j*w[:,None]*tau[None,:])
        physical = np.column_stack((np.ones_like(w), part, 1j/(w*EPS0)))
        lower = [1-BASE] + [0.]*(len(tau)+1)
        upper = [64.] + [64.]*len(tau) + [6.]
    return (physical * (units/BASE)[None,:],
            (np.asarray(lower)/units)[:,None], (np.asarray(upper)/units)[:,None])


def summary_norm(v, beta):
    radius = np.sqrt(np.einsum("ij,ij->i", v,v))
    return np.where(radius > beta, radius-.5*beta, .5*radius**2/beta).sum()


def penalty(method, x, c):
    if method == "debye_L2":
        t = (c @ x).T
        return float((.15*np.vdot(t,t).real + 3.*np.vdot(t,L@t).real)/6)
    edge = (D @ x.T).reshape(N**3, -1)
    return float((len(c)/6)*(TV*summary_norm(edge,BETAE) + GROUP*summary_norm(x.T,BETAS)))


def prox(v, radius, beta):
    norm = np.sqrt(np.einsum("ij,ij->i", v,v))
    return v * (1. - radius/np.maximum(norm, beta+radius))[:,None]


def boxed_prox(q, cost, beta, lo, hi):
    # A scalar shrink followed by componentwise clipping solves the pointwise
    # convex radial problem. Resolve the multiplier when a finite cap binds.
    safe = q.copy()
    safe[1:] = np.maximum(safe[1:], 0.)
    z = prox(safe.T, cost, beta).T
    tight = ((z < lo) | (z > hi)).any(axis=0)
    if tight.any():
        a, b = np.zeros(tight.sum()), np.ones(tight.sum())
        v = safe[:,tight]
        for _ in range(23):
            t = (a+b)/2
            n = np.linalg.norm(np.clip(v*t, lo, hi),axis=0)
            large = t * cost > (1.-t)*np.maximum(beta,n)
            b = np.where(large,t,b)
            a = np.where(large,a,t)
        z[:,tight] = np.clip(v*((a+b)/2),lo,hi)
    return z


def half_gradient(method, x, c):
    if method == "debye_L2":
        return ((c.conj().T @ c).real/6) @ (.15*x + 3.*(L @ x.T).T)
    edge = (D @ x.T).reshape(N**3,-1)
    edge /= np.maximum(BETAE,np.linalg.norm(edge,axis=1))[:,None]
    mass = x/np.maximum(BETAS,np.linalg.norm(x,axis=0))
    return (len(c)/12)*(TV*(DT @ edge.reshape(-1,len(x))).T + GROUP*mass)


def tangent(s, ds, gamma, y, std):
    """Whiten the ten complex independent outputs at each code."""
    wave, m = contract.coded(s, gamma, derivative=True)
    r = contract.take_upper(wave-y)/std
    return r, m/std, np.ascontiguousarray(ds[contract.UPPER][:,IX])


def reduced(factors):
    """Retain all gradient components, compress only the curvature."""
    residual, left, right = factors
    g = ((left.T @ residual.conj()).T @ right).conj()
    # QR confines the dense eigensolve to at most 136 complex port directions.
    small = linalg.qr(left, mode="r", check_finite=False)[0][:len(right)] @ right
    a, basis = linalg.eigh(small @ small.conj().T, check_finite=False)
    rank = min(SVD_CAP, max(1, int(np.sum(a > SVD_CUTOFF**2))))
    k = basis[:, -rank:].conj().T @ small
    return g, k, dict(rank=rank, discarded_max=float(np.sqrt(max(0., a[-rank-1]))),
                      discarded_energy=float(a[:-rank].sum()/a.sum()))


class Woodbury:
    """Apply (H0 + J_truncated^T J_truncated)^(-1) in DST coordinates."""
    def __init__(self, c, lifted, lam, l2):
        if l2:
            vals, self.basis = np.linalg.eigh((c.conj().T @ c).real / len(c))
            h = vals[:,None]*(.15+3.*EV) + lam+RHO_X
        else:
            self.basis = np.eye(c.shape[1])
            h = np.broadcast_to(lam+RHO_X+RHO_G*EV, (c.shape[1],SIZE))
        self.weight = 1./np.sqrt(h*(len(c)/6))
        cc = c @ self.basis
        rows = 2*sum(len(k) for k in lifted)
        U = np.empty((rows, self.weight.size))
        start = 0
        for coeff, k in zip(cc, lifted, strict=True):
            K = sine(k)
            end = start + len(k)
            for i, a in enumerate(coeff):
                ix = slice(SIZE*i, SIZE*(i+1))
                values = K * self.weight[i] * a
                U[start:end,ix] = values.real
                U[end:end+len(k),ix] = values.imag
            start = end+len(k)
        self.U = U
        gram = U @ U.T
        gram.flat[::len(gram)+1] += 1.
        self.chol = linalg.cho_factor(gram, lower=True, check_finite=False)

    def solve(self, rhs):
        v = (self.weight * sine(self.basis.T @ rhs)).ravel()
        a = linalg.cho_solve(self.chol, self.U @ v, check_finite=False)
        v -= self.U.T @ a
        return self.basis @ sine(self.weight * v.reshape(self.weight.shape))


def direction(method, state, lam, lo, hi):
    """ADMM solve of local GN with a box, joint support and grouped edge penalty."""
    t = perf_counter()
    x, c = state["x"], state["c"]
    m, p = c.shape
    factor = m/6
    l2 = method == "debye_L2"
    if "compressed" not in state:
        state["compressed"] = [reduced(j) for j in state["jac"]]
    pieces, Ks, stats = zip(*state["compressed"])
    g = (c.conj().T @ np.stack(pieces)).real
    if l2:
        g += half_gradient(method,x,c)
    compression = perf_counter()-t
    inverse = Woodbury(c, Ks, lam, l2)
    setup = perf_counter()-t-compression
    z = x.copy()
    a = state.get("dual_x",np.zeros_like(x)).copy()
    if not l2:
        d0 = D @ x.T
        w = d0.copy()
        b = state.get("dual_g",np.zeros_like(d0)).copy()
    for _ in range(N_INNER):
        rhs = -g + factor*RHO_X*(z - x - a)
        if not l2:
            rhs += factor*RHO_G*(DT @ (w - d0 - b)).T
        delta = inverse.solve(rhs)
        trial = x+delta
        v = 1.5*trial - .5*z
        if l2:
            z = np.clip(v+a,lo,hi)
        else:
            u = 1.5*(D @ trial.T) - .5*w
            w = prox((u+b).reshape(N**3,-1), TV/(2*RHO_G), BETAE).reshape(-1,p)
            b += u - w
            # All axes except the first have a lower bound of zero.
            z = boxed_prox(v+a,GROUP/(2*RHO_X),BETAS,lo,hi)
        a += v-z
    state["dual_x"] = a
    if not l2:
        state["dual_g"] = b
    gap = float(np.linalg.norm(trial-z))
    dx = z-x
    step_chi = c @ dx
    cap = float(np.max(abs(step_chi)))
    scaled = min(1.,1.15/max(cap,1e-20))
    gain = curve = 0.
    for (r, left, right), d in zip(state["jac"],step_chi, strict=True):
        response = left @ (right @ d)
        gain -= 2*float(np.vdot(r,response).real)
        curve += float(np.vdot(response,response).real)
    # Price trial amplitudes using the uncompressed linearization.
    def decline(a):
        return gain*a-curve*a*a+state["penalty"]-penalty(method,x+a*dx,c)
    options = [(decline(u),u) for u in scaled*np.array([1.,.75,.5,.25,.1,.05,.01])]
    best, alpha = max(options)
    fallback = bool(best <= 0)
    if fallback:
        # A finite ADMM solve can project to a non-descent direction.
        # Use the exact smooth objective gradient on the material box instead.
        pg = g if l2 else g+half_gradient(method,x,c)
        dx = np.clip(x-pg/max(np.linalg.norm(pg),1e-25),lo,hi)-x
        step_chi = c @ dx
        cap = float(np.max(abs(step_chi)))
        gain = curve = 0.
        for (r,left,right), d in zip(state["jac"],step_chi, strict=True):
            response = left @ (right @ d)
            gain -= 2*float(np.vdot(r,response).real)
            curve += float(np.vdot(response,response).real)
        top = min(1.,1.15/max(cap,1e-20),max(0.,float(-np.vdot(pg,dx)))/max(curve,1e-20))
        best,alpha = max((decline(u),u) for u in top * 2.**(-np.arange(14)))
        if best <= 0:
            best,alpha = 0.,0.
    return x+alpha*dx, dict(projected_fallback=fallback,
                            compression_s=compression, factor_s=setup, inner_s=perf_counter()-t,
                            rank_info=stats, admm_gap=gap, scale=alpha, predicted_drop=best,
                            max_chi_step=alpha*cap)
