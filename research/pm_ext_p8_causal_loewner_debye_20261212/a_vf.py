"""Stable multi-response vector fitting and continuous-axis positive-real repair.

s = i*f_GHz in the e^{+i omega t} circuit convention. Real matrix coefficients
are stacked by scalar basis function then upper-triangular matrix entry.
"""
import numpy as np
from scipy import linalg as la
from scipy.optimize import least_squares, minimize


def matrices(coeff, n):
    out = np.empty((len(coeff), n, n), dtype=coeff.dtype)
    i, j = np.triu_indices(n)
    out[:, i, j] = out[:, j, i] = coeff
    return out


def basis(s, poles):
    """Keep a single positive-imaginary representative of each conjugate pair."""
    columns = [np.ones_like(s), s, 1 / s]
    for p in poles:
        w = 1 / (s - p)
        if p.imag == 0:
            columns.append(w)
        else:
            v = 1 / (s - p.conjugate())
            columns.extend([w + v, 1j * (w - v)])
    return np.stack(columns, axis=-1)


def state(poles):
    """Real block matrix and input of the scalar basis, without D, E, K."""
    blocks, rhs = [], []
    for p in poles:
        if p.imag == 0:
            blocks.append([[p.real]])
            rhs += [1.]
        else:
            blocks.append([[p.real, -p.imag], [p.imag, p.real]])
            rhs += [1., 0.]
    if not blocks:
        return np.empty((0, 0)), np.empty(0)
    return la.block_diag(*blocks), np.array(rhs)


def state_weights(poles):
    return np.array([y for p in poles for y in ([1.] if p.imag == 0 else [2., -2.])])


def solve_scaled(a, b):
    scales = np.linalg.norm(a, axis=0)
    c = la.lstsq(a / scales, b, cond=1e-11, lapack_driver="gelsy")[0]
    return c / scales


def relocate(s, y, order):
    """Real VF. One denominator shared between all reciprocal responses."""
    if order == 0:
        return np.empty(0, dtype=complex), 0, 0
    poles = np.array(([-1.] if order % 2 else []) +
                     [-.04 + 1j*f for f in np.linspace(.45, 4.05, order//2 + 2)[1:-1]])
    reflected = 0
    for step in range(12):
        phi = basis(s, poles)
        # Project out the separate numerator coefficients with a single QR.
        design = np.vstack((phi.real, phi.imag))
        q = la.qr(design, mode="economic", check_finite=False)[0]
        rhs = np.vstack((y.real, y.imag))
        prod = -y[:, :, None] * phi[:, None, 3:]
        packed = np.vstack((prod.real, prod.imag)).reshape(len(design), -1)
        packed -= q @ (q.T @ packed)
        rhs -= q @ (q.T @ rhs)
        coeff = solve_scaled(packed.reshape(-1, order), rhs.ravel())
        a, b = state(poles)
        roots = la.eigvals(a - np.outer(b, coeff * state_weights(poles)))
        reflected += int(np.sum(roots.real >= 0))
        roots = -np.clip(abs(roots.real), 1e-5, 2e2) + 1j*roots.imag
        new = roots[roots.imag >= 0]
        if len(new) == len(poles) and np.max(abs(np.sort_complex(new)-np.sort_complex(poles))) < 1e-8:
            poles = new
            break
        poles = new
    return poles, step+1, reflected


def design(phi, R):
    m = R.shape[1]//2
    # General nonseparable covariance on all Re,Im upper triangle elements.
    return (R[:, :, None, :m]*phi.real[:, None, :, None] +
            R[:, :, None, m:]*phi.imag[:, None, :, None]).reshape(len(R)*2*m, -1)


def encode(poles):
    return np.log([z for p in poles for z in (
        (-p.real, p.imag) if p.imag else (-p.real,))])


def decode(x, complex_mask):
    vals = iter(np.exp(x))
    return np.asarray([-next(vals) + (1j*next(vals) if pair else 0j) for pair in complex_mask])


def pole_tangent(s, poles, c):
    """Derivative of the response in log(damping), log(center) with fixed residues."""
    out, k = [], 3
    for p in poles:
        d = (s - p)**-2
        if not p.imag:
            out.append(d[:, None]*p.real*c[k])
            k += 1
        else:
            d1 = d[:, None] * (c[k] + 1j*c[k+1])
            d2 = (s - p.conjugate())[:, None]**-2 * (c[k] - 1j*c[k+1])
            out += [(d1+d2)*p.real, 1j*(d1-d2)*p.imag]
            k += 2
    return np.stack(out, axis=-1)


def refine(s, y, R, poles):
    """Variable projection in the local Fisher geometry, Kaufman derivative."""
    rhs = np.einsum("fij,fj->fi", R, np.c_[y.real, y.imag]).ravel()
    mask = poles.imag > 0
    cache = {}

    def evaluate(x):
        if "x" in cache and np.array_equal(x, cache["x"]):
            return cache
        poles = decode(x, mask)
        phi = basis(s, poles)
        A = design(phi, R)
        scale = np.linalg.norm(A, axis=0)
        q, tri = la.qr(A / scale, mode="economic", check_finite=False)
        if np.min(abs(np.diag(tri))) < 1e-10:
            raise ArithmeticError("nearly duplicate or degenerate poles")
        sol = la.solve_triangular(tri, q.T @ rhs, check_finite=False)/scale
        c = sol.reshape(len(phi.T), -1)
        cache.update(x=x.copy(), poles=poles, c=c, r=A@sol-rhs, tri=tri, scale=scale)
        if len(x):
            j = pole_tangent(s, poles, c)
            j = (R @ np.concatenate((j.real, j.imag), axis=1)).reshape(len(rhs), -1)
            cache.update(J=j - q @ (q.T @ j))
        return cache
    if len(poles):
        opt = least_squares(lambda x: evaluate(x)["r"], np.clip(encode(poles), -11.5, 5.3),
                            jac=lambda x: evaluate(x)["J"], bounds=(-11.52, 5.31),
                            max_nfev=20, ftol=2e-7, xtol=1e-6, x_scale="jac")
        result = evaluate(opt.x)
        status = dict(nfev=opt.nfev, stop=int(opt.status), success=bool(opt.success))
    else:
        result = evaluate(np.array([]))
        status = dict(nfev=1, stop=1, success=True)
    tri = result["tri"]
    T = la.solve_triangular(tri, np.eye(len(tri))) / result["scale"][:, None]
    status.update(fisher_sse=float(result["r"]@result["r"]),
                  scaled_cond=float(np.linalg.cond(tri)))
    return result["poles"], result["c"], T, status


def crossing(poles, M, margin=1e-6):
    """Zeros of det(Y0(s)+Y0(-s)^T - 2 margin I), including intersample roots."""
    n = M.shape[-1]
    if len(poles) == 0:
        return np.empty(0), np.inf
    a, b = state(poles)
    A = np.kron(a, np.eye(n))
    B = np.kron(b[:, None], np.eye(n))
    C = np.hstack(M[3:]*state_weights(poles)[:, None, None])
    d = 2*(M[0] - margin*np.eye(n))
    H = la.block_diag(A, -A.T) - np.vstack((B, C.T)) @ la.solve(d, np.hstack((C, -B.T)))
    e = la.eigvals(H)
    gap = abs(e.real)/(1+abs(e.imag))
    return np.sort(e.imag[(gap <= 1e-7) & (e.imag >= 0)]), float(gap.min())


def real_basis(freq, poles):
    f = np.asarray(freq)
    phi = basis(1j*np.where(f == 0, 1., f), poles).real
    if (f == 0).any():
        phi[f == 0] = basis(np.array([1e-20j]), poles).real
    phi[:, 1:3] = 0
    return phi


def audit(poles, coeff, n):
    """Inspect D,E,K and proper part. Axis crossings partition all frequencies."""
    M = matrices(coeff, n)
    floors = np.linalg.eigvalsh(M[:3])[:, 0]
    positive_d = floors[0] > 2e-6
    roots, gap = crossing(poles, M) if positive_d else (np.empty(0), np.inf)
    # Frequency probes aid repair. A pass always additionally requires a
    # positive definite high-frequency limit and zero Hamiltonian crossings.
    real = np.r_[0, np.geomspace(1e-4, 1e4, 110), np.linspace(.4, 4.1, 60),
                 [p.imag for p in poles], roots, (roots[1:]+roots[:-1])/2,
                 roots[:1]/2]
    psi = np.vstack((np.eye(len(M))[:3], real_basis(real, poles)))
    eig, vectors = np.linalg.eigh((psi @ M.reshape(len(M), -1)).reshape(-1, n, n))
    valid = bool(positive_d and min(floors[1:]) >= 0 and len(roots) == 0
                 and eig[3:, 0].min() > 1e-6)
    stats = dict(d_floor=float(floors[0]), e_floor=float(floors[1]), k_floor=float(floors[2]),
                 probed_floor=float(eig[3:, 0].min()), crossings=len(roots) if positive_d else -1,
                 ham_gap=gap if np.isfinite(gap) else None, certified=valid)
    return stats, psi, eig, vectors


def repair(poles, c, n, T):
    """Exchange algorithm in Fisher coordinates, then safe fallback if needed."""
    i, j = np.triu_indices(n)
    stats, psi, eig, V = audit(poles, c, n)
    initial = {"pre_"+k:v for k, v in stats.items()}
    current, cuts, z = c.copy(), [], np.zeros(c.size)
    failed_qp = 0
    for step in range(16):
        if stats["certified"]:
            break
        # Add the worst directional violations for D,E,K and each branch.
        ordered = np.argsort(eig[3:, 0])[:8] + 3
        for h in [0, 1, 2, *ordered]:
            target = [1e-4, 3e-8, 3e-8][h] if h < 3 else 1e-4
            for r in np.flatnonzero(eig[h] < target):
                v = V[h, :, r]
                a = np.outer(psi[h], v[i]*v[j]*np.where(i == j, 1, 2)).ravel()
                grad = a @ T
                scale = np.linalg.norm(grad)
                cuts.append((grad/scale, (target - a @ c.ravel()) / scale))
        if not cuts:
            break
        A, b = map(np.asarray, zip(*cuts))
        # Scale constraints to keep numerical tolerances meaningful.
        sz = max(1., b.max(initial=0))
        res = minimize(lambda x: .5*(x@x), z/sz, jac=lambda x:x, method="SLSQP",
                       constraints=dict(type="ineq", fun=lambda x: A@x-b/sz, jac=lambda x:A),
                       options=dict(maxiter=100, ftol=1e-12))
        failed_qp += int(not res.success)
        z = res.x*sz
        current = c+(T@z).reshape(c.shape)
        stats, psi, eig, V = audit(poles, current, n)
    fallback = not stats["certified"]
    if fallback:
        # Ensure D,E,K and the proper part clear the axis. Recheck each shift.
        for h, floor in enumerate(["d_floor", "e_floor", "k_floor"]):
            current[h, i == j] += max(0., 1e-7 - stats[floor])
        for _ in range(16):
            stats = audit(poles, current, n)[0]
            if stats["certified"]:
                break
            current[0, i == j] += max(1e-4, 1e-4-stats["probed_floor"], 1e-4-stats["d_floor"])
        stats = audit(poles, current, n)[0]
    stats.update(initial, cuts=len(cuts), fallback=fallback, failed_qp=failed_qp)
    return current, stats
