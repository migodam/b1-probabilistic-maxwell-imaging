"""Voxel CIE-I and CSI for a reciprocal PEC cavity, with a common physical audit.

Rows of G and B are voxel-major, with three consecutive polarization components.
The only data are training-port increments Y in the B.T @ J convention.
See CURRENTS_ZH.md for the two auxiliary objectives and adaptations.
"""
from __future__ import annotations
import numpy as np


def _adj(A):
    return A.conj().swapaxes(-2, -1)


def _power(A):
    """Shape (frequencies, 1, sources)."""
    return np.sum(A.real*A.real+A.imag*A.imag, axis=1, keepdims=True)


def _dot(A, B):
    return np.sum(A.real*B.real+A.imag*B.imag, axis=1, keepdims=True)


def _div(numerator, denominator, default=0.):
    return np.divide(numerator, denominator, out=np.full_like(numerator, default),
                     where=denominator > 0)


def _delta(inc, prev):
    # Exact zero-to-zero contributes zero. A change from zero is not convergence.
    p, p0 = _power(inc), _power(prev)
    if np.any((p0 == 0.) & (p > 0.)):
        return np.inf
    return float(np.sqrt(_div(p, p0).mean()))


def _dpcs(H, data, noise_relative):
    """Hard TSVD data block and its orthogonal complement (SOM)."""
    U, s, Vh = np.linalg.svd(H, full_matrices=False)
    tol = max(float(noise_relative), np.finfo(float).eps*max(H.shape[-2:]))
    use = s > s[:, :1]*tol
    Vh = Vh * use[:, :, None]
    V = _adj(Vh)
    qd = V @ ((_adj(U) @ data) * _div(np.ones_like(s), s)[:, :, None])
    def project(g):
        return g - V @ (Vh @ g)
    return qd, project, use.sum(axis=1)


def _bp(H, data):
    """One exact data line search from zero per source."""
    g = _adj(H) @ data
    return g * _div(_power(g), _power(H @ g))


def _shifts(method, nsteps):
    if method == 'CIE':
        if nsteps < 2:
            raise ValueError("CIE needs at least two alternating steps")
        return [(6., nsteps//2), (1., nsteps)]
    if method == 'CSI':
        return [(0., nsteps)]
    raise ValueError("Use CIE or CSI")


def _weights(method, x3, B, data):
    """Data normalization and frozen state normalization for the next PR step."""
    if method == 'CIE':
        ns = B.shape[0]*B.shape[2]
        wb, wd = _power(B), _power(data)
        return (1./(ns*np.maximum(wd, max(float(wd.max())*1e-24, 1e-300))),
                1./(ns*np.maximum(wb, max(float(wb.max())*1e-24, 1e-300))))
    return (1./max(float(_power(data).sum()), 1e-300),
            1./max(float(_power(x3*B).sum()), 1e-18*float(_power(B).sum()), 1e-300))


def _material(q, E, x, beta, ws, penalty):
    # Scale-normalized sum of squares in u=x/(1+beta*x), common to all tones.
    lam2 = (beta*beta if beta else 1.)
    z = E + beta*q
    n = x.size
    def pool(v):
        return (v*ws).reshape(len(v), n, 3, -1).sum(axis=(0, 2, 3))*lam2
    aa = pool(z.real*z.real+z.imag*z.imag)
    ab = pool(z.real*q.real+z.imag*q.imag)
    old = x/(1.+beta*x)
    upper = 12./(1.+12.*beta)
    optimum = np.clip(np.divide(ab, aa, out=old.copy(), where=aa > 0), 0., upper)
    raw = np.clip(optimum/(1.-beta*optimum), 0., 12.)
    if penalty is None:
        return raw, 0.
    # Minimize the same real TV in x, never TV on a rescaled contrast.
    # Objective differences use a quadratic completion to avoid cancellation.
    def assess(y):
        val, g = penalty(y)
        inv = 1./(1.+beta*y)
        u = y*inv
        f = (u-optimum) @ (aa*(u+optimum)-2.*ab) + val
        grad = 2.*(aa*u-ab)*inv**2 + np.asarray(g).reshape(n)
        return float(f), grad, 2.*aa*inv**4, float(val)
    x_ls, x_ini = assess(raw), assess(x)
    if x_ls[0] <= x_ini[0]:
        x, state = raw, x_ls
    else:
        state = x_ini
    # Two safeguarded diagonal steps. The analytic box LS remains exact for zero TV.
    for _ in range(2):
        f, grad, h, reg = state
        direction = np.clip(x-grad/np.maximum(h, max(float(h.max())*1.e-5, 1.e-20)),
                            0., 12.)-x
        slope = float(direction @ grad)
        if slope >= -1e-17:
            break
        for scale in (1., .25, .0625, .015625, .00390625, .0009765625):
            trial = x + scale*direction
            cand = assess(trial)
            if cand[0] <= f + 1.e-4*scale*slope:
                x, state = trial, cand
                break
        else:
            break
    return np.clip(x, 0., 12.), state[3]


def _gradient(q, E, d, x3, w, wd, ws, Gh, Hh):
    z = (q-x3*E)*(w*w*ws)
    return Hh @ (wd*d) + z - Gh @ (x3*z)


def _step(g, older, G, H, x3, w, wd, ws):
    # Sourcewise Polak-Ribiere+, with restart after a change of material.
    p = -g
    if older is not None:
        old_g, old_p = older
        coeff = np.maximum(_div(_dot(g, g-old_g), _power(old_g)), 0.)
        p += old_p*coeff
        p = np.where(_dot(g, p) < 0., p, -g)
    dq = G @ p
    dy = H @ p
    curvature = wd*_power(dy) + ws*_power(w*(p-x3*dq))
    a = _div(-_dot(g, p), curvature)
    return p*a, dq*a, dy*a, (g, p)


def solve(method, G, B, Y, alpha, x0, penalty, emit, nsteps, noise_relative=0.,
          csi_bp=True):
    """Return the stop reason. emit(x, stage, iteration, aux) does the true audit.

    q=J/alpha; Y is the measured increment before dividing by alpha. noise_relative
    is a relative amplitude, e.g. 1e-3 for 60 dB. Only CIE uses it to set the rank.
    True csi_bp charges and audits a BP-to-material step before the first CSI
    current iteration. All callbacks use copies. TimeoutError propagates.
    """
    method = str(method).upper()
    x = np.asarray(x0, float).reshape(-1).copy()
    a = np.asarray(alpha, np.complex128).reshape(-1, 1, 1)
    B, Y = np.asarray(B, np.complex128), np.asarray(Y, np.complex128)
    G = np.asarray(G, np.complex128)
    if (x.size*3 != B.shape[1] or len(a) != len(B) or
        G.shape != (len(a), 3*x.size, 3*x.size) or
        Y.shape != (len(a), B.shape[2], B.shape[2])):
        raise ValueError("Expected voxel-major G, B and square Y at each tone")
    if nsteps <= 0 or noise_relative < 0 or np.any((x < 0) | (x > 12)):
        raise ValueError("Invalid budget, relative noise or initial material")
    shifts = _shifts(method, int(nsteps))
    H, G = B.swapaxes(1, 2)*a, G*a
    Gh, Hh = _adj(G), _adj(H)
    cie = method == 'CIE'
    if cie:
        qd, project, _ = _dpcs(H, Y, noise_relative)
        q = qd.copy()
    else:
        q = _bp(H, Y)
        qd = np.zeros_like(q)
    E, d = B+G @ q, H @ q-Y
    x3 = np.repeat(x, 3)[None, :, None]
    wd, ws = _weights(method, x3, B, Y)
    if not cie and csi_bp:
        x, reg = _material(q, E, x, 0., ws, penalty)
        x3 = np.repeat(x, 3)[None, :, None]
        aux = (wd*_power(d)).sum() + (ws*_power(q-x3*E)).sum() + reg
        if not np.isfinite(aux) or not np.isfinite(x).all():
            raise FloatingPointError("Nonfinite BP initialization")
        emit(x.copy(), 0, 0, float(aux))
    k, stops = 0, []
    for stage, (beta, endpoint) in enumerate(shifts, 1):
        older = None
        while k < endpoint:
            if not cie:
                wd, ws = _weights(method, x3, B, Y)
            w = beta/(1.+beta*x3) if cie else 1.
            g = _gradient(q, E, d, x3, w, wd, ws, Gh, Hh)
            if cie:
                g = project(g)
            dq, dE, dd, older = _step(g, older, G, H, x3, w, wd, ws)
            change = _delta(dq, q-qd)
            q += dq
            E += dE
            d += dd
            k += 1
            # Re-anchor the recurrences in physical coordinates on long runs.
            if k % 32 == 0:
                if cie:
                    q = qd + project(q-qd)
                E, d = B+G @ q, H @ q-Y
            new_x, reg = _material(q, E, x, beta, ws, penalty)
            stationary = change == 0. and np.array_equal(x, new_x)
            x = new_x
            x3 = np.repeat(x, 3)[None, :, None]
            gate = cie and change < .001 and (change > 0. or stationary)
            last = gate or stationary or k == endpoint
            if last or k == 1 or k % 4 == 0:
                w = beta/(1.+beta*x3) if cie else 1.
                aux = (wd*_power(d)).sum() + (ws*_power(w*(q-x3*E))).sum() + reg
                if not np.isfinite(aux) or not np.isfinite(x).all():
                    raise FloatingPointError("Nonfinite auxiliary objective or material")
                emit(x.copy(), stage, k, float(aux))
            if last:
                stops.append('stationary' if stationary else 'coefficient' if gate else 'limit')
                break
    return '+'.join(stops)


def _example(scale, seed):
    # Tiny reciprocal systems to test arithmetic, never used as cavity evidence.
    rng = np.random.default_rng(seed)
    nf, n, m = 2, 8, 12
    a = np.array([1.+.008j, 1.+.003j])
    c = rng.normal(size=(nf, 3*n, 3*n))*.027
    G = .5*(c+c.swapaxes(1, 2)) + .02j*np.eye(3*n)
    B = rng.normal(size=(nf, 3*n, m))*.1 + .02j
    u = rng.normal(size=(nf, 3*n+m, 1))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    pole = np.array([scale*(.6+.25j), -scale*(.3-.08j)])[:, None, None]
    P = pole*u*u.swapaxes(1, 2)
    G += P[:, :3*n, :3*n]
    B += P[:, :3*n, 3*n:]
    xt = rng.uniform(.3, 2., size=n)
    def forward(x):
        X = a[:, None, None]*np.repeat(x, 3)[None, :, None]
        j = np.linalg.solve(np.eye(3*n)-X*G, X*B)
        return B.swapaxes(1, 2) @ j
    return G, B, forward(xt), a, xt, forward


def selftest():
    """Audit the complex derivative, line search, TSVD, TV block, gate and BP."""
    if not __debug__:
        raise RuntimeError("run selftest without -O")
    from numpy.linalg import norm
    G, B, Y, a, truth, forward = _example(2., 20261213)
    H = a[:, None, None]*B.swapaxes(1, 2)
    K = G*a[:, None, None]
    rng = np.random.default_rng(45)
    def arr():
        return rng.normal(size=B.shape)+1j*rng.normal(size=B.shape)
    def tv(x):
        diff = np.diff(x)
        dist = np.hypot(.05, diff)
        return .001*(dist-.05).sum(), -.001*np.diff(np.r_[0., diff/dist, 0.])
    for cut in [0., .35]:
        qd, proj, ranks = _dpcs(H, Y, cut)
        ref = np.linalg.pinv(H, rcond=cut) @ Y
        assert norm(ref-qd) <= 1e-11*norm(ref)
        v = proj(arr())
        assert norm(proj(v)-v) <= 1.e-11*norm(v)
        if not cut:
            assert norm(H @ (qd+v)-Y) < 1.e-11*norm(Y)
        else:
            assert np.any(ranks < H.shape[1])
        print('SVD cutoff', cut, 'rank', ranks, 'relative DPCS gap', norm(ref-qd)/norm(ref))
    x = rng.uniform(.02, 8., size=truth.size)
    x3 = np.repeat(x, 3)[None, :, None]
    for method, beta in [('CSI', 0.), ('CIE', 6.), ('CIE', 1.)]:
        q = qd + proj(arr()*.03) if beta else _bp(H, Y)
        E, d = B+K @ q, H @ q-Y
        wd, ws = _weights(method, x3, B, Y)
        w = beta/(1.+beta*x3) if beta else 1.
        def cost(mat, cur):
            mc = np.repeat(mat, 3)[None, :, None]
            r = (cur-mc*(B+K @ cur))*((beta or 1.)/(1.+beta*mc))
            return float((wd*_power(H @ cur-Y)).sum()+(ws*_power(r)).sum()+tv(mat)[0])
        g = _gradient(q, E, d, x3, w, wd, ws, _adj(K), _adj(H))
        z = arr()
        if beta:
            g = proj(g)
            z = proj(z)
        der = 2*np.vdot(g, z).real
        fd = (cost(x, q+1e-6*z)-cost(x, q-1e-6*z))/2.e-6
        err = abs(der-fd)/max(1., abs(der))
        assert err < 1.e-7
        dq, dE, dd, _ = _step(g, None, K, H, x3, w, wd, ws)
        assert norm(dE-K @ dq)+norm(dd-H @ dq) < 1e-11
        assert cost(x, q+dq) <= cost(x, q)
        assert cost(x, q+dq) <= min(cost(x, q+1.01*dq), cost(x, q+.99*dq))+1e-12
        y, reg = _material(q+dq, E+dE, x, beta, ws, tv)
        assert 0. <= y.min() <= y.max() <= 12. and abs(reg-tv(y)[0]) < 1.e-12
        assert cost(y, q+dq) <= cost(x, q+dq)+1.e-12
        p = a[:, None, None]**-1*np.linalg.solve(
            np.eye(3*len(truth))-np.repeat(truth, 3)[None, :, None]*K,
            a[:, None, None]*np.repeat(truth, 3)[None, :, None]*B)
        est, _ = _material(p, B+K @ p, x, beta, ws, None)
        assert norm(truth-est)/norm(truth) < 1.e-11
        print('gradient relative gap', method, beta, err, 'truth LS error', norm(truth-est)/norm(truth))
    r = np.ones((1, 6, 2), complex)
    inc = r * np.array([.0003, .003])[None, None, :]
    check = np.sqrt((.0003**2+.003**2)/2.)
    assert abs(_delta(inc, r)-check) < 1.e-14 and check > 1.e-3
    assert np.isinf(_delta(inc, 0*r)) and _delta(0*r, 0*r) == 0.
    for scale in (0., 4.):
        G, B, Y, a, truth, forward = _example(scale, 20261213)
        start = np.full_like(truth, .025)
        for method, bp in [('CIE', False), ('CSI', False), ('CSI', True)]:
            hist = []
            def emit(z, stage, k, aux):
                assert np.isfinite(aux) and 0 <= z.min() <= z.max() <= 12.
                hist.append([norm(forward(z)-Y)/norm(Y), norm(z-truth)/norm(truth), k])
            stop = solve(method, G, B, Y, a, start, None, emit, 120, csi_bp=bp)
            score, rel, k = min(hist)
            assert score < norm(Y-forward(start))/norm(Y)
            print('toy', scale, method, 'bp-LS', bp, stop, 'best audited', k, 'data', score, 'material', rel)
    try:
        def timeout(*_):
            raise TimeoutError
        solve('CIE', G, B, Y, a, start, tv, timeout, 12)
    except TimeoutError:
        pass
    else:
        raise RuntimeError("timing exception was swallowed")


if __name__ == '__main__':
    selftest()

