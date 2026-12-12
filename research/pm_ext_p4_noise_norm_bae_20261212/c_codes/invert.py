"""Online. The only input directory read by solve() is legal/. No fault metadata."""
from common import (np, RUN, COUNT, ACTIVE, FIT_FREQS, METHODS, coded, upper, write_npz, write_json)
from scipy import linalg
from stages import _canonical
from time import perf_counter, process_time
from itertools import product
from datetime import datetime, timezone
from contract import UPPER


def weights(r, method):
    """Return sum rho(t) and one IRLS weight d rho / dt per complex datum."""
    t = r.real**2 + r.imag**2
    if method == 'L2':
        return t.sum(), np.ones_like(t)
    if method == 'Huber':
        h = 2.45
        d = np.sqrt(t)
        return np.where(d <= h, t, 2*h*d - h*h).sum(), h/np.maximum(h,d)
    if method in ('Student','BlockT'):
        m = 10 if method == 'BlockT' else 1
        z = t.reshape(-1,m).sum(axis=1)
        nu = 4.
        return (nu+2*m)*np.log1p(z/nu).sum(), np.repeat((nu+2*m)/(nu+z), m)
    p = float(method[2:])
    e = .25
    norm = (2+e)**(1-p/2)
    return (2/p)*norm*((t+e)**(p/2)-e**(p/2)).sum(), norm*(t+e)**(p/2-1)


def matrix(u):
    s = np.empty((16,16), complex)
    s[UPPER] = u
    s.T[UPPER] = u
    return s


def lm(center, gamma, data, sigma, x, ridge, method, cap):
    """Complex LM on reciprocal S. Only upper-triangular observations are charged."""
    y = upper(data).ravel()

    def evaluate(z):
        wave, tangent = coded(matrix(z), gamma, derivative=True)
        r = (upper(wave).ravel()-y)/sigma
        cost, w = weights(r, method)
        z0 = z-center
        return cost+ridge*np.vdot(z0,z0).real, r, tangent/sigma, w

    damping = 1e-3
    nfev, accepted, stop = 1, 0, 'limit'
    current = evaluate(x)
    fresh = True
    while nfev < cap:
        cost, r, j, w = current
        if fresh:
            a = j*np.sqrt(w[:,None])
            # zherk returns upper triangle of a^H a. Solve using this triangle only.
            normal = linalg.blas.zherk(1., np.asfortranarray(a), trans=2, lower=0)
            normal.flat[::len(normal)+1] += ridge
            gradient = j.conj().T @ (w*r) + ridge*(x-center)
            scales = normal.diagonal().real.copy()
            g = np.max(np.abs(gradient)/np.sqrt(scales))
            if g <= 1e-6*max(1.,np.sqrt(cost)):
                stop = 'gradient'
                break
            fresh = False
        system = normal.copy(order='F')
        system.flat[::len(system)+1] += damping*scales
        step = linalg.cho_solve(linalg.cho_factor(system, overwrite_a=True, check_finite=False),
                                -gradient, check_finite=False)
        if np.linalg.norm(step) <= 1e-10*(1+np.linalg.norm(x)):
            stop = 'step'
            break
        nfev += 1
        trial = evaluate(x+step)
        predicted = np.vdot(step, damping*scales*step-gradient).real
        ratio = (cost-trial[0])/predicted if predicted > 0 else -np.inf
        if np.isfinite(trial[0]) and ratio > 1e-4:
            current = trial
            x = x+step
            fresh = True
            accepted += 1
            damping = max(1e-12, damping*max(1/3,1-(2*min(ratio,1)-1)**3))
            if cost-trial[0] <= 1e-8*max(1.,cost):
                stop = 'relative'
                break
        else:
            damping *= 4
            if damping > 1e12:
                stop = 'damping'
                break
    cost, r, j, w = current
    return x, dict(nfev=nfev, accepted=accepted, stop=stop,
                   cost=cost, fit_sigma=np.sqrt(np.mean(abs(r)**2)/2), w=w.reshape(24,10))


def solve(design, data, dest):
    with np.load(data) as d:
        y, sigma = d['y'], float(d['sigma'])
    records = []
    for fi, (b, gamma, wave, held) in enumerate(zip(design['background'], design['gamma'], y, design['new_gamma'])):
        tic, cpu = perf_counter(), process_time()
        center = b[UPPER]
        x0, shared = lm(center, gamma, wave, sigma, center, 4/.06**2, 'L2', 10)
        base_s, base_cpu = perf_counter()-tic, process_time()-cpu
        for method in METHODS:
            tic, cpu = perf_counter(), process_time()
            x, record = lm(center, gamma, wave, sigma, x0.copy(), 1/.06**2, method, 60)
            sc, signs, gap, _ = _canonical(matrix(x), b, ACTIVE)
            pred = coded(sc, held)
            smax = np.linalg.svd(sc, compute_uv=False)[0]
            record.update(warm_nfev=shared['nfev'], warm_stop=shared['stop'], s=sc, held=pred,
                          smax=smax, gap=gap, signs=signs, seconds=perf_counter()-tic+base_s,
                          cpu=process_time()-cpu+base_cpu, warm_seconds=base_s)
            records.append(record)
    out = {}
    for key in records[0]:
        v = np.array([r[key] for r in records])
        out[key] = v.reshape(len(FIT_FREQS),len(METHODS),*v.shape[1:])
    if not all(np.isfinite(v).all() for v in out.values() if v.dtype.kind != 'U'):
        raise ArithmeticError('nonfinite result')
    write_npz(dest, **out)


def run():
    start = perf_counter()
    with np.load(RUN/'legal'/'design.npz') as d:
        design = dict(d)
    files = []
    for i in range(COUNT):
        path = RUN/'predictions'/f'{i:03d}.npz'
        if not path.exists():
            solve(design, RUN/'legal'/path.name, path)
        with np.load(path) as d:
            assert d['held'].shape == (4,7,24,4,4) and d['s'].shape == (4,7,16,16)
            assert np.isfinite(d['held']).all() and np.isfinite(d['s']).all()
        files.append(path.name)
        print(f'{i+1:2d}/{COUNT} at {perf_counter()-start:.1f} s',flush=True)
    write_json(RUN/'sealed.json', dict(files=files, finished=datetime.now(timezone.utc).isoformat(),
                                      methods=list(METHODS), last_run_s=perf_counter()-start))


if __name__ == '__main__':
    run()
