"""A1. Two physical contrasts, exact complete PEC field solves, no modal fit."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
import argparse
import json
import platform
import sys
from time import perf_counter
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from field import M, ZERO, GAIN, cal, cavity, direct, match, fc, loss, noise, save_csv

Q = 1000
RATIOS = np.array([.9975, .999, 1.185])
BANDS = {"single": [0], "narrow": [0, 1], "escape": [0, 2]}
METHODS = [("LM", 0., False), ("VPD1.5", 1.5, False), ("VPD12", 12., False),
           ("Fixed1.5", 1.5, True), ("Fixed12", 12., True)]
CENTER = np.array([[-2, -1, 0], [2, 0, 1]]) / 9
RADIUS = (57 / (4 * np.pi)) ** (1 / 3) / 9
AXIS = np.linspace(0, 12, 61)
START_AXIS = (np.arange(17) + .5) * 12 / 17
I = np.eye(M)


def coordinates(axis):
    return np.stack(np.meshgrid(axis, axis, indexing="xy"), -1).reshape(-1, 2)


def spheres(n):
    v = (np.arange(n) + .5) / n - .5
    grid = np.stack(np.meshgrid(v, v, v, indexing="ij"), -1)
    return np.linalg.norm(grid[..., None, :] - CENTER, axis=-1) < RADIUS


def acquire(out):
    """No prediction grid, solver or trial history enters the acquisition."""
    chi = np.array([5., 11.])
    masks = spheres(20)
    used = masks.any(-1)
    assert np.all(masks.sum((0, 1, 2)) == 208)
    physical = masks[used] @ chi
    f = fc * RATIOS
    s0, s, y, resid = [], [], [], []
    for j, raw in enumerate(cavity(20, Q, f=f, mask=used, level=1)):
        u, err = direct(raw, physical, loss(f)[j])
        s0.append(cal(match(raw)[2]))
        s.append(cal(u))
        resid.append(err)
        y.append(noise(s[-1], s0[-1], 60, 36121571 + j))
    np.savez_compressed(out / "packets.npz", S=y, clean=s, blank=s0, f=f,
                        q=Q, chi=chi, fine=masks, inv=spheres(9), residual=resid,
                        ids=["vpd_a1_balls_f%d" % j for j in range(len(f))])


def transpose(x):
    return x.swapaxes(-1, -2)


def fro2(x):
    return np.sum(x.real ** 2 + x.imag ** 2, axis=(-1, -2))


class Resonator:
    """Supports are known, both contrasts are free. Outer vacuum has zero current."""
    def __init__(self, freq):
        masks = spheres(9)
        used = masks.any(-1)
        assert np.all(masks.sum((0, 1, 2)) == 19)
        self.m = np.repeat(masks[used].astype(float), 3, axis=0)
        self.g, self.b, self.blank = map(np.asarray, zip(*[
            (g, b[:, :M].copy(), t[:M, :M].copy())
            for g, b, t in map(match, cavity(9, Q, f=freq, mask=used))]))
        self.alpha = loss(freq)
        self.diag = np.arange(len(self.m))
        self.count = 0
        self.residual = 0.

    def solve(self, x, freq, deriv=True):
        """Return T and its two reciprocal dyadic derivatives."""
        nt = len(x)
        t = np.empty((nt, len(freq), M, M), complex)
        jac = np.empty((nt, len(freq), 2, M, M), complex) if deriv else None
        self.count += nt * len(freq)
        xx = x @ self.m.T
        for k, j in enumerate(freq):
            a, g, b = self.alpha[j], self.g[j], self.b[j]
            for i in range(0, nt, 32):
                sl = slice(i, i + 32)
                v = a * xx[sl]
                matrix = -g * v[:, None, :]
                matrix[:, self.diag, self.diag] += 1
                w = np.linalg.solve(matrix, np.broadcast_to(b, (len(v), *b.shape)))
                r = np.linalg.norm(matrix @ w - b, axis=-2) / np.linalg.norm(b, axis=0)
                if not np.max(r) <= 1.e-8:
                    raise ArithmeticError(float(np.max(r)))
                self.residual = max(self.residual, float(np.max(r)))
                t[sl, k] = self.blank[j] + b.T @ (v[:, :, None] * w)
                if deriv:
                    for p in range(2):
                        jac[sl, k, p] = transpose(w) @ ((a * self.m[:, p, None]) * w)
        return t, jac


def weights(T, h):
    return np.linalg.inv(I - 1j * h * T) if h else I


class Target:
    def __init__(self, blank, y, h, fixed=None):
        self.u = (y + transpose(y)) * .5
        self.h = h
        self.lu = weights(self.u, h)
        self.left = None if fixed is None else weights(fixed, h)
        self.den = fro2(weights(blank, h) @ (blank - self.u) @ self.lu)

    def eval(self, t, jac=None):
        l = weights(t, self.h) if self.left is None else self.left
        res = l @ (t - self.u) @ self.lu
        sq = fro2(res)
        f = np.mean(sq / self.den, axis=1)
        if jac is None:
            return f, sq.sum(1)
        # For fixed weights the right factor stays L_U, including at x_0.
        r = l if self.left is None else self.lu
        normf = np.sqrt(self.den * self.den.size)[None, :, None, None]
        d0 = (l @ jac[:, :, 0] @ r) / normf
        d1 = (l @ jac[:, :, 1] @ r) / normf
        e = res / normf

        def dot(a, b):
            return np.einsum("ijkl,ijkl->i", a.conj(), b).real
        g = np.column_stack([dot(d0, e), dot(d1, e)])
        hess = np.column_stack([dot(d0, d0), dot(d0, d1), dot(d1, d1)])
        return f, g, hess


def step(x, g, hess, damp):
    """Minimize the damped quadratic exactly on the 2D box (interior or edge)."""
    dx, dy = g.T
    a, b, c = hess.T
    d = np.maximum(.5 * (a + c), 1.e-15) * damp
    a, c = a + d, c + d
    det = a * c - b * b
    x1, x2 = x.T

    def xc(z):
        return np.clip(z, -x1, 12 - x1)

    def yc(z):
        return np.clip(z, -x2, 12 - x2)

    u = np.stack([xc((b * dy - c * dx) / det), -x1, 12 - x1,
                  xc((-dx + b * x2) / a), xc((-dx - b * (12 - x2)) / a)])
    v = np.stack([yc((b * dx - a * dy) / det),
                  yc((-dy + b * x1) / c), yc((-dy - b * (12 - x1)) / c),
                  -x2, 12 - x2])
    z = u * (dx + a * u / 2 + b * v) + v * (dy + c * v / 2)
    ix = np.argmin(z, axis=0), np.arange(len(x))
    return np.clip(x + np.column_stack([u[ix], v[ix]]), 0., 12.)


def run(model, y, freq, start, cached, method, peak, fixed):
    x = start.copy()
    path = [x.copy()]
    grad0 = None
    approved = []
    t_all, j_all = cached
    terms = []
    current = None
    # All forward calls and accepted states are internal to this path.
    for j, h in enumerate(peak * np.array([1., .2, .04, 0.])):
        active = freq[-1:] if method == "Reverse" and j < 2 else freq
        if active != current:
            if current is None:
                t, jac = t_all[:, active].copy(), j_all[:, active].copy()
            else:
                t, jac = model.solve(x, active)
            current = active
        target = Target(model.blank[active], y[active], h, t_all[:, active] if fixed else None)
        damp = np.full(len(start), .3)
        val, g, hess = target.eval(t, jac)
        if grad0 is None:
            grad0 = g.copy()
        for _ in range(6):
            xn = step(x, g, hess, damp)
            tn, jn = model.solve(xn, active)
            vn, gn, hn = target.eval(tn, jn)
            accept = vn < val
            x[accept] = xn[accept]
            t[accept] = tn[accept]
            jac[accept] = jn[accept]
            g[accept] = gn[accept]
            hess[accept] = hn[accept]
            val[accept] = vn[accept]
            damp = np.clip(damp * np.where(accept, .43, 5.5), 1.e-6, 1.e9)
            path.append(x.copy())
            approved.append(accept)
            terms.append(val.copy())
    return np.array(path), grad0, t, np.array(approved), np.array(terms)


def train(out):
    with np.load(out / "packets.npz") as data:
        f = data["f"]
        y = (data["S"] - ZERO * I) / GAIN
    t0 = perf_counter()
    model = Resonator(f)
    start = coordinates(START_AXIS)
    cached = model.solve(start, list(range(len(f))))
    setup = perf_counter() - t0
    print("A1 common", round(setup, 2), flush=True)
    meta = []
    for band, freq in BANDS.items():
        methods = METHODS + ([("Reverse", 0., False)] if len(freq) == 2 else [])
        results = []
        for name, peak, fixed in methods:
            c0 = model.count
            begin = perf_counter()
            result = run(model, y, freq, start, cached, name, peak, fixed)
            wall = perf_counter() - begin
            results.append(result)
            meta.append(dict(band=band, method=name, sec=wall, solves=model.count-c0))
            print("A1", band, name, round(wall, 3), flush=True)
        np.savez_compressed(out / ("sealed_" + band + ".npz"),
                            names=[r[0] for r in methods], freq=freq,
                            **dict(zip(("trajectory", "grad0", "prediction", "accepted", "stage_val"),
                                       map(np.stack, zip(*results)))))
    return model, y, cached, setup, meta


def landscape(model, y, cached, out):
    t0 = perf_counter()
    # Keep array sizes bounded for host CPU by splitting the 2D parameter grid.
    size = len(AXIS)
    grid = coordinates(AXIS)
    scores = {band: [] for band in BANDS}
    for i in range(0, len(grid), 256):
        t, _ = model.solve(grid[i:i + 256], list(range(len(y))), deriv=False)
        for band, freq in BANDS.items():
            vals = []
            for _, peak, fixed in METHODS:
                t0fixed = cached[0][0, freq] if fixed else None
                target = Target(model.blank[freq], y[freq], peak, t0fixed)
                vals.append(np.stack(target.eval(t[:, freq])))
            scores[band].append(np.stack(vals))
    surfaces = {band: np.concatenate(rows, axis=-1).reshape(len(METHODS), 2, size, size)
                for band, rows in scores.items()}
    return surfaces, perf_counter() - t0


def grade(out, surfaces, meta):
    with np.load(out / "packets.npz") as data:
        truth, blank, obs = data["chi"], data["blank"], data["S"]
    rows = []
    m = len(START_AXIS)
    for band, freq in BANDS.items():
        with np.load(out / ("sealed_" + band + ".npz")) as d:
            path, grad, pred, names = (d[k] for k in ("trajectory", "grad0", "prediction", "names"))
            online = d["stage_val"][:, -1]
        assert np.isfinite(path).all() and np.all((path >= 0) & (path <= 12))
        diff = truth - path[:, 0]
        cos = -np.sum(grad * diff, -1) / np.maximum(
            np.linalg.norm(grad, axis=-1) * np.linalg.norm(diff, axis=-1), 1.e-30)
        chi_rel = np.linalg.norm(path[:, -1] - truth, axis=-1) / np.linalg.norm(truth)
        raw_rel = np.sqrt(fro2(cal(pred) - obs[freq]).sum(-1)
                          / fro2(obs[freq] - blank[freq]).sum())
        y = (obs[freq] - ZERO * I) / GAIN
        y = (y + transpose(y)) * .5
        b = (blank[freq] - ZERO * I) / GAIN
        physical = np.mean(fro2(pred - y) / fro2(y - b), -1)
        if not np.allclose(physical, online, rtol=1.e-7, atol=1.e-10):
            raise ArithmeticError("physical readout does not match final stage")
        floor = float(surfaces[band][0, 0].min())
        passed = (chi_rel < .2) & (raw_rel < .1)
        near = physical <= 1.05 * floor
        vals = dict(passed=passed, cosine=cos, chi_rel=chi_rel,
                    raw_rel=raw_rel, physical=physical, near=near)
        np.savez_compressed(out / (band + ".npz"),
            names=names, surface_names=[r[0] for r in METHODS], chi=truth, ratio=RATIOS[freq],
            axis=AXIS, start_axis=START_AXIS, surface=surfaces[band][:, 0],
            unscaled=surfaces[band][:, 1], trajectory=path.reshape(len(names), -1, m, m, 2),
            **{k: v.reshape(len(names), m, m) for k, v in vals.items()})
        for i, name in enumerate(names):
            r = next(v for v in meta if v["band"] == band and v["method"] == name)
            rows.append(dict(**r, starts=m*m, aligned=int((cos[i] > 0).sum()),
                   passed=int(passed[i].sum()), parameter=int((chi_rel[i] < .2).sum()),
                   wave=int((raw_rel[i] < .1).sum()), near=int(near[i].sum()),
                   gain=int((passed[i] & ~passed[0]).sum()),
                   lost=int((~passed[i] & passed[0]).sum()),
                   chi_median=np.median(chi_rel[i]), raw_median=np.median(raw_rel[i]),
                   physical_median=np.median(physical[i]), grid_min=floor))
            print("A1 grade", band, name, rows[-1]["passed"], rows[-1]["near"], flush=True)
    save_csv(out / "summary.csv", rows)


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    t0 = perf_counter()
    acquire(out)
    acquisition = perf_counter() - t0
    print("A1 acquire", round(acquisition, 3), flush=True)
    model, y, cached, setup, meta = train(out)
    surfaces, atlas = landscape(model, y, cached, out)
    grade(out, surfaces, meta)
    report = dict(python=platform.python_version(), scipy=scipy.__version__, numpy=np.__version__,
                  machine=platform.machine(), cpu_threads=1, acquisition=acquisition,
                  setup=setup, landscape=atlas, total=perf_counter()-t0,
                  residual=model.residual, solves=model.count)
    (out / "runtime.json").write_text(json.dumps(report, indent=2))
    print("A1 done", report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args().out)
