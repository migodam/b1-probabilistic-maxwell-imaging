"""First-order interior-field control in the same continuous material chart."""

from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import least_squares

from shell_contract import K, polar_modes, port_map
from chart_front import ChartConfig, layout, seed, surfaces_at
from enriched import shape_bounds


def quadrature(ntheta, nradial):
    mu, w = leggauss(ntheta)
    phi = 2 * np.pi * np.arange(2 * ntheta + 1) / (2 * ntheta + 1)
    u, p = np.meshgrid(mu, phi, indexing="ij")
    radius = np.sqrt(1 - u**2)
    ray = np.stack((radius * np.cos(p), radius * np.sin(p), u), axis=-1).reshape(-1, 3)
    weight = np.repeat(w * 2 * np.pi / len(phi), len(phi))
    radial, weights = leggauss(nradial)
    return ray, weight, (1 + radial) / 2, weights / 2


class BornResponse:
    def __init__(self, ratio, directions, rule):
        k = K * ratio
        tx, pol = polar_modes(directions)
        self.rows, self.cols = np.triu_indices(len(tx))
        self.n = len(tx)
        self.q = k * (tx[self.rows] + tx[self.cols])
        self.dot = rule[0] @ self.q.T
        self.factor = k**2 / (4 * np.pi) * (pol[self.rows] * pol[self.cols]).sum(axis=1)
        self.weight, self.radial, self.radial_weight = rule[1:]

    def predict(self, x, surfaces, dr, epsilon, deps, jac):
        values = np.zeros(len(self.q), complex)
        tangent = np.zeros((len(self.q), len(x)), complex) if jac else None
        phase_center = self.factor * np.exp(1j * (self.q @ x[:3]))
        for j, surface in enumerate(surfaces):
            r = surface.r
            delta = epsilon[j] - (1 if j == 0 else epsilon[j - 1])
            ddelta = deps[j] - (0 if j == 0 else deps[j - 1])
            angular = r[:, None] * self.dot
            moment = np.einsum("q,rq->r", self.weight * r**3,
                               np.einsum("a,qar->rq", self.radial_weight * self.radial**2,
                                         np.exp(1j * angular[:, None, :] * self.radial[None, :, None])))
            values += delta * moment
            if jac:
                tangent += moment[:, None] * ddelta + delta * (
                    (self.weight[:, None] * r[:, None]**2 * np.exp(1j * angular)).T @ dr[j])
        if jac:
            tangent[:, :3] += (1j * values[:, None]) * self.q
        full = np.zeros((self.n, self.n), complex)
        full[self.rows, self.cols] = full[self.cols, self.rows] = values * phase_center
        if not jac:
            return port_map(full)[self.rows, self.cols]
        derivative = np.zeros((*full.shape, len(x)), complex)
        derivative[self.rows, self.cols] = derivative[self.cols, self.rows] = tangent * phase_center[:, None]
        wave, jacobian = port_map(full, derivative)
        return wave[self.rows, self.cols], jacobian[self.rows, self.cols]


def waves(x, cfg, engines, rule, jac):
    shapes, eps, derivatives = surfaces_at(x, cfg, rule[0], jac=jac)
    deps = np.zeros((len(eps), len(x)), complex)
    deps[0, 4:6] = [1., 1j]
    if cfg.shell:
        deps[1, layout(cfg).cavity] = [1., 1j]
    return [engine.predict(x, shapes, [a[0] for a in derivatives], eps, deps, jac) for engine in engines]


def real_rows(wave, sigma):
    return np.concatenate((wave.real, wave.imag), axis=0) * np.sqrt(2) / sigma


def fit_born(blocks, sigma):
    start = perf_counter()
    rule = quadrature(11, 8)
    engines = [BornResponse(fr, d, rule) for fr, d, _ in blocks]
    observed = np.concatenate([y for _, _, y in blocks])
    results = []
    for shell in (False, True):
        cfg = ChartConfig(outer_degree=5, thickness_degree=4 if shell else 0, shell=shell)
        interval = shape_bounds(cfg)

        def residual(x):
            return real_rows(np.concatenate(waves(x, cfg, engines, rule, False)) - observed, sigma)

        def jacobian(x):
            result = waves(x, cfg, engines, rule, True)
            return real_rows(np.concatenate([j for _, j in result]), sigma)

        for radius, fraction in ((.120, .63), (.167, .79), (.191, .87)):
            x0 = seed(cfg, [0., 0., 0., radius, 8., .20], fraction=fraction, cavity=(1.14, .02))
            fit = least_squares(residual, x0, jac=jacobian, bounds=interval, x_scale="jac",
                                max_nfev=35, ftol=2e-5, xtol=2e-5, gtol=4e-4)
            bic = 2 * fit.cost + len(fit.x) * np.log(2 * len(observed))
            results.append((bic, cfg, fit))
    bic, cfg, best = min(results, key=lambda row: row[0])
    receipt = dict(bic=float(bic), fit_sigma=float(np.sqrt(best.cost / len(observed))),
                   attempts=[dict(shell=c.shell, bic=float(b), nfev=f.nfev,
                                  njev=f.njev, stop=f.message) for b, c, f in results],
                   wall_seconds=perf_counter() - start, angular_points=len(rule[0]), radial_points=len(rule[2]))
    return best.x, cfg, receipt


def predict_born(x, cfg, requests):
    rule = quadrature(15, 10)
    return waves(x, cfg, [BornResponse(f, d, rule) for f, d in requests], rule, False)
