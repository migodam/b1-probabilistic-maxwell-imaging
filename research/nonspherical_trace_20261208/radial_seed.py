"""Spherical transmission used to start both topology candidates from fitted waves."""

import numpy as np
from scipy.optimize import least_squares

from chart_front import K, polar_modes, port_map
from trace_maxwell import Surface, far_matrix, incident_trace, radial, trace_grid


def channel(r, epsilon, k, ell, outgoing):
    z = k * np.sqrt(epsilon) * r
    value, slope = radial(ell, np.asarray([z]), outgoing)
    return r * value[0], value[0] + z * slope[0]


class RadialBlock:
    def __init__(self, ratio, directions, degree=7):
        grid = trace_grid(degree)
        self.degree = degree
        self.k = K * ratio
        self.orders = np.arange(1, degree+1)
        self.degree_index = grid.basis.ell - 1
        self.modes, pol = polar_modes(directions)
        self.triangle = np.triu_indices(len(self.modes))
        radius = .173
        centre = np.zeros(3)
        surface = Surface(np.full(len(grid.weight), radius), np.zeros((len(grid.weight), 2)))
        ea, eb, ha, hb = (-incident_trace(grid, surface, centre, self.modes, pol, self.k)).reshape(
            4, len(self.degree_index), len(self.modes))
        u, v = channel(radius, 1., self.k, self.orders, False)
        b = u[self.degree_index, None] / radius
        c = v[self.degree_index, None] / (self.k * radius)
        norm = abs(b)**2+abs(c)**2
        self.incident_m = (-b.conj()*eb+1j*c.conj()*ha)/norm
        self.incident_n = (c.conj()*ea-1j*b.conj()*hb)/norm
        self.far = far_matrix(degree, -self.modes, pol, self.k, centre,
                              np.ones(len(self.degree_index)))

    def response(self, x, cavity):
        radius, eps = x[3], complex(*x[4:6])
        u, v = channel(radius, eps, self.k, self.orders, False)
        if len(x) == 7:
            inner_radius = radius * x[6]
            core_u, core_v = channel(inner_radius, cavity, self.k, self.orders, False)
            j, dj = channel(inner_radius, eps, self.k, self.orders, False)
            h, dh = channel(inner_radius, eps, self.k, self.orders, True)
            ho, dho = channel(radius, eps, self.k, self.orders, True)
            determinant = j * dh - h * dj
            # TM uses continuity of epsilon^{-1} u'; TE uses continuity of u'.
            rates = np.stack((core_v, core_v * eps / cavity))
            coefficients_j = (dh * core_u - h * rates) / determinant
            coefficients_h = (-dj * core_u + j * rates) / determinant
            u_inside = coefficients_j * u + coefficients_h * ho
            v_inside = coefficients_j * v + coefficients_h * dho
            v_inside[1] /= eps
        else:
            u_inside = np.stack((u, u))
            v_inside = np.stack((v, v/eps))
        j, dj = channel(radius, 1., self.k, self.orders, False)
        h, dh = channel(radius, 1., self.k, self.orders, True)
        t = (v_inside * j - u_inside * dj) / (u_inside * dh - v_inside * h)
        scattering = np.vstack((t[0, self.degree_index, None]*self.incident_m,
                                t[1, self.degree_index, None]*self.incident_n))
        phase = np.exp(1j*self.k*(self.modes @ x[:3]))
        return port_map((self.far @ scattering)*phase[:, None]*phase[None])[self.triangle]


def radial_candidates(packets, shell, cavity):
    blocks = [RadialBlock(f, directions) for f, directions, _ in packets]
    target = np.concatenate([wave for _, _, wave in packets])
    lower = [-.11, -.11, -.11, .086, 1.025, 0.]
    upper = [.11, .11, .11, .238, 13.4, .83]
    if shell:
        lower.append(.34)
        upper.append(.94)

    def residual(x):
        z = (np.concatenate([block.response(x, cavity) for block in blocks])-target) / 2.e-4
        return np.r_[z.real, z.imag]

    starts = ((.126, 9.2, .62), (.160, 6.6, .78), (.194, 9.1, .87))
    fits = []
    calls = 0
    for r, e, f in starts:
        x = [0., 0., 0., r, e, .24] + ([f] if shell else [])
        fit = least_squares(residual, x, bounds=(lower, upper), x_scale='jac', max_nfev=32,
                            ftol=3e-6, xtol=3e-6, gtol=2e-5)
        fits.append((fit.cost, fit.x))
        calls += (fit.nfev + (len(x) * fit.njev if fit.njev else 0))*len(blocks)
    return min(fits, key=lambda record: record[0]), calls
