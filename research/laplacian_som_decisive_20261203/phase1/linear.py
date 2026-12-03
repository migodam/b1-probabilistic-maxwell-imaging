"""SOM current-space splits and source-dependent CIE least squares."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import (cho_factor, cho_solve, eigvalsh, eigh, get_lapack_funcs,
                          lu_factor, lu_solve, qr, solve_triangular, svd)
from scipy.sparse import diags, kronsum

SOURCE = Path(__file__).resolve().parents[2] / "tm_scattering_pathology_20261202"
sys.path.insert(0, str(SOURCE))
from baselines import _FourierCurrent   # historical implementation, unchanged


def energy(array):
    return np.sum(abs(array)**2, axis=0)


def norm(array):
    return float(np.linalg.norm(array))


def relative(difference, reference):
    denominator = norm(reference)
    return norm(difference) / denominator if denominator > 1e-14 else np.nan


def adjoint(array):
    return array.conj().T


def upper_solve(upper, rhs):
    return solve_triangular(upper, rhs, check_finite=False)


def qr_condition(upper):
    gecon = get_lapack_funcs("gecon", (upper,))
    return float(gecon(upper, np.linalg.norm(upper, 1))[0])


class Geometry:
    """The original cutoff determines the locked current and its orthogonal complement."""

    def __init__(self, model, data, cutoff=.10, complete=True):
        self.side = model.n
        u, values, vh = svd(model.port, full_matrices=complete, check_finite=False)
        self.rank = int(np.count_nonzero(values > cutoff * values[0]))
        self.visible = np.ascontiguousarray(adjoint(vh[:self.rank]))
        self.dark = np.ascontiguousarray(adjoint(vh[self.rank:]))
        self.offset = self.visible @ ((adjoint(u[:, :self.rank]) @ data) / values[:self.rank, None])
        self._native = {}
        self._sweeps = {}

    def native(self, corner):
        if corner not in self._native:
            native = _FourierCurrent(self.side, corner, self.visible, False)
            columns = self.dark.conj().T @ native.explicit()
            coordinates, r, _ = qr(columns, mode="full", pivoting=True, check_finite=False)
            diagonal = abs(r.diagonal())
            rank = int(np.count_nonzero(diagonal > 1e-10 * diagonal[0]))
            self._native[corner] = (np.ascontiguousarray(self.dark @ coordinates), rank)
        return self._native[corner]

    def sweep(self, mode):
        if mode not in self._sweeps:
            side, dark = self.side, self.dark
            if mode == "laplacian":
                off = -np.ones(side - 1)
                main = np.r_[1., np.full(side - 2, 2.), 1.]
                path = diags((off, main, off), (-1, 0, 1), format="csr")
                laplacian = kronsum(path, path, format="csr")
                _, coordinates = eigh(adjoint(dark) @ (laplacian @ dark), check_finite=False)
            else:
                x, y = np.meshgrid(np.arange(side), np.arange(side), indexing="xy")
                signed = np.fft.fftfreq(side) * side
                fx, fy = signed[x.ravel()], signed[y.ravel()]
                order = np.lexsort((fy, fx, fx**2 + fy**2, np.maximum(abs(fx), abs(fy))))
                phase = (x.ravel()[:, None] * fx[order] + y.ravel()[:, None] * fy[order]) / side
                modes = np.exp(2j * np.pi * phase) / side
                columns = adjoint(dark) @ modes
                coordinates, r = qr(columns, mode="full", check_finite=False)
                count = round(.80 * dark.shape[1])
                if abs(r.diagonal()[:count]).min() < 1e-10:
                    coordinates, _, _ = qr(columns[:, :count], mode="full", pivoting=True,
                                            check_finite=False)
            self._sweeps[mode] = np.ascontiguousarray(dark @ coordinates)
        return self._sweeps[mode]


class WeightedQR:
    """Square-root LS with common state weights and source-specific receiver weights."""
    def __init__(self, state, ports, extra_covariance=None):
        self.q, self.r = qr(state, mode="economic", check_finite=False)
        self.ports = ports
        self.k = solve_triangular(self.r.T, ports.T, lower=True, check_finite=False).T
        self.covariance = self.k @ adjoint(self.k)
        if extra_covariance is not None:
            self.covariance += extra_covariance

    def solve(self, state_rhs, port_rhs, ratio):
        u = adjoint(self.q) @ state_rhs
        k = self.k
        defect = port_rhs - k @ u
        for s, lam in enumerate(ratio):
            chol = self.receiver_factor(lam)
            u[:, s] += adjoint(k) @ cho_solve(chol, defect[:, s], check_finite=False)
        return upper_solve(self.r, u)

    def solve_normal(self, rhs, ratio):
        u = solve_triangular(adjoint(self.r), rhs, lower=True, check_finite=False)
        k = self.k
        defect = k @ u
        for s, lam in enumerate(ratio):
            chol = self.receiver_factor(lam)
            u[:, s] -= adjoint(k) @ cho_solve(chol, defect[:, s], check_finite=False)
        return upper_solve(self.r, u)

    def receiver_factor(self, ratio):
        covariance = self.covariance.copy()
        covariance.flat[::len(covariance)+1] += 1 / ratio
        return cho_factor(covariance, lower=True, check_finite=False)


class FullLS:
    """Profile the actual state and receiver rows, with both locked and weak states."""

    def __init__(self, state, ports, state_rhs, port_rhs, ratio):
        self.state = state
        self.ports = ports
        self.state_rhs = state_rhs
        self.port_rhs = port_rhs
        self.ratio = ratio
        self.full = WeightedQR(state, ports)
        self.oracle = self.full.solve(state_rhs, port_rhs, ratio)

    def split(self, coarse, condition=False):
        m, s, b, y, lam = self.state, self.ports, self.state_rhs, self.port_rhs, self.ratio
        mc, mf = m[:, :coarse], m[:, coarse:]
        sc, sf = s[:, :coarse], s[:, coarse:]
        c, f = WeightedQR(mc, sc), WeightedQR(mf, sf)
        qh_mc, qh_b = adjoint(f.q) @ mc, adjoint(f.q) @ b
        sc_eff, y_eff = sc - f.k @ qh_mc, y - f.k @ qh_b
        profiled = WeightedQR(mc - f.q @ qh_mc, sc_eff, f.covariance)
        z = profiled.solve(b - f.q @ qh_b, y_eff, lam)
        truncate = c.solve(b, y, lam)
        zf0 = f.solve(b, y, lam)
        m_fine, s_fine = mf @ zf0, sf @ zf0
        no_feedback = c.solve(b - m_fine, y - s_fine, lam)
        source_correction = adjoint(mc) @ m_fine + (adjoint(sc) @ s_fine) * lam
        no_source = z + profiled.solve_normal(source_correction, lam)

        def complete(zc):
            return np.vstack((zc, f.solve(b - mc @ zc, y - sc @ zc, lam)))

        solutions = {"A0": self.oracle, "A1": zero_fine(truncate, self.oracle),
                     "A2": zero_fine(self.oracle[:coarse], self.oracle), "A3": complete(z),
                     "A4_no_feedback": complete(no_feedback), "A4_no_source": complete(no_source)}
        data_cov = f.covariance.copy()
        data_cov.flat[::len(data_cov) + 1] += 1 / lam[0]
        form = cho_solve(cho_factor(data_cov, lower=True, check_finite=False), sc_eff, check_finite=False)
        sigma = adjoint(qh_mc) @ qh_mc + lam[0] * (adjoint(sc) @ sc) - adjoint(sc_eff) @ form
        fine_for_coarse = f.solve(-mc @ z, -sc @ z, lam)
        sigma_action = -adjoint(mc) @ (mf @ fine_for_coarse) - (adjoint(sc) @ (sf @ fine_for_coarse)) * lam
        diagnostics = {
            "rcond_coarse": weighted_rcond(c.r, sc, lam[0]),
            "rcond_fine": weighted_rcond(f.r, sf, lam[0]),
            "rcond_full_state_R": qr_condition(self.full.r),
            "sigma_norm_src0": hermitian_norm(sigma, exact=condition),
            "source_corr_norm": norm(source_correction),
            "feedback_action_norm": norm(sigma_action),
            "net_closure_norm": norm(source_correction - sigma_action),
        }
        if condition:
            diagnostics.update(block_singular("coarse", mc, sc, lam[0]))
            diagnostics.update(block_singular("fine", mf, sf, lam[0]))
        residual_state = m @ solutions["A3"] - b
        residual_port = s @ solutions["A3"] - y
        normal = adjoint(mf) @ residual_state + (adjoint(sf) @ residual_port) * lam
        diagnostics["fine_normal_abs"] = norm(normal)
        diagnostics["exact_equivalence_rel"] = relative(solutions["A3"] - self.oracle, self.oracle)
        return solutions, diagnostics


def weighted_rcond(r, port, ratio):
    h = adjoint(r) @ r + ratio * (adjoint(port) @ port)
    chol, _ = cho_factor(h, lower=True, check_finite=False)
    pocon = get_lapack_funcs("pocon", (chol,))
    return float(np.sqrt(max(0., pocon(chol, np.linalg.norm(h, 1), uplo="L")[0])))


def block_singular(label, state, port, ratio):
    n = state.shape[1]
    gram = adjoint(state) @ state + ratio * (adjoint(port) @ port)
    lo = max(0., eigvalsh(gram, subset_by_index=(0, 0), check_finite=False)[0])
    hi = eigvalsh(gram, subset_by_index=(n-1, n-1), check_finite=False)[0]
    return {label + "_smin_src0": np.sqrt(lo), label + "_smax_src0": np.sqrt(hi)}


def hermitian_norm(matrix, exact=False):
    if exact:
        last = matrix.shape[0] - 1
        return float(max(0., eigvalsh(matrix, subset_by_index=(last, last), check_finite=False)[0]))
    i = np.arange(matrix.shape[0])
    vector = np.exp(1j * i)
    for _ in range(20):
        image = matrix @ vector
        length = norm(image)
        if length < 1e-24:
            return length
        vector = image / length
    return float(max(0., np.vdot(vector, matrix @ vector).real))


def lu_diagnostic(matrix):
    lu, piv = lu_factor(matrix, check_finite=False)
    gecon = get_lapack_funcs("gecon", (lu,))
    reciprocal = gecon(lu, np.linalg.norm(matrix, 1))[0]
    return (lu, piv), float(reciprocal)


def zero_fine(coarse_value, full_value):
    output = np.zeros_like(full_value)
    output[:len(coarse_value)] = coarse_value
    return output


def dark_schur(matrix, rhs, coarse, condition=False):
    cc, cf = matrix[:coarse, :coarse], matrix[:coarse, coarse:]
    fc, ff = matrix[coarse:, :coarse], matrix[coarse:, coarse:]
    f_lu, f_rc = lu_diagnostic(ff)
    c_lu, c_rc = lu_diagnostic(cc)

    def fine(rhs):
        return lu_solve(f_lu, rhs, check_finite=False)

    source_correction = cf @ fine(rhs[coarse:])
    sigma = cf @ fine(fc)
    schur_lu, _ = lu_diagnostic(cc - sigma)
    exact = lu_solve(schur_lu, rhs[:coarse] - source_correction, check_finite=False)
    ns = lu_solve(schur_lu, rhs[:coarse], check_finite=False)
    nf = lu_solve(c_lu, rhs[:coarse] - source_correction, check_finite=False)
    z0 = lu_solve(lu_factor(matrix, check_finite=False), rhs, check_finite=False)

    def complete(zc):
        return np.vstack((zc, fine(rhs[coarse:] - fc @ zc)))

    results = {"A0": z0, "A1": zero_fine(lu_solve(c_lu, rhs[:coarse], check_finite=False), z0),
               "A2": zero_fine(z0[:coarse], z0), "A3": complete(exact),
               "A4_no_feedback": complete(nf), "A4_no_source": complete(ns)}
    x = np.arange(coarse)
    v = np.exp(1j * x)
    for _ in range(20):
        t = adjoint(sigma) @ (sigma @ v)
        scale = norm(t)
        if scale < 1e-24:
            break
        v = t / scale
    diagnostics = {
        "rcond_coarse": c_rc, "rcond_fine": f_rc,
        "sigma_norm_src0": relative(sigma @ v, v),
        "source_corr_norm": norm(source_correction),
        "feedback_action_norm": norm(sigma @ exact),
        "net_closure_norm": norm(source_correction - sigma @ exact),
        "exact_equivalence_rel": relative(results["A3"] - z0, z0),
    }
    if condition:
        for label, mat in (("coarse", cc), ("fine", ff)):
            spectrum = svd(mat, compute_uv=False, check_finite=False)
            diagnostics[label + "_smin_src0"] = spectrum[-1]
            diagnostics[label + "_smax_src0"] = spectrum[0]
    return results, diagnostics


def cgls(actions, residual, steps_by_projection):
    """Sourcewise block CGLS using the original operator on every residual."""
    apply, transpose = actions
    phase = transpose(*residual)
    step = np.zeros_like(phase)
    executed = 0
    phase_calls = 1
    for count, project in steps_by_projection:
        if project is not None:
            gradient = project(phase)
        else:
            gradient = phase
        direction = gradient.copy()
        size = energy(gradient)
        for index in range(count):
            image = apply(direction)
            curvature = sum(energy(part) for part in image)
            alpha = np.divide(size, curvature, out=np.zeros_like(size), where=curvature > 1e-30)
            step += direction * alpha
            residual = tuple(part - delta * alpha for part, delta in zip(residual, image))
            executed += 1
            last_step = index + 1 == count
            if last_step and executed == sum(n for n, _ in steps_by_projection):
                break
            phase = transpose(*residual)
            phase_calls += 1
            if not last_step:
                gradient = project(phase) if project is not None else phase
                new_size = energy(gradient)
                beta = np.divide(new_size, size, out=np.zeros_like(size), where=size > 1e-30)
                direction = gradient + direction * beta
                size = new_size
    return step, (executed, phase_calls)


def coordinate_steps(state, ports, state_rhs, port_rhs, ratio, coarse, block):
    if ports is None:
        actions = (lambda v: (state @ v,), lambda v: adjoint(state) @ v)
        residual = (state_rhs,)
    else:
        weighted = np.sqrt(ratio)
        dh, sh = adjoint(state), adjoint(ports)
        actions = (lambda v: (state @ v, (ports @ v) * weighted),
                   lambda d, s: dh @ d + sh @ (s * weighted))
        residual = (state_rhs, port_rhs * weighted)
    if not block:
        return cgls(actions, residual, [(8, None)])[0]

    def first(v):
        return zero_fine(v[:coarse], v)

    def last(v):
        out = v.copy()
        out[:coarse] = 0
        return out

    return cgls(actions, residual, [(2, first), (2, last)] * 2)[0]


def material_readout(chi, j, field, beta, weight, limit):
    if beta is None:
        t = field
        state_target = j
        initial = chi.copy()
        boundary = limit
    else:
        t = field + beta * j
        state_target = beta * j
        initial = beta * chi / (1 + beta * chi)
        boundary = beta * limit / (1 + beta * limit)
    numerator = (state_target * t.conj()).real @ weight
    denominator = (abs(t)**2) @ weight
    value = np.clip(np.divide(numerator, denominator, out=initial, where=denominator > 1e-30), 0., boundary)
    return value if beta is None else value / (beta * (1. - value))


def reduced_gradient(chi, j, field, beta, weight):
    scale = 1. + beta * chi[:, None]
    residual = beta * (j - chi[:, None] * field) / scale
    derivative = -beta * (field + beta * j) / scale**2
    return (derivative.conj() * residual).real @ weight
