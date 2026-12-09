"""Series recovery with saved local roots, correlated raw-wave GLS and band tracking."""

from dataclasses import dataclass

from branch_history import F, np

from itertools import product
from types import FunctionType

import scipy.linalg as la
from scipy.optimize import least_squares
from scipy.sparse import block_diag, diags, eye, kron
from scipy.sparse.linalg import spsolve
from scipy.stats import chi2

import circuit_twin
from calibration import (
    Chart, _board_blocks, _embed, _matrix_basis, _pack, _real_jacobian, _series_seed, _sym,
    _unpack, embedded, unembed,
)
from simulate import boards
from touchstone_io import Z0


CANDIDATE_CAPS_PF = (.5, .65, .8, 1.)
RESISTIVE = "resistance"


def series_board(n, arm=None, online=False, drift=0., corner="nominal"):
    """The parent arm, or its same-footprint series R+C variant with ESR."""
    if arm is None or isinstance(arm, str):
        return boards(F, n, corner, 0, drift=drift, cycle=0, jump="cap" if online else "",
                      witness=arm == RESISTIVE)
    conduct = 3.3 + 1 / (1j * 2 * np.pi * F * arm * 1e-12)
    factory = circuit_twin.make_board
    replacement = FunctionType(factory.__code__, factory.__globals__ | {"R_WITNESS": conduct},
                               factory.__name__, factory.__defaults__, factory.__closure__)
    state_list = (*circuit_twin_states(), "series", "series_witness")
    return {
        name: replacement(F, n, name, circuit_twin.CORNERS[corner], 0, drift=drift, jitter=drift/4,
                          seed=17*j, jump="cap" if online else "", witness=True)
        for j, name in enumerate(state_list)
    }


def circuit_twin_states():
    from bench import STATES

    return STATES


def matrix_basis(n):
    upper = np.triu_indices(n)
    return _matrix_basis(n, upper), upper


def _congruence(q, basis, upper):
    q = q[..., None, :, :]
    return (q @ basis @ q.swapaxes(-1, -2))[..., *upper].swapaxes(-1, -2)


def _complex_tangent(chart, blocks, u, basis, upper):
    effective, tr = _embed(blocks, u, derivative=True)
    delta = effective[..., 1:, :, :] - effective[..., :1, :, :]
    den = chart.q + delta
    left = np.linalg.solve(den, np.broadcast_to(chart.k.T, den.shape)).swapaxes(-1, -2)
    off = _congruence(left @ tr[..., :1, :, :], basis, upper)
    series = _congruence(left @ tr[..., 1:, :, :], basis, upper)
    return chart.a + left @ chart.k.T, off, series, delta


def _min_passive(u):
    return float(np.linalg.eigvalsh((u + u.conj().T) * .5)[0])


@dataclass
class Root:
    label: str
    u: np.ndarray
    rms: float
    success: bool
    floor: float


class Local:
    def __init__(self, chart, board, waves):
        self.chart, self.board, self.waves = chart, board, waves
        self.n = len(chart.k)
        self.basis, self.upper = matrix_basis(self.n)
        self.blocks = _board_blocks(board, self.n)
        self.state_count = len(waves)
        self.m = self.upper[0].size
        self.size = 2*self.m

    def unpack(self, values):
        return np.einsum("m,mij->ij", _unpack(values), self.basis)

    def pack(self, u):
        return _pack(u[self.upper])

    def wave(self, u):
        actual = _embed(self.blocks, u)
        return self.chart.apply(actual[1:] - actual[0])

    def rj(self, u):
        prediction, off, current, _ = _complex_tangent(self.chart, self.blocks, u, self.basis, self.upper)
        return _pack((prediction - self.waves)[..., *self.upper]), _real_jacobian(off - current)

    def roots(self, *, mixed=True):
        """Historical seed order and selection, executed before adding mixed-sign seeds."""
        cut = self.size
        seeds = []
        try:
            delta = self.chart.inverse(self.waves[0])
            nominal = np.eye(self.n) * circuit_twin.R_DIFF / Z0
            pos, neg, _ = _series_seed(delta, nominal)
            try:
                seeds.append(("principal_unembedded", unembed(self.board[0], pos)))
            except (ValueError, np.linalg.LinAlgError):
                pass
            seeds.extend([("principal", pos), ("negative", neg)])
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            delta = None
        seeds.append(("matched", np.eye(self.n, dtype=complex)))
        roots = []

        def append(seed_list, skip_existing):
            starts = []
            evaluated = None
            cached = None

            def rj(v):
                nonlocal evaluated, cached
                if evaluated is None or not np.array_equal(evaluated, v):
                    cached = self.rj(self.unpack(v))
                    evaluated = v.copy()
                return cached

            for label, seed in seed_list:
                if not np.isfinite(seed).all():
                    continue
                if any(np.linalg.norm(seed - old) < 1e-10 * max(1, np.linalg.norm(seed)) for old in starts):
                    continue
                if skip_existing and any(np.linalg.norm(seed - root.u) < 1e-4 * max(1, np.linalg.norm(root.u))
                                         for root in roots):
                    continue
                starts.append(seed)
                try:
                    fit = least_squares(lambda v: rj(v)[0][:cut], self.pack(seed),
                                        jac=lambda v: rj(v)[1][:cut], x_scale="jac",
                                        ftol=1e-11, xtol=1e-11, gtol=1e-12, max_nfev=70)
                    u = self.unpack(fit.x)
                    roots.append(Root(label, u, float(np.linalg.norm(fit.fun) / np.sqrt(len(fit.fun))),
                                      fit.success, _min_passive(u)))
                except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                    continue
        append(seeds, False)
        if not roots:
            raise ArithmeticError("the historical A/B starts did not converge")
        minimum = min(r.rms for r in roots)
        historical_competitive = [r for r in roots if r.rms <= minimum + 1e-10]
        historical_passive = [r for r in historical_competitive if r.floor > 1e-12 * max(1, np.linalg.norm(r.u, 2))]
        historic_pick = min(historical_passive or historical_competitive, key=lambda r: not r.success)
        historic_possible = any(np.linalg.norm(r.u - historic_pick.u) > 1e-5 * np.linalg.norm(historic_pick.u)
                                for r in historical_passive)
        # Mixed signs test the distinct eigendirections of the ideal quadratic.
        # At high band they are retained as extra numerical starts and carry no
        # truth labels. Branches found from additional starts need equal A/B fit.
        if mixed and delta is not None:
            h = -(circuit_twin.R_DIFF / Z0) * delta
            lam, eig = np.linalg.eig(h)
            if np.linalg.cond(eig) < 1e6:
                # Start only in a passive neighborhood. The historical
                # full-positive/negative starts and h-eigenspace patterns
                # cover different basins at the high-band branch crossing.
                scalar = np.sqrt(lam**2 + 4 * lam)
                transformed = []
                for sign in product((-1, 1), repeat=self.n):
                    if len(set(sign)) == 1:
                        continue
                    root = _sym(eig @ np.diag((lam + scalar * sign) / (2 * circuit_twin.R_DIFF / Z0))
                                @ np.linalg.inv(eig))
                    if _min_passive(root) > -.06:
                        transformed.append(("mixed_" + "".join("p" if s > 0 else "m" for s in sign), root))
                append(transformed, True)
        minimum = min(r.rms for r in roots)
        distinct = []
        for candidate in roots:
            if candidate.rms > minimum + 1e-10 or candidate.floor <= 1e-12 * max(1, np.linalg.norm(candidate.u, 2)):
                continue
            if all(np.linalg.norm(candidate.u - old.u) > 1e-5 * np.linalg.norm(old.u) for old in distinct):
                distinct.append(candidate)
        return historic_pick, historic_possible, distinct or [historic_pick]

    def raw_covariance(self, u, anchor_loads, sigma, chart_cov=None):
        """GLS covariance of Re/Im upper including shared chart noise."""
        if chart_cov is None:
            chart_cov = anchor_covariance(self.chart, anchor_loads, sigma)
        effective = _embed(self.blocks, u)
        chart_j = chart_tangent(self.chart, effective[1:] - effective[0])
        return np.diag(noise_variance(self.n, sigma, self.state_count)) + chart_j @ chart_cov @ chart_j.T

    def witness(self, roots, anchor_loads, sigma, *, return_scores=False):
        """Evaluate C out of sample on A/B roots, including propagated AB noise."""
        if self.state_count != 2:
            raise ValueError("the witness calculation needs B and C")
        chart_cov = anchor_covariance(self.chart, anchor_loads, sigma)
        scores, residuals, gaps = [], [], []
        for root in roots:
            r, j = self.rj(root.u)
            cut = self.size
            embed = j[cut:] @ np.linalg.pinv(j[:cut], rcond=1e-11)
            transfer = np.concatenate((-embed, np.eye(cut)), axis=1)
            covariance = self.raw_covariance(root.u, anchor_loads, sigma, chart_cov=chart_cov)
            witness_cov = transfer @ covariance @ transfer.T
            scale = la.cholesky(witness_cov, lower=True)
            residuals.append(la.solve_triangular(scale, transfer @ r, lower=True))
            gaps.append(scale)
            scores.append(float(np.dot(residuals[-1], residuals[-1])))
        order = np.argsort(scores)
        threshold = chi2.ppf(.99, self.size)
        accepted = np.flatnonzero(np.asarray(scores) <= threshold)
        distance = []
        best = int(order[0])
        for i in order[1:]:
            delta = self.wave(roots[i].u)[1][self.upper] - self.wave(roots[best].u)[1][self.upper]
            q = la.solve_triangular(gaps[best], _pack(delta), lower=True)
            distance.append(float(np.linalg.norm(q)))
        summary = best, len(accepted), float(scores[best]), min(distance, default=np.nan)
        return summary + (np.asarray(scores),) if return_scores else summary

    def refined(self, roots, anchor_loads, sigma, *, covariance_reference=None):
        """Per-bin three-arm joint GLS, optimized for each observed AB branch."""
        chart_cov = anchor_covariance(self.chart, anchor_loads, sigma)
        fixed = (None if covariance_reference is None else
                 self.raw_covariance(covariance_reference, anchor_loads, sigma, chart_cov=chart_cov))
        fits = []
        for root in roots:
            covariance = (self.raw_covariance(root.u, anchor_loads, sigma, chart_cov=chart_cov)
                          if fixed is None else fixed)
            whitener = la.solve_triangular(la.cholesky(covariance, lower=True), np.eye(len(covariance)), lower=True)
            fit = least_squares(lambda v: whitener @ self.rj(self.unpack(v))[0], self.pack(root.u),
                                jac=lambda v: whitener @ self.rj(self.unpack(v))[1], x_scale="jac", max_nfev=45,
                                ftol=1e-9, xtol=1e-9, gtol=1e-10)
            u = self.unpack(fit.x)
            score = float(fit.fun @ fit.fun)
            fits.append((score, _min_passive(u), u, whitener))
        admissible = [fit for fit in fits if fit[1] > 0]
        minimum = min(admissible or fits, key=lambda fit: fit[0])
        unique = []
        for fit in sorted(admissible, key=lambda fit: fit[0]):
            if all(np.linalg.norm(fit[2] - prev[2]) > 1e-5 * np.linalg.norm(prev[2]) for prev in unique):
                unique.append(fit)
        unresolved = sum(fit[0] - minimum[0] <= chi2.ppf(.99, self.size) for fit in unique) >= 2
        return minimum[2], minimum[3], unresolved, minimum[0]


def noise_variance(n, sigma, count):
    upper = np.triu_indices(n)
    diagonal = np.where(upper[0] == upper[1], .5, .25) * sigma**2
    return np.tile(np.tile(diagonal, 2), count)


def chart_tangent(chart, delta):
    """Chart derivatives for packed (a symmetric, K dense, q symmetric)."""
    n = len(chart.k)
    basis, upper = matrix_basis(n)
    k_basis = np.eye(n*n).reshape(n*n, n, n)
    inverse = np.linalg.solve(chart.q + delta, np.broadcast_to(chart.k.T, delta.shape))
    factor = inverse.swapaxes(-1, -2)
    d_a = np.broadcast_to(basis, (len(delta), *basis.shape))[..., *upper].swapaxes(-2, -1)
    term = k_basis @ inverse[:, None]
    d_k = (term + term.swapaxes(-1, -2))[..., *upper].swapaxes(-2, -1)
    d_q = -_congruence(factor, basis, upper)
    return _real_jacobian(np.concatenate((d_a, d_k, d_q), axis=-1))


def anchor_covariance(chart, loads, sigma):
    jac = chart_tangent(chart, loads)
    pinv = np.linalg.pinv(jac, rcond=1e-11)
    return (pinv * noise_variance(len(chart.k), sigma, len(loads))) @ pinv.T


def track(candidates, branch_scores=None, spacing_ghz=.025):
    """Exact second-order dynamic programming over admissible passive candidates.

    Branch scores are optional online negative log likelihoods. Transition
    cost controls complex admittance increments and changes in delay.
    Scales are frozen fixture-independent from the nominal 141-bin increment
    grid and are expressed in normalized admittance per GHz.
    """
    p = len(candidates)
    waves = [np.stack([r.u for r in at]) for at in candidates]
    # Subtract unwrapped phase slopes only through complex increments rather
    # than using phase on near-zero couplings. These norms bound the local
    # group-delay change wherever |U_ij| is nonzero.
    scale = max(1., np.sqrt(waves[0].shape[-1]))
    first = .80 * spacing_ghz * scale
    second = .18 * spacing_ghz * scale
    node = [np.zeros(len(at)) for at in waves] if branch_scores is None else branch_scores
    transition = lambda a, b: np.sum(np.abs(b[:, None] - a[None, :])**2, axis=(-2, -1)).T / first**2
    cost = node[0][:, None] + transition(waves[0], waves[1]) + node[1][None, :]
    pointers = []
    for k in range(2, p):
        jump = transition(waves[k-1], waves[k])
        dd = waves[k-2][:, None, None] - 2*waves[k-1][None, :, None] + waves[k][None, None, :]
        acceleration = np.sum(np.abs(dd)**2, axis=(-2, -1)) / second**2
        options = cost[..., None] + acceleration
        pointers.append(np.argmin(options, axis=0))
        cost = options.min(axis=0) + jump + node[k][None, :]
    indices = np.zeros(p, dtype=int)
    indices[-2], indices[-1] = np.unravel_index(np.argmin(cost), cost.shape)
    for k in range(p-1, 1, -1):
        indices[k-2] = pointers[k-2][indices[k-1], indices[k]]
    return np.stack([waves[k][i] for k, i in enumerate(indices)]), indices


def band_gls(locals_, selected, whiteners, curvature=.0006):
    """Across-frequency sparse Gauss–Newton with fixed-covariance GLS blocks."""
    size = locals_[0].size
    count = len(locals_)
    d2 = diags((np.ones(count-2), -2*np.ones(count-2), np.ones(count-2)),
               (0, 1, 2), shape=(count-2, count), format="csc")
    smooth = kron(d2, eye(size), format="csc") / curvature
    penalty = smooth.T @ smooth
    x = np.concatenate([local.pack(u) for local, u in zip(locals_, selected, strict=True)])

    def residual(at, derivatives):
        fields = [local.unpack(v) for local, v in zip(locals_, at.reshape(count, size), strict=True)]
        if derivatives:
            terms = [local.rj(u) for local, u in zip(locals_, fields, strict=True)]
        else:
            terms = [(_pack((local.wave(u)-local.waves)[..., *local.upper]), None)
                     for local, u in zip(locals_, fields, strict=True)]
        residual = np.concatenate([w @ r for (r, _), w in zip(terms, whiteners, strict=True)])
        if derivatives:
            j = block_diag([w @ j for (_, j), w in zip(terms, whiteners, strict=True)], format="csc")
            return float(residual @ residual + np.dot(smooth @ at, smooth @ at)), residual, j, fields
        return float(residual @ residual + np.dot(smooth @ at, smooth @ at)), fields

    stop = "eight Gauss–Newton steps"
    for step in range(8):
        old, r, j, _ = residual(x, True)
        # Tiny diagonal damping protects unobserved endpoints without changing
        # the declared curvature scale.
        update = spsolve(j.T @ j + penalty + 1e-8*eye(len(x)), -(j.T @ r + penalty @ x))
        for half in range(8):
            candidate = x + update * .5**half
            score, fields = residual(candidate, False)
            if score <= old and min(_min_passive(u) for u in fields) > 0.:
                break
        else:
            stop = "no passive descending step"
            break
        x = candidate
        if np.linalg.norm(update * .5**half) <= 1e-7 * max(1., np.linalg.norm(x)):
            stop = "band update reached tolerance"
            break
    result = np.stack([local.unpack(v) for local, v in zip(locals_, x.reshape(count, size), strict=True)])
    return result, step + 1, stop
