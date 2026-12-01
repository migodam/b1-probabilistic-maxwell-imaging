"""Mechanism controls sharing the observed ports and physical material contract."""

from dataclasses import dataclass
import time

import numpy as np
from scipy import fft, linalg, optimize


LOW = 0.0
HIGH = 6.5
DEFAULT_ITERATIONS = {"som": 64, "cie_i": 64, "dbim": 24}
CURRENT_AUDITS = (0, 4, 12, 24, 40, 64)
CIE_BETA = (6.0, 2.0, 0.5)
CIE_RADII = (3, 5, 8)
STATE_RESIDUAL_LIMIT = 1e-8
_ALIASES = {
    "cie1": "cie_i", "cie-i": "cie_i", "fft_tsom": "cie_i", "fft-tsom": "cie_i",
    "cie_i_fft_tsom": "cie_i",
}


def _power(a, axis=None):
    return np.sum(a.real**2 + a.imag**2, axis=axis)


def _data_norm(a):
    norm = float(np.linalg.norm(a))
    return norm if norm > np.finfo(float).eps else 1.0


@dataclass
class Result:
    m: np.ndarray
    coef: np.ndarray
    last_m: np.ndarray
    last_coef: np.ndarray
    best_iteration: int
    audits: list
    audit_coefficients: np.ndarray
    audit_materials: np.ndarray
    audit_predictions: np.ndarray
    stats: dict
    stop: str
    last_aux_current: np.ndarray | None
    last_aux_state: np.ndarray | None


def _project(basis, target, *, iterations=48):
    """Euclidean coefficient projection. The dual provides a primal gap bound."""
    if basis.Q is None:
        return np.clip(target, LOW, HIGH), 0.0
    q = basis.Q
    tq = q.T
    cells = q @ target
    if np.min(cells) >= LOW and np.max(cells) <= HIGH:
        return target.copy(), 0.0
    constant = tq @ np.ones_like(cells)
    dc_norm2 = float(constant @ constant)
    contains_constant = np.max(np.abs(q @ constant - 1.0)) <= 1e-12

    def primal_candidate(candidate):
        feasible = basis.box(candidate)
        difference = feasible - target
        value = 0.5 * (difference @ difference)
        if not contains_constant:
            return feasible, value
        decoded = q @ candidate
        offset_low = LOW - np.min(decoded) + 2e-13
        offset_high = HIGH - np.max(decoded) - 2e-13
        if offset_low <= offset_high:
            best_offset = (constant @ (target - candidate)) / dc_norm2
            shifted = candidate + np.clip(best_offset, offset_low, offset_high) * constant
            delta = shifted - target
            shifted_value = 0.5 * (delta @ delta)
            if shifted_value < value:
                return shifted, shifted_value
        return feasible, value

    # The smooth dual gradient is an orthogonal projector with norm one.
    # Accelerate proximal gradient and retain the best evaluated primal/dual bounds.
    best_feasible, best_primal = primal_candidate(target)
    best_dual = 0.0
    box_dual = extrapolated = np.zeros_like(cells)
    acceleration = 1.0
    evaluation_at = max(4, min(16, iterations // 3))
    for iteration in range(1, iterations + 1):
        shifted = extrapolated + q @ (target - tq @ extrapolated)
        dual_new = shifted - np.clip(shifted, LOW, HIGH)
        acceleration_new = 0.5 + np.sqrt(0.25 + acceleration**2)
        extrapolated = dual_new + (acceleration - 1.0) / acceleration_new * (dual_new - box_dual)
        box_dual, acceleration = dual_new, acceleration_new
        if iteration % evaluation_at == 0 or iteration == iterations:
            dl = tq @ box_dual
            feasible, primal = primal_candidate(target - dl)
            dual = np.dot(target, dl) - 0.5 * np.dot(dl, dl) - HIGH * np.maximum(box_dual, 0).sum()
            if primal < best_primal:
                best_feasible, best_primal = feasible, primal
            best_dual = max(best_dual, dual)
            if best_primal - best_dual < 1e-15:
                break
    return best_feasible, float(max(0.0, best_primal - best_dual))


def _bounded_minimize(fun, start, basis, scale, iterations):
    """A short local solve that respects the same box in all coordinate systems."""
    if basis.Q is None:
        fit = optimize.minimize(
            fun, start, method="L-BFGS-B", jac=True, bounds=[(LOW, HIGH)] * start.size,
            options={"maxiter": iterations, "maxls": 14, "gtol": 1e-11, "ftol": 1e-13},
        )
        return fit.x, int(fit.nit)
    coef = start
    value, grad = fun(coef)
    for it in range(iterations):
        next_coef, _ = _project(basis, coef - scale * grad)
        direction = next_coef - coef
        descent = float(grad @ direction)
        if descent >= -1e-16 or np.linalg.norm(direction) < 1e-10:
            return coef, it
        for attempt in range(13):
            alpha = 0.5**attempt
            candidate = coef + alpha * direction
            new, new_grad = fun(candidate)
            if new <= value + 1e-4 * alpha * descent:
                break
        else:
            return coef, it
        change = candidate - coef
        secant = float((new_grad - grad) @ change)
        if secant > 1e-20:
            scale = float(np.clip((change @ change) / secant, scale / 10.0, scale * 10.0))
        coef, value, grad = candidate, new, new_grad
    return coef, iterations


def _quadratic_subproblem(a, residual, c, basis, damping, iterations, stats, key):
    gram = a.T @ a
    grad = a.T @ residual
    scale = damping * max(float(np.trace(gram)) / c.size, 1e-15)
    gram.flat[:: c.size + 1] += scale
    lipschitz_bound = max(float(np.max(np.sum(np.abs(gram), axis=1))), 1e-15)

    def objective(x):
        stats[key] = stats.get(key, 0) + 1
        step = x - c
        hstep = gram @ step
        return float(step @ (grad + 0.5 * hstep)), grad + hstep

    direct = c + linalg.solve(gram, -grad, assume_a="pos", check_finite=False)
    seed, _ = _project(basis, direct)
    seed_loss, _ = objective(seed)
    if seed_loss >= 0.0:
        seed, init_iterations = c, iterations
    else:
        init_iterations = iterations - 1
    result, nit = _bounded_minimize(objective, seed, basis, 1.0 / lipschitz_bound, init_iterations)
    return result, scale, nit


def _real_matrix(matrix, basis):
    flat = matrix.reshape(-1, matrix.shape[-1])
    real_jac = np.vstack((flat.real, flat.imag))
    return real_jac if basis.Q is None else real_jac @ basis.Q


def _real_vector(a):
    return np.concatenate((a.real.ravel(), a.imag.ravel()))


def _initial(model, basis, y, style, start_m, stats):
    if start_m is not None:
        return basis.box(basis.encode(np.asarray(start_m).reshape(-1)))
    if style in {"constant", "baseline"}:
        return basis.box(basis.encode(np.full(model.ncell, 0.35)))
    if style != "born":
        raise ValueError(f"Unknown initialization {style!r}")
    # Differentiate the true constitutive law at vacuum, without a full-wave solve.
    rx = model.S.reshape(model.S.shape[0], model.ncell, model.components)
    drive = model.B * model.law_prime(np.zeros(model.ncell)).reshape(-1, 1)
    source = drive.reshape(model.ncell, model.components, model.B.shape[1])
    jac = np.einsum("rpc,pct->rtp", rx, source, optimize=True)
    ynorm = _data_norm(y)
    a = _real_matrix(jac / ynorm, basis)
    start = np.zeros(basis.dim)
    coef, scale, iterations = _quadratic_subproblem(
        a, -_real_vector(y / ynorm), start, basis, 0.10, 12, stats, "born_subproblem_evaluations",
    )
    stats.update(born_damping=float(scale), born_material_iterations=iterations)
    return coef


class _Joint:
    """Fixed DPCS plus a sourcewise PR+ search in the ambiguous current."""

    def __init__(self, model, y, method, noise, stats):
        self.model, self.y, self.method, self.stats = model, y, method, stats
        u, s, vh = linalg.svd(model.S, full_matrices=False, check_finite=False)
        if s.size == 0 or s[0] <= 0:
            raise ValueError("DPCS requires a nonzero receiver operator")
        relative_cut = max(0.5 * noise, np.finfo(float).eps * max(model.S.shape))
        rank = int(np.count_nonzero((s >= relative_cut * s[0]) & (s > 0)))
        self.v = vh[:rank].conj().T
        self.vh = self.v.conj().T
        self.p = self.v @ ((u[:, :rank].conj().T @ y) / s[:rank, None])
        self.u = model.B + self._green(self.p)
        self.z = np.zeros_like(self.p)
        self.sh = model.S.conj().T
        self.ynorm = _data_norm(y)
        self.wd = self.ynorm**-2
        self.ws = 1.0 / max(float(_power(model.B)), 1e-300)
        self.previous_grad = self.previous_direction = self.last_stage = None
        modes = np.rint(fft.fftfreq(model.n) * model.n).astype(int)
        self.radius = np.maximum(np.abs(modes[:, None]), np.abs(modes[None, :]))
        self.shape = (model.n, model.n, model.components, y.shape[1])
        stats.update(
            receiver_svd=1,
            deterministic_rank=rank,
            deterministic_relative_cut=relative_cut,
            deterministic_relative_sigma=float(s[rank - 1] / s[0]),
            current_initialization="fixed_dpcs_zero_apcs",
            current_coordinates="projected_idft" if method == "cie_i" else "full_orthogonal_complement",
            current_pr="sourcewise_pr_plus_reset_at_stage",
        )
        if method == "som":
            stats["ambiguous_complex_rank"] = self.p.shape[0] - rank
        else:
            v_grid = self.v.reshape(model.n, model.n, model.components, rank)
            spectrum = fft.fft2(v_grid, axes=(0, 1), norm="ortho")
            stats["current_stages"] = []
            for beta, radius in zip(CIE_BETA, CIE_RADII, strict=True):
                mask = self.radius <= radius
                columns = int(np.count_nonzero(mask)) * model.components
                # ker((I - VV*)F) is the intersection of range(F) and range(V).
                # Its dimension equals dim(V) - rank(F_complement* V).
                outside = spectrum[~mask].reshape(-1, rank)
                outside_rank = (int(np.count_nonzero(linalg.svdvals(outside) > 1e-10))
                                if outside.size else 0)
                stats["current_stages"].append(dict(
                    beta=beta, radius=min(radius, model.n // 2), fourier_columns=columns,
                    projected_complex_rank=max(0, columns - rank + outside_rank),
                ))

    def _green(self, p, adjoint=False):
        key = "green_adjoint_rhs" if adjoint else "green_forward_rhs"
        self.stats[key] = self.stats.get(key, 0) + p.shape[1]
        return self.model.green(p, adjoint=adjoint)

    def _complement(self, p):
        return p - self.v @ (self.vh @ p)

    def _apply(self, coef, radius):
        if radius is not None:
            grid = coef.reshape(self.shape) * (self.radius <= radius)[..., None, None]
            coef = fft.ifft2(grid, axes=(0, 1), norm="ortho").reshape(self.p.shape)
        return self._complement(coef)

    def _adjoint(self, p, radius):
        v = self._complement(p)
        if radius is not None:
            grid = fft.fft2(v.reshape(self.shape), axes=(0, 1), norm="ortho")
            v = (grid * (self.radius <= radius)[..., None, None]).reshape(self.p.shape)
        return v

    def _material(self, basis, c, beta):
        model, j, u = self.model, self.p, self.u

        def objective(coefficients):
            key = "state_material_evaluations"
            self.stats[key] = self.stats.get(key, 0) + 1
            m = basis.decode(coefficients).reshape(-1)
            law = model.law(m).reshape(-1, 1)
            dl = model.law_prime(m).reshape(-1, 1)
            factor = 1.0 if beta is None else beta / (1.0 + beta * law)
            resid = factor * (j - law * u)
            dr = -u * dl if beta is None else -(factor**2 / beta) * (u + beta * j) * dl
            g = np.real(dr.conj() * resid) * self.ws
            grad = g.reshape(model.ncell, model.components, -1).sum(axis=(1, 2))
            return 0.5 * float(_power(resid * np.sqrt(self.ws))), basis.pull(grad)

        curvature = (_power(u * np.sqrt(self.ws), axis=1)
                     .reshape(model.ncell, model.components).sum(axis=1))
        scale = 1.0 / max(float(np.max(curvature)), 1e-15)
        return _bounded_minimize(objective, c, basis, scale, 5)

    def step(self, c, basis, iteration, max_iter):
        model = self.model
        stage = min(2, 3 * (iteration - 1) // max_iter) if self.method == "cie_i" else 0
        beta = CIE_BETA[stage] if self.method == "cie_i" else None
        radius = min(CIE_RADII[stage], model.n // 2) if beta is not None else None
        if stage != self.last_stage:
            self.previous_grad = self.previous_direction = None
        m = basis.decode(c).reshape(-1)
        law = model.law(m).reshape(-1, 1)
        factor = 1.0 if beta is None else beta / (1.0 + beta * law)
        resid = factor * (self.p - law * self.u)
        data = model.S @ self.p - self.y
        self.stats["receiver_forward_rhs"] = self.stats.get("receiver_forward_rhs", 0) + 2 * self.y.shape[1]
        self.stats["receiver_adjoint_rhs"] = self.stats.get("receiver_adjoint_rhs", 0) + self.y.shape[1]
        dual = factor * resid * self.ws
        grad = self._adjoint(self.sh @ (data * self.wd) + dual
                             - self._green(law * dual, adjoint=True), radius)
        direction = -grad
        if self.previous_grad is not None:
            denominator = np.maximum(_power(self.previous_grad, axis=0), 1e-300)
            numerator = np.real(np.sum(grad.conj() * (grad - self.previous_grad), axis=0))
            direction += np.maximum(numerator / denominator, 0) * self.previous_direction
            bad = np.real(np.sum(grad.conj() * direction, axis=0)) >= 0
            direction[:, bad] = -grad[:, bad]
        dj = self._apply(direction, radius)
        du = self._green(dj)
        dy = model.S @ dj
        dstate = factor * (dj - law * du)
        slope = -np.real(np.sum(grad.conj() * direction, axis=0))
        curvature = self.wd * _power(dy, axis=0) + self.ws * _power(dstate, axis=0)
        alpha = np.divide(slope, curvature, out=np.zeros_like(slope), where=curvature > 1e-300)
        dz = direction * alpha
        previous_power = _power(self.z, axis=0)
        coefficient_change = None
        if np.all(previous_power > 1e-300):
            coefficient_change = float(np.sqrt(np.mean(_power(dz, axis=0) / previous_power)))
        self.z += dz
        self.p += dj * alpha
        self.u += du * alpha
        out, nit = self._material(basis, c, beta)
        self.previous_grad, self.previous_direction, self.last_stage = grad, direction, stage
        diag = dict(
            stage=stage, beta=beta, fourier_radius=radius, material_iterations=nit,
            fourier_columns=None if radius is None else
            int(np.count_nonzero(self.radius <= radius)) * model.components,
            coefficient_relative_change_rms=coefficient_change,
            state_rel_before=float(np.sqrt(self.ws * _power(resid))),
            auxiliary_data_rel_before=float(np.linalg.norm(data) / self.ynorm),
        )
        return out, diag


class _Original:
    """All calls are paid, including failed trial candidates and stationarity."""

    def __init__(self, model, basis, y, stats):
        self.model, self.basis, self.y, self.stats = model, basis, y, stats
        self.ynorm = _data_norm(y)
        self.cache = None

    def solve(self, c):
        if self.cache is not None and np.array_equal(c, self.cache[0]):
            self.stats["original_cache_hits"] += 1
            return self.cache[1]
        m = self.basis.decode(c).reshape(-1)
        if not np.all(np.isfinite(m)) or m.min() < LOW - 1e-9 or m.max() > HIGH + 1e-9:
            raise ValueError("Original forward material lies outside the common physical box")
        sol = self.model.forward(m, jac=True)
        if not np.all(np.isfinite(sol.y)) or not np.all(np.isfinite(sol.jac)):
            raise FloatingPointError("Original forward returned nonfinite data or derivative")
        delta = (sol.y - self.y) / self.ynorm
        score = 0.5 * float(_power(delta))
        self.stats["original_solves"] += 1
        if np.any(m):
            self.stats["original_lu"] += 1
            self.stats["original_tx_rhs"] += self.model.B.shape[1]
            self.stats["original_adjoint_rx_rhs"] += self.model.S.shape[0]
        else:
            self.stats["original_vacuum_evaluations"] += 1
        value = (m, sol, delta, score)
        self.cache = (c.copy(), value)
        return value

    def audit(self, c):
        m, sol, delta, score = self.solve(c)
        jflat = sol.jac.reshape(-1, m.size)
        spatial_grad = np.real(jflat.conj().T @ delta.ravel()) / self.ynorm
        grad = self.basis.pull(spatial_grad)
        # Limit an overly large trial move at a resonant linearization.
        scale = min(1.0, np.sqrt(m.size) / max(float(np.linalg.norm(grad)), 1e-150))
        projected, gap = _project(self.basis, c - scale * grad, iterations=192)
        pg = float(np.linalg.norm(projected - c) / scale)
        error = np.sqrt(2.0 * gap) / scale
        if self.basis.Q is None:
            span_error = 0.0
        else:
            span_error = float(np.linalg.norm(m - self.basis.Q @ self.basis.pull(m))
                               / max(np.linalg.norm(m), 1e-150))
        return m, sol.y, dict(
            train_rel=float(np.sqrt(2.0 * score)),
            objective=score,
            solution_residual=float(sol.residual),
            physical_qualified=bool(np.isfinite(sol.residual) and sol.residual <= STATE_RESIDUAL_LIMIT),
            material_min=float(np.min(m)),
            material_max=float(np.max(m)),
            span_residual=span_error,
            grad_norm=float(np.linalg.norm(grad)),
            projected_gradient=pg,
            projected_gradient_step=scale,
            projected_gradient_error_bound=float(error),
            projected_gradient_lower=float(max(0.0, pg - error)),
            projected_gradient_upper=float(pg + error),
        )

    def dbim_step(self, c, damping, inner, allowed):
        _, sol, delta, score = self.solve(c)
        a = _real_matrix(sol.jac / self.ynorm, self.basis)
        residual = _real_vector(delta)
        target, scale, nit = _quadratic_subproblem(
            a, residual, c, self.basis, damping, inner, self.stats, "distorted_subproblem_evaluations",
        )
        direction = target - c
        gradient = a.T @ residual
        slope = float(gradient @ direction)
        if slope >= -1e-14:
            lipschitz = max(float(np.max(np.sum(a * a, axis=0))), 1e-15)
            target, _ = _project(self.basis, c - gradient / lipschitz, iterations=96)
            direction = target - c
            slope = float(gradient @ direction)
        if slope >= -1e-14:
            return c, "no_descent_in_tested_directions", dict(
                distortion_damping=scale, material_iterations=nit,
            )
        for attempt in range(12):
            if not allowed():
                return c, "cpu_limit", dict(distortion_damping=scale, material_iterations=nit)
            alpha = 0.5**attempt
            proposed = c + alpha * direction
            _, state, _, new = self.solve(proposed)
            if state.residual <= STATE_RESIDUAL_LIMIT and new <= score + 1e-4 * alpha * slope:
                return proposed, None, dict(
                    distortion_damping=scale, material_iterations=nit, alpha=alpha,
                    trial_evaluations=attempt + 1, accepted_train_rel=float(np.sqrt(2.0 * new)),
                )
        return c, "original_line_search_exhausted", dict(
            distortion_damping=scale, material_iterations=nit, trial_evaluations=12,
        )


def _run(model, basis, y, method, style, noise_rel, max_iter, audit_steps, start_m, max_cpu_s):
    y = np.asarray(y, dtype=complex)
    if y.shape != (model.S.shape[0], model.B.shape[1]) or not np.all(np.isfinite(y)):
        raise ValueError("Provide only the finite fit data, in receiver by source order")
    if basis.dim < 1 or max_iter < 0 or not 0.0 <= noise_rel < 1.0:
        raise ValueError("Invalid dimensions, iteration budget or relative noise")
    audit_steps = frozenset(audit_steps) | {0, max_iter}
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    init = "supplied_offline" if start_m is not None else "constant" if style == "baseline" else style
    stats = dict(
        method=method, initialization=init, noise_rel=float(noise_rel),
        requested_iterations=max_iter, requested_audits=sorted(audit_steps),
        max_cpu_s=max_cpu_s, data_normalization=_data_norm(y),
        original_solves=0, original_lu=0, original_cache_hits=0,
        original_vacuum_evaluations=0, original_tx_rhs=0, original_adjoint_rx_rhs=0,
        priors="none", iteration_details=[],
    )
    c = _initial(model, basis, y, style, start_m, stats)
    stats["initialization_cpu_s"] = time.process_time() - start_cpu
    orig = _Original(model, basis, y, stats)
    joint = None
    audits, coefficients, materials, predictions = [], [], [], []
    best = None

    def allowed():
        return max_cpu_s is None or time.process_time() - start_cpu <= max_cpu_s

    def audit(iteration):
        nonlocal best
        m, yhat, entry = orig.audit(c)
        entry.update(
            iteration=iteration,
            cpu_s=time.process_time() - start_cpu,
            wall_s=time.perf_counter() - start_wall,
            original_solves=stats["original_solves"],
            original_lu=stats["original_lu"],
            original_tx_rhs=stats["original_tx_rhs"],
            original_adjoint_rx_rhs=stats["original_adjoint_rx_rhs"],
        )
        entry["eligible"] = entry["physical_qualified"] and (max_cpu_s is None or entry["cpu_s"] <= max_cpu_s)
        if entry["eligible"] and (best is None or entry["objective"] < audits[best]["objective"]):
            best = len(audits)
        audits.append(entry)
        coefficients.append(c.copy())
        materials.append(m.copy())
        predictions.append(yhat.copy())

    audit(0)
    if method in {"som", "cie_i"} and max_iter and allowed():
        joint = _Joint(model, y, method, noise_rel, stats)
    stop = "iteration_limit"
    final_iteration = 0
    for iteration in range(1, max_iter + 1):
        if not allowed():
            stop = "cpu_limit"
            break
        if joint is not None:
            c, details = joint.step(c, basis, iteration, max_iter)
            reason = None
        else:
            damping, inner = (1e-5, 36) if method == "physical_polish" else (1e-3, 12)
            c, reason, details = orig.dbim_step(c, damping, inner, allowed)
        final_iteration = iteration
        details.update(iteration=iteration, cpu_s=time.process_time() - start_cpu)
        stats["iteration_details"].append(details)
        if (iteration in audit_steps or reason is not None) and allowed():
            audit(iteration)
        if reason is not None:
            stop = reason
            break
    if stop == "iteration_limit" and not allowed():
        stop = "cpu_limit"
    if final_iteration != audits[-1]["iteration"] and allowed():
        audit(final_iteration)
    stats.update(
        final_iteration=final_iteration, cpu_s=time.process_time() - start_cpu,
        wall_s=time.perf_counter() - start_wall, eligible_audits=sum(a["eligible"] for a in audits),
        best_eligible=best is not None,
    )
    if best is None:
        best = 0
    return Result(
        m=materials[best], coef=coefficients[best],
        last_m=basis.decode(c).reshape(-1), last_coef=c.copy(),
        best_iteration=audits[best]["iteration"], audits=audits,
        audit_coefficients=np.stack(coefficients), audit_materials=np.stack(materials),
        audit_predictions=np.stack(predictions), stats=stats, stop=stop,
        last_aux_current=None if joint is None else joint.p,
        last_aux_state=None if joint is None else joint.u,
    )


def run(model, basis, y, method, style="constant", noise_rel=0.0, *,
        max_iter=None, audit_steps=None, start_m=None, max_cpu_s=None):
    """Run one paired mechanism arm using its training ports and declared box."""
    method = _ALIASES.get(method, method)
    if method not in DEFAULT_ITERATIONS:
        raise ValueError(f"Unknown mechanism {method!r}")
    if max_iter is None:
        max_iter = DEFAULT_ITERATIONS[method]
    if audit_steps is None:
        audit_steps = (range(max_iter + 1) if method == "dbim" else
                       tuple(i for i in CURRENT_AUDITS if i <= max_iter))
    return _run(model, basis, y, method, style, noise_rel, max_iter, audit_steps, start_m, max_cpu_s)


def polish(model, basis, y, start_m, *, max_iter=40, max_cpu_s=None, noise_rel=0.0):
    """Offline material-only precision improvement against original fit ports."""
    audit_steps = tuple(i for i in (0, 1, 2, 4, 8, 12, 16, 24, 32) if i <= max_iter)
    return _run(
        model, basis, y, "physical_polish", "constant", noise_rel,
        max_iter, audit_steps, start_m, max_cpu_s,
    )
