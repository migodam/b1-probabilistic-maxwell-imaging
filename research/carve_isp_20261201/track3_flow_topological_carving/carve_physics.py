"""Original scalar-TM audit, reusable state solves, and finite local updates."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, process_time
import sys
import warnings

import numpy as np
from scipy import linalg


ROOT = Path(__file__).resolve().parents[3]
CAMPAIGN = ROOT / ".artifacts/hc_cie_tap_campaign_20261130"
LARGE_ENGINE = ROOT / ".artifacts/hc_cie_large_scale_20261130/track_A"
for dependency in (CAMPAIGN, LARGE_ENGINE):
    if str(dependency) not in sys.path:
        sys.path.insert(0, str(dependency))

from campaign_inputs import FFTGreen, _kernel


def norm(a):
    return np.sqrt(np.vdot(a, a).real)


def max_column_relative(error, rhs):
    numer = np.linalg.norm(error, axis=0)
    denom = np.linalg.norm(rhs, axis=0)
    return float(np.max(numer / np.maximum(denom, 1.e-30)))


@dataclass
class State:
    material: np.ndarray
    current: np.ndarray
    field: np.ndarray
    prediction: np.ndarray
    loss: float
    misfit: float
    engine: object = None


class DenseFactor:
    """Solve in the nonzero rows and recover the inactive rows exactly."""

    def __init__(self, material, green, kernel, counts):
        self.material, self.green, self.counts = material, green, counts
        self.active = np.flatnonzero(material)
        rows, cols = np.divmod(self.active, green.shape[1])
        block = kernel[(rows[:, None] - rows) % kernel.shape[0],
                       (cols[:, None] - cols) % kernel.shape[1]]
        counts["original_dense_green_entries"] += block.size
        block *= -material[self.active, None]
        block.flat[::len(self.active) + 1] += 1
        with warnings.catch_warnings():
            warnings.simplefilter("error", linalg.LinAlgWarning)
            self.factor = linalg.lu_factor(block, overwrite_a=True, check_finite=False)
        counts["dense_factors"] += 1
        counts["dense_factor_rows"] += len(self.active)

    def apply(self, rhs, adjoint, initial):
        self.counts["dense_adjoint_rhs" if adjoint else "dense_forward_rhs"] += rhs.shape[1]
        n, active = len(self.material), self.active
        if len(active) == n:
            return linalg.lu_solve(self.factor, rhs, trans=2 if adjoint else 0, check_finite=False)
        if adjoint:
            core = np.zeros_like(rhs)
            core[active] = linalg.lu_solve(self.factor, rhs[active], trans=2, check_finite=False)
            result = rhs + self.green.adjoint(self.material[:, None] * core)
            result[active] = core[active]
            return result
        result = rhs.copy()
        result[active] = 0
        target = rhs[active].copy()
        if np.any(result):
            target += self.material[active, None] * self.green.apply(result)[active]
        result[active] = linalg.lu_solve(self.factor, target, check_finite=False)
        return result


class IterativeFactor:
    """Use the inherited sparse Helmholtz factor with an original-VIE residual."""
    def __init__(self, material, audit, kernel):
        from large_helmholtz import FullWaveSolver

        case = audit.case
        self.audit = audit
        self.solver = FullWaveSolver(kernel, case.shape, material, k=case.k0,
                                     side_length=case.roi_L, radius=case.radius,
                                     device="cpu", backend="scipy", reduce_to_support=True,
                                     method="helmholtz9")
        audit.counts.update(self.solver.counts)

    def apply(self, rhs, adjoint, initial):
        audit = self.audit
        if audit.left <= 0:
            return None
        before = self.solver.counts.copy()
        wall_per_cpu = min(2., max(1., audit.wall / max(audit.elapsed, .01)))
        deadline = perf_counter() + audit.left * wall_per_cpu
        result = self.solver.solve(rhs, adjoint=adjoint, initial=initial, rtol=3.e-9,
                                   maxiter=70, restart=24, check_every=4, deadline=deadline)
        audit.counts.update(self.solver.counts - before)
        return result.current.detach().numpy() if result.converged else None


class ExactTM:
    """All candidates use the declared physical Green, masked ports, and paid clock."""

    tolerance = 1.e-7

    def __init__(self, case, budget_s, *, rank_dense=2450, journal=None):
        self.cpu_start, self.wall_start = process_time(), perf_counter()
        self.case, self.budget_s, self.rank_dense, self.journal = case, float(budget_s), rank_dense, journal
        self.counts, self.rows, self.solves = Counter(), [], []
        self.stages, self.snapshots = {}, []
        self.best = None
        self.last_solve_s = 0.
        self.green = case.green(counts=self.counts)
        self.normalizer = max(case.y2, 1.e-60)
        self.roi = np.asarray(case.metadata.get("public_roi_mask", np.ones(case.n)), bool).reshape(case.n)

    @property
    def elapsed(self):
        return process_time() - self.cpu_start

    @property
    def wall(self):
        return perf_counter() - self.wall_start

    @property
    def left(self):
        return self.budget_s - self.elapsed

    def apply_ports(self, current):
        self.counts["port_forward_rhs"] += current.shape[1]
        return np.where(self.case.mask, self.case.S @ current, 0.)

    def apply_ports_adjoint(self, residual):
        self.counts["port_adjoint_rhs"] += residual.shape[1]
        return self.case.S.conj().T @ np.where(self.case.mask, residual, 0.)

    def _engine(self, material, green, kernel):
        if np.count_nonzero(material) <= self.rank_dense:
            return DenseFactor(material, green, kernel, self.counts)
        return IterativeFactor(material, self, kernel)

    def _solve(self, state, rhs, *, adjoint=False, initial=None, green=None, kernel=None,
               label="original", verify=True):
        if self.left <= 0:
            return None
        original = green is None
        if original:
            green, kernel = self.green, self.case._kernel0
        material = state.material
        begin = self.elapsed
        row = dict(kind=label, adjoint=adjoint, rhs=rhs.shape[1], started_cpu_s=begin)
        self.solves.append(row)
        try:
            if not np.any(material) or not np.any(rhs):
                row["backend"] = "identity_or_zero_rhs"
                solution = rhs.copy()
            else:
                engine = state.engine
                if engine is None:
                    engine = self._engine(material, green, kernel)
                    state.engine = engine
                row["backend"] = type(engine).__name__
                solution = engine.apply(rhs, adjoint, initial)
            if solution is None or not np.isfinite(solution).all():
                row["status"] = "solver_failure"
                return None
            if verify:
                interaction = (green.adjoint(material[:, None] * solution) if adjoint else
                               material[:, None] * green.apply(solution))
                row["max_original_relative_residual"] = max_column_relative(solution - interaction - rhs, rhs)
                if row["max_original_relative_residual"] > self.tolerance:
                    row["status"] = "residual_failure"
                    return None
            row["status"] = "qualified"
            return solution
        except (ValueError, linalg.LinAlgError, linalg.LinAlgWarning, RuntimeError) as error:
            row.update(status="solver_failure", error=str(error))
            return None
        finally:
            row["completed_cpu_s"] = self.elapsed
            self.last_solve_s = row["completed_cpu_s"] - begin

    def solve(self, state, rhs, *, adjoint=False, initial=None, label="tangent"):
        return self._solve(state, rhs, adjoint=adjoint, initial=initial, label=label)

    def try_material(self, material, stage, current=None, *, initial=None):
        if self.left <= 0:
            return None
        case = self.case
        m = self.feasible(material)
        row = dict(index=len(self.rows), stage=stage, started_cpu_s=self.elapsed)
        self.rows.append(row)
        scratch = State(m, None, None, None, np.inf, np.inf)
        rhs = m[:, None] * case.B
        if current is None:
            current = self._solve(scratch, rhs, initial=initial, label="physical_candidate", verify=False)
        else:
            self.counts["reconstructed_current_audits"] += 1
        if current is None or not np.isfinite(current).all():
            row.update(status="state_unqualified", completed_cpu_s=self.elapsed)
            return None
        field = case.B + self.green.apply(current)
        rel = max_column_relative(current - m[:, None] * field, rhs)
        prediction = self.apply_ports(current)
        prior, _, _ = case.reg.evaluate(m)
        misfit = float(norm(prediction - case.Y) / np.sqrt(self.normalizer))
        loss = .5 * misfit**2 + prior
        completed = self.elapsed
        row.update(loss=loss, misfit=misfit, prior=prior, state_relres=rel,
                   completed_cpu_s=completed, wall_s=self.wall, active=int(np.count_nonzero(m)))
        if not np.isfinite(rel) or rel > self.tolerance or not np.isfinite(loss):
            row["status"] = "original_residual_failure"
            return None
        if completed > self.budget_s:
            row["status"] = "after_deadline"
            return None
        row["status"] = "qualified"
        state = State(m, current, field, prediction, loss, misfit, scratch.engine)
        if self.best is None or loss < self.best.loss - 1.e-13:
            row["incumbent"] = True
            self.best = state
            self.snapshots.append((row["index"], m.copy(), prediction.copy()))
        if self.journal is not None:
            self.journal(row, self.best)
        return state

    def feasible(self, material):
        case = self.case
        m = np.asarray(material, dtype=float).reshape(case.n).clip(case.lower, case.upper)
        m[~self.roi] = 0.
        return m

    def adjoint(self, state, residual=None):
        residual = state.prediction - self.case.Y if residual is None else residual
        return self.solve(state, self.apply_ports_adjoint(residual) / self.normalizer,
                          adjoint=True, label="physical_adjoint")

    def gradient(self, state):
        adjoint = self.adjoint(state)
        if adjoint is None:
            return None
        return self.real_gradient(state.material, state.field, adjoint)

    def real_gradient(self, material, field, adjoint):
        _, prior, _ = self.case.reg.evaluate(material)
        return np.real(np.sum(adjoint.conj() * field, axis=1)) + prior

    def damped_gradient(self, state, alpha):
        """Internal numerical absorption supplies a proposal with unchanged real ports."""
        case = self.case
        kernel = _kernel(case.centers, case.shape, case.radius, case.k0 + 1j * alpha)
        green = FFTGreen(kernel, case.shape, self.counts)
        self.counts["virtual_absorption_proposals"] += 1
        scratch = State(state.material, None, None, None, np.inf, np.inf)
        current = self._solve(scratch, state.material[:, None] * case.B, green=green, kernel=kernel,
                              label="virtual_forward")
        if current is None:
            return None
        field = case.B + green.apply(current)
        residual = self.apply_ports(current) - case.Y
        adjoint = self._solve(scratch, self.apply_ports_adjoint(residual) / self.normalizer,
                              adjoint=True, green=green, kernel=kernel, label="virtual_adjoint")
        return None if adjoint is None else self.real_gradient(state.material, field, adjoint)


@dataclass
class LocalResponse:
    indices: np.ndarray
    material: np.ndarray
    delta: np.ndarray
    current: np.ndarray
    prediction: np.ndarray
    finite_loss: float
    born_loss: float
    condition: float
    mutation_residual: float


class EditDictionary:
    """Selected columns of the original resolvent, shared by a fixed proposal pool."""
    def __init__(self, audit, state, indices, *, label="local_resolvent"):
        self.audit, self.state = audit, state
        self.support = np.asarray(np.unique(indices), dtype=int)
        basis = np.zeros((audit.case.n, len(self.support)), dtype=np.complex128)
        basis[self.support, np.arange(len(self.support))] = 1.
        self.resolvent = audit.solve(state, basis, label=label)
        self.interaction = self.receiver = None
        if self.resolvent is not None:
            self.interaction = audit.green.apply(self.resolvent)[self.support]
            self.receiver = audit.case.S @ self.resolvent
            audit.counts["local_receiver_rhs"] += len(self.support)
            audit.counts["local_dictionary_columns"] += len(self.support)

    def evaluate(self, indices, delta):
        audit, state = self.audit, self.state
        if self.resolvent is None or audit.left <= 0:
            return None
        indices = np.asarray(indices, dtype=int)
        if indices.ndim != 1 or not len(indices) or len(np.unique(indices)) != len(indices):
            raise ValueError("A local edit requires distinct pixel indices")
        if not np.isin(indices, self.support).all() or not audit.roi[indices].all():
            raise ValueError("A local edit must lie in its dictionary and the public ROI")
        local = np.searchsorted(self.support, indices)
        mat = state.material.copy()
        mat[indices] = (mat[indices] + delta).clip(audit.case.lower, audit.case.upper)
        delta = mat[indices] - state.material[indices]
        interaction = self.interaction[np.ix_(local, local)]
        core = np.eye(len(indices), dtype=complex) - delta[:, None] * interaction
        born = delta[:, None] * state.field[indices]
        try:
            singular = np.linalg.svd(core, compute_uv=False)
            if singular[-1] <= 1.e-8 * max(1., singular[0]):
                audit.counts["local_condition_rejections"] += 1
                return None
            condition = float(singular[0] / singular[-1])
            q = linalg.solve(core, born, check_finite=False)
        except (ValueError, linalg.LinAlgError):
            audit.counts["local_factor_failures"] += 1
            return None
        audit.counts["local_factors"] += 1
        audit.counts["local_rhs"] += born.shape[1]
        receiver = self.receiver[:, local]
        prediction = state.prediction + np.where(audit.case.mask, receiver @ q, 0.)
        born_prediction = state.prediction + np.where(audit.case.mask, receiver @ born, 0.)
        prior, _, _ = audit.case.reg.evaluate(mat)
        finite_loss = .5 * norm(prediction - audit.case.Y)**2 / audit.normalizer + prior
        born_loss = .5 * norm(born_prediction - audit.case.Y)**2 / audit.normalizer + prior
        mutation_residual = max_column_relative(core @ q - born, born)
        return LocalResponse(indices, mat, delta, state.current + self.resolvent[:, local] @ q,
                             prediction, float(finite_loss), float(born_loss), condition, mutation_residual)
