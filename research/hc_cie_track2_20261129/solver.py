"""Common scalar-TM CIE controls and continuation arms. Uses public inputs only."""
from __future__ import annotations

import os
for thread_flag in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[thread_flag] = "1"

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import fft, linalg as la
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, gmres

from inputs_model import AUSTRIA, HERE, load
from material_step import material_minimum

sys.path.insert(0, str(HERE / "inputs/reference"))
from research.research_fbg_r3_experiments.src.cie_tsom_baseline import _readout
from research.research_max_struct_r6.src.fft_tsom_ops import NativeFourierAPCS

ARMS = ("native", "nfft", "soft", "f0", "f1", "f1_pc", "d1", "d2")
INITIALS = ("zero", "bp", "uniform1", "uniform2", "uniform4", "seed1", "seed2", "seed3", "seed4", "seed5")
INNER = {"maxiter": 60, "ftol": 1e-12, "gtol": 1e-8}


def norm2(x):
    return float(np.vdot(x, x).real)


def total_transforms(counts):
    return sum(v for k, v in counts.items() if k.endswith("_2D_transforms"))


class Ports:
    def __init__(self, case, counts):
        self.matrix = case.S
        self.star = case.S.conj().T.copy()
        self.mask = case.mask
        self.counts = counts

    def apply(self, current):
        self.counts["receiver_forward_RHS"] += current.shape[1]
        data = self.matrix @ current
        if self.mask is not None:
            data *= self.mask
        return data

    def adjoint(self, data):
        self.counts["receiver_adjoint_RHS"] += data.shape[1]
        if self.mask is not None:
            data = data * self.mask
        return self.star @ data


def receiver_modes(case, rank, counts):
    """Rank-r DPCS with the actual per-source sets of observed rows."""
    observed = np.ones(case.Y.shape, dtype=bool) if case.mask is None else case.mask
    columns_by_mask = {}
    for source, column in enumerate(observed.T):
        columns_by_mask.setdefault(column.tobytes(), []).append(source)
    determ = np.empty_like(case.B)
    groups = []
    for columns in columns_by_mask.values():
        rows = np.flatnonzero(observed[:, columns[0]])
        P = case.S[rows]
        if P.shape[0] <= 80:
            u, s, vh = la.svd(P, full_matrices=False, check_finite=False)
            V = vh.conj().T
            counts["receiver_SVD"] += 1
        else:
            eigenvalues, u = la.eigh(P @ P.conj().T, check_finite=False,
                                    subset_by_index=(len(P) - min(rank, len(P)), len(P) - 1))
            s = np.sqrt(np.maximum(eigenvalues[::-1], 0))
            u = u[:, ::-1]
            active = s > 1e-12 * s[0]
            s, u = s[active], u[:, active]
            V = (P.conj().T @ u) / s
            counts["receiver_Gram_eigh"] += 1
        r = min(rank, np.count_nonzero(s > 1e-12 * s[0]))
        v = V[:, :r].copy()
        determ[:, columns] = v @ ((u[:, :r].conj().T @ case.Y[np.ix_(rows, columns)]) / s[:r, None])
        groups.append((np.asarray(columns), v))
    return determ, groups


class CoefficientSpace:
    """Native APCS coordinates, or complete unitary Fourier correction."""
    def __init__(self, shape, mf, groups, counts):
        self.ops = [(columns, NativeFourierAPCS(shape, mf, v, counts)) for columns, v in groups]
        self.frequencies = self.ops[0][1].frequencies
        self.n = int(np.prod(shape))

    def apply(self, x):
        if len(self.ops) == 1:
            return self.ops[0][1].apply(x)
        f = np.zeros((self.n, x.shape[1]), dtype=complex)
        for columns, op in self.ops:
            f[:, columns] = op.apply(x[:, columns])
        return f

    def adjoint(self, x):
        if len(self.ops) == 1:
            return self.ops[0][1].adjoint(x)
        coefs = np.zeros((len(self.frequencies), x.shape[1]), dtype=complex)
        for columns, op in self.ops:
            coefs[:, columns] = op.adjoint(x[:, columns])
        return coefs


class SoftSpace:
    """Project onto span(Fourier, receiver singular directions)."""
    def __init__(self, shape, mf, groups, counts):
        self.counts = counts
        self.shape = shape
        axes = [np.unique(np.r_[np.arange(mf), np.arange(n - mf, n)]) for n in shape]
        self.mask = np.zeros(shape, dtype=bool)
        self.mask[np.ix_(*axes)] = True
        self.extra = []
        for columns, v in groups:
            remainder = v - self.fourier(v)
            u, s, _ = la.svd(remainder, full_matrices=False, check_finite=False)
            u = u[:, s > 1e-11].copy()
            self.extra.append((columns, u, u.conj().T.copy()))
            counts["soft_span_SVD"] += 1

    def fourier(self, x):
        self.counts["soft_FFT_calls"] += 1
        self.counts["soft_IFFT_calls"] += 1
        self.counts["soft_FFT_2D_transforms"] += x.shape[1]
        self.counts["soft_IFFT_2D_transforms"] += x.shape[1]
        spectrum = fft.fftn(x.reshape(self.shape + (-1,)), axes=(0, 1), norm="ortho")
        spectrum[~self.mask] = 0
        return fft.ifftn(spectrum, axes=(0, 1), norm="ortho").reshape(x.shape)

    def project(self, x):
        y = self.fourier(x)
        if len(self.extra) == 1:
            _, u, uh = self.extra[0]
            return y + u @ (uh @ x)
        for columns, u, uh in self.extra:
            y[:, columns] += u @ (uh @ x[:, columns])
        return y


def dense_green(green):
    kernel = fft.ifftn(green.spectrum)
    green.cost["Green_dense_IFFT_2D_transforms"] += 1
    rows, cols = np.indices(green.shape).reshape(2, -1)
    dr = (rows[:, None] - rows[None, :]) % green.pad[0]
    dc = (cols[:, None] - cols[None, :]) % green.pad[1]
    return np.asarray(kernel[dr, dc], dtype=complex)


class PhysicalAudit:
    """Original Maxwell solve. Exact zero rows can be eliminated before LU."""
    def __init__(self, case, green, counts):
        self.case = case
        self.green = green
        self.counts = counts
        self.kernel = None
        self.dense = None
        self.previous = None

    def direct(self, m, rhs, indices):
        n = len(m)
        if n <= 1500:
            if self.dense is None:
                self.dense = dense_green(self.green)
            green = self.dense if len(indices) == n else self.dense[np.ix_(indices, indices)]
        else:
            if self.kernel is None:
                self.kernel = fft.ifftn(self.green.spectrum)
                self.counts["Green_dense_IFFT_2D_transforms"] += 1
            rows, cols = np.unravel_index(indices, self.green.shape)
            dr = (rows[:, None] - rows[None, :]) % self.green.pad[0]
            dc = (cols[:, None] - cols[None, :]) % self.green.pad[1]
            green = self.kernel[dr, dc]
        active = len(indices)
        A = np.empty((active, active), dtype=complex, order="F")
        np.multiply(green, -m[indices, None], out=A)
        A[np.diag_indices(active)] += 1
        lu = la.lu_factor(A, overwrite_a=True, check_finite=False)
        self.counts["LU"] += 1
        self.counts["LU_active_dimension_sum"] += active
        self.counts["LU_active_dimension_max"] = max(active, self.counts["LU_active_dimension_max"])
        self.counts["physical_LU_RHS"] += rhs.shape[1]
        J = np.zeros_like(rhs)
        J[indices] = la.lu_solve(lu, rhs[indices], check_finite=False)
        return J

    def krylov(self, m, rhs):
        n, ns = rhs.shape
        op = LinearOperator((n, n), matvec=lambda v: v - m * self.green.apply(v), dtype=complex)
        diagonal = 1 - m * self.green.diagonal
        pre = LinearOperator((n, n), matvec=lambda v: v / diagonal, dtype=complex)
        result = np.empty_like(rhs)
        for s in range(ns):
            x0 = None if self.previous is None else self.previous[:, s]
            self.counts["physical_GMRES_RHS"] += 1
            result[:, s], info = gmres(op, rhs[:, s], x0=x0, M=pre, rtol=1e-8, atol=0.,
                                      restart=60, maxiter=3)
            if info:
                self.counts["physical_GMRES_fallback"] += 1
                return self.direct(m, rhs, np.flatnonzero(m))
        return result

    def state(self, material):
        rhs = material[:, None] * self.case.B
        indices = np.flatnonzero(material)
        self.counts["physical_audits"] += 1
        if not len(indices):
            self.previous = np.zeros_like(rhs)
            return self.previous, 0.
        if len(indices) <= 1500:
            J = self.direct(material, rhs, indices)
        else:
            J = self.krylov(material, rhs)
        f = J - material[:, None] * self.green.apply(J) - rhs
        error = np.sqrt(norm2(f) / max(norm2(rhs), 1e-300))
        if not np.isfinite(error) or error > 2e-7:
            raise FloatingPointError(f"Original Maxwell audit failed residual check: {error:g}")
        self.previous = J
        return J, error


def modes_and_schedule(case):
    if case.measured:
        return (6, 10, 16), (6., 2., .5), 5
    if case.id in (AUSTRIA[0], AUSTRIA[2]):
        return (5, 8, 10), (8., 2., .5), 15
    return (5, 7, 10), (6., 2., .5), 15


def initial_material(case, ports, label):
    if label == "zero":
        m = np.zeros(case.n)
    elif label == "bp":
        J = ports.adjoint(case.Y)
        sy = ports.apply(J)
        J *= np.sum(abs(J) ** 2, axis=0) / np.maximum(np.sum(abs(sy) ** 2, axis=0), 1e-300)
        weights = 1 / np.maximum(np.sum(abs(case.B) ** 2, axis=0), 1e-300)
        m = np.sum(weights * (case.B.conj() * J).real, axis=1)
        m /= np.maximum(np.sum(weights * abs(case.B) ** 2, axis=1), 1e-300)
    elif label.startswith("uniform"):
        m = np.full(case.n, float(label[-1]))
    elif label.startswith("seed"):
        rng = np.random.default_rng(2026112900 + int(label[-1]))
        x = gaussian_filter(rng.standard_normal(case.shape), sigma=min(case.shape) / 12)
        m = 4 * (x.ravel() - x.min()) / (x.max() - x.min())
    else:
        raise ValueError(f"Unknown initial material {label}")
    return np.clip(m, case.lower, case.upper)


def preconditioner(beta, m):
    return (beta / (1 + beta * m))[:, None]


def square_sum(res, weights, axis=None):
    return np.sum(weights * abs(res) ** 2, axis=axis)


def state_value(J, E, m, beta, ws):
    return .5 * float(square_sum(preconditioner(beta, m) * (J - m[:, None] * E), ws))


def complex_readout(J, E, m, beta, ws, case, bounds_pairs, counts):
    """Closed-form pixel seed, with the historical coupled prior as a refinement."""
    counts["material_readouts"] += 1
    seed = material_minimum(J, E, m, beta, ws, case.upper, lower=case.lower)
    b2 = abs(beta) ** 2
    a = beta.real
    e2 = np.sum(ws * abs(E) ** 2, axis=1)
    j2 = np.sum(ws * abs(J) ** 2, axis=1)
    cross = np.sum(ws * (J.conj() * E).real, axis=1)
    constant, linear, quadratic = -cross - a * j2, e2 - b2 * j2, a * e2 + b2 * cross

    def value_grad(x):
        counts["material_inner_evaluations"] += 1
        den = 1 + x * (2 * a + b2 * x)
        num = j2 + x * (-2 * cross + e2 * x)
        v, g = case.reg.evaluate(x)[:2]
        return v + .5 * b2 * np.sum(num / den), g + b2 * (
            constant + x * (linear + quadratic * x)) / den ** 2

    old_value = value_grad(m)[0]
    seed_value = value_grad(seed)[0]
    start = seed if seed_value < old_value else m
    opt = minimize(value_grad, start, jac=True, method="L-BFGS-B", bounds=bounds_pairs, options=INNER)
    counts["material_inner_iterations"] += int(opt.nit)
    if not np.all(np.isfinite(opt.x)) or value_grad(opt.x)[0] > min(old_value, seed_value):
        counts["material_inner_reverts"] += 1
        return start
    return opt.x


def block_value(D, J, E, m, beta, wd, ws, reg):
    return .5 * float(square_sum(D, wd)) + state_value(J, E, m, beta, ws) + reg(m)[0]


def adaptive_parameter(t, beta, m, J, E, ws, schedule, updates_left):
    """Measure the proposed change in the rescaled constitutive residual."""
    dt = (1 - t) / updates_left
    trial_t = t + dt
    trial_beta = schedule(trial_t)
    old = preconditioner(beta, m)
    new = preconditioner(trial_beta, m)
    f = J - m[:, None] * E
    ratio = np.sqrt(square_sum(f * (new - old), ws) / max(square_sum(f * old, ws), 1e-300))
    objective_scale = .5 * abs(np.log(schedule(1) / schedule(0))) * dt
    if updates_left > 1 and ratio > objective_scale:
        trial_t = t + dt * max(.5, objective_scale / ratio)
    return float(trial_t)


def run_case(case_id, arm, initial, per_stage, result_dir, full_path=False, *,
             case_reader=load, stage_reader=modes_and_schedule):
    wall0, cpu0 = time.perf_counter(), time.process_time()
    case = case_reader(case_id)
    counts = Counter()
    ports = Ports(case, counts)
    green0 = case.green(counts=counts)
    exact = PhysicalAudit(case, green0, counts)
    modes, stages, rank = stage_reader(case)
    b0, b1 = stages[0], stages[-1]
    schedule = lambda t: b0 * (b1 / b0) ** t
    reg = lambda m: case.reg.evaluate(m)[:2]
    bounds = (np.full(case.n, case.lower), np.full(case.n, case.upper))
    bounds_pairs = list(zip(*bounds))
    mat = initial_material(case, ports, initial)
    JD, groups = receiver_modes(case, rank, counts)
    wd = 1 / np.maximum(np.sum(abs(case.Y) ** 2, axis=0), 1e-300)
    ws = 1 / np.maximum(np.sum(abs(case.B) ** 2, axis=0), 1e-300)
    total = 3 * per_stage
    step = 0
    J = JD.copy()
    states, preds, aux, records = [], [], [], []
    series = np.zeros((total, 11), dtype=np.float64)
    path = np.empty((total + 1, case.n), dtype=np.float32) if full_path else None
    if path is not None:
        path[0] = mat
    audit_beta, audit_alpha = b0, 0.

    def checkpoint(stage):
        Je, err = exact.state(mat)
        pred = ports.apply(Je)
        residual2 = norm2(pred - case.Y) / case.y2
        phi = .5 * residual2 + reg(mat)[0]
        t_cpu, t_wall = time.process_time() - cpu0, time.perf_counter() - wall0
        records.append({
            "step": step, "stage": stage, "physical_objective": float(phi),
            "physical_relative_error": float(np.sqrt(residual2)), "forward_solver_relative_residual": float(err),
            "beta_real": float(np.real(audit_beta)), "beta_imag": float(np.imag(audit_beta)),
            "alpha": float(audit_alpha), "CPU_s": t_cpu, "wall_s": t_wall,
            "FFT_2D": total_transforms(counts), "LU": counts["LU"],
        })
        states.append(mat.copy())
        preds.append(pred)
        aux.append(J.copy())

    checkpoint(-1)
    native = arm == "native"
    coeff = arm in ("native", "nfft")
    single = arm not in ("native", "nfft", "soft")
    old_coefficients = None
    t = 0.
    try:
        for stage, mf in enumerate(modes):
            if coeff:
                coeff_groups = groups if native else [(np.arange(case.ns), np.zeros((case.n, 0), complex))]
                space = CoefficientSpace(case.shape, mf if native else case.shape[0] // 2, coeff_groups, counts)
                A = np.zeros((len(space.frequencies), case.ns), dtype=complex)
                if old_coefficients is not None:
                    for i, mode in enumerate(space.frequencies):
                        if tuple(mode) in old_coefficients:
                            A[i] = old_coefficients[tuple(mode)]
                J = JD + space.apply(A)
            else:
                space = SoftSpace(case.shape, mf, groups, counts)
                J = space.project(J)
            E = case.B + green0.apply(J)
            old_grad = old_dir = None
            previous_pc = None
            for inner in range(per_stage):
                prev_t = t
                if arm == "f1_pc":
                    if step:
                        t = adaptive_parameter(t, schedule(t), mat, J, E, ws, schedule, total - step)
                        counts["adaptive_shortened"] += int(t < prev_t + (1 - prev_t) / (total - step))
                else:
                    t = step / max(total - 1, 1)
                if arm in ("native", "nfft", "soft"):
                    bj, bm = b0, stages[stage]
                elif arm == "f0":
                    bj = bm = stages[stage]
                elif arm == "d1":
                    b = 0. if t == 0 or t == 1 else -.5 * (b0 - b1) * np.sin(np.pi * t) ** 2
                    bj = bm = complex(schedule(t), b)
                else:
                    bj = bm = schedule(t)
                alpha = (1 - t) ** 2 / (case.shape[0] * case.dx) if arm == "d2" else 0.
                green = green0
                if arm == "d2":
                    green = case.green(alpha, counts) if alpha else green0
                    E = case.B + green.apply(J)
                D = ports.apply(J) - case.Y
                predictor_taken = 0
                if arm == "f1_pc":
                    now = (prev_t, J.copy(), E.copy(), D.copy(), mat.copy())
                    if previous_pc is not None:
                        old_t, j_old, e_old, d_old, m_old = previous_pc
                        scale = min(1., (t - prev_t) / max(prev_t - old_t, 1e-16))
                        JP = J + scale * (J - j_old)
                        EP = E + scale * (E - e_old)
                        DP = D + scale * (D - d_old)
                        MP = np.clip(mat + scale * (mat - m_old), *bounds)
                        if block_value(DP, JP, EP, MP, bj, wd, ws, reg) < block_value(D, J, E, mat, bj, wd, ws, reg):
                            J, E, D, mat = JP, EP, DP, MP
                            old_grad = old_dir = None
                            counts["predictors_accepted"] += 1
                            predictor_taken = 1
                        counts["predictors_evaluated"] += 1
                    previous_pc = now

                p = preconditioner(bj, mat)
                state = J - mat[:, None] * E
                # Use modulus weights for complex beta, exactly coupling the conjugate paths.
                q = abs(p) ** 2 * (state * ws) if np.imag(bj) else p * ((p * state) * ws)
                gradient = ports.adjoint(D * wd) + q - green.adjoint(mat[:, None] * q)
                g = space.adjoint(gradient) if coeff else space.project(gradient)
                axis = 0 if native else None
                direction = -g
                if old_grad is not None:
                    pr = np.maximum(0., np.sum((g.conj() * (g - old_grad)).real, axis=axis) /
                                    np.maximum(np.sum(abs(old_grad) ** 2, axis=axis), 1e-300))
                    direction += old_dir * pr
                    bad = np.sum((g.conj() * direction).real, axis=axis) >= 0
                    if native:
                        direction[:, bad] = -g[:, bad]
                    elif bad:
                        direction = -g
                dJ = space.apply(direction) if coeff else direction
                dE = green.apply(dJ)
                dD = ports.apply(dJ)
                dstate = dJ - mat[:, None] * dE
                bb = wd * np.sum(abs(dD) ** 2, axis=0) + ws * np.sum(abs(p * dstate) ** 2, axis=0)
                if not native:
                    bb = np.sum(bb)
                gd = np.sum((g.conj() * direction).real, axis=axis)
                length = -gd / np.maximum(bb, 1e-300)
                delta_J = length * dJ
                J += delta_J
                E += length * dE
                if coeff:
                    A += length * direction
                old_grad, old_dir = g, direction
                if single:
                    start_mat_energy = state_value(J, E, mat, bm, ws) + reg(mat)[0]
                if np.imag(bm):
                    updated = complex_readout(J, E, mat, bm, ws, case, bounds_pairs, counts)
                else:
                    updated, inner_receipt = _readout(J, E, mat, float(np.real(bm)), ws, 1., bounds, reg,
                                                     True, {"cache_material_value_gradient": True}, counts)
                    counts["material_inner_iterations"] += inner_receipt["material_inner_nit"]
                current_delta = float(np.sum(length * gd + .5 * length ** 2 * bb))
                state_energy = state_value(J, E, updated, bj, ws)
                reg_after = reg(updated)[0]
                material_delta = state_energy + reg_after - start_mat_energy if single else np.nan
                # Polynomial evaluation can round differently from the direct residual.
                if single and material_delta > 64 * np.finfo(float).eps * max(1., start_mat_energy):
                    counts["material_monotonic_guard"] += 1
                    updated = mat
                    state_energy = state_value(J, E, mat, bj, ws)
                    reg_after = reg(mat)[0]
                    material_delta = 0.
                series[step] = (t, float(np.real(bj)), float(np.imag(bj)), float(np.real(bm)), alpha,
                                float(np.sqrt(norm2(delta_J))), float(np.sqrt(norm2(updated - mat))),
                                .5 * float(square_sum(D + dD * length, wd)) + state_energy + reg_after,
                                current_delta, material_delta, predictor_taken)
                mat = updated
                step += 1
                if path is not None:
                    path[step] = mat
                audit_beta, audit_alpha = bm, alpha
                if step % 50 == 0 or inner == per_stage - 1:
                    checkpoint(stage)
            if coeff:
                old_coefficients = {tuple(mode): A[i].copy() for i, mode in enumerate(space.frequencies)}
        status = "completed"
        error = None
    except (FloatingPointError, la.LinAlgError) as exc:
        status = "failed_after_start"
        error = str(exc)

    file = Path(result_dir) / f"{case_id}__{arm}__{initial}__{per_stage}.npz"
    best = min(range(len(records)), key=lambda i: records[i]["physical_objective"])
    receipt = {
        "case": case_id, "arm": arm, "initial": initial, "iterations_per_stage": per_stage,
        "status": status, "error": error, "updates": step, "best_checkpoint": best,
        "DPCS_ranks": [int(v.shape[1]) for _, v in groups],
        "trace": records, "counts": dict(counts), "FFT_2D": total_transforms(counts), "LU": counts["LU"],
        "CPU_s": time.process_time() - cpu0, "wall_s": time.perf_counter() - wall0,
        "series_columns": ["t", "beta_j_real", "beta_j_imag", "beta_m_real", "alpha",
                           "current_change_l2", "material_change_l2", "current_metric_joint_energy",
                           "current_block_delta", "material_block_delta_same_energy", "predictor_accepted"],
    }
    fields = {
        "material": states[best], "material_final": mat, "materials": np.array(states),
        "train_predictions": np.asarray(preds), "aux_current": aux[best], "aux_current_final": J,
        "series": series[:step], "receipt": np.array(json.dumps(receipt, allow_nan=False)),
    }
    if path is not None:
        fields["material_path_float32"] = path[:step + 1]
        fields["aux_checkpoints"] = np.array(aux)
    temp = file.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **fields)
    temp.replace(file)
    file.with_suffix(".json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    result = {key: receipt[key] for key in ("case", "arm", "initial", "iterations_per_stage", "status", "updates",
                                           "CPU_s", "wall_s", "FFT_2D", "LU", "error")}
    result["selected"] = records[best]
    return result
