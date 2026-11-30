"""Portable extracts of the benchmark CPU core and its exact SciPy material update.

Historical origins: hc_cie_vl_benchmark_20261129/core.py, R8 worktree
cie_tsom_baseline._readout and fft_tsom_ops.NativeFourierAPCS.
No original inputs or hard-coded storage paths are included.
"""
from __future__ import annotations
from collections import Counter
import time
import numpy as np
from scipy import fft, linalg as la
from scipy.fft import fftn, ifftn
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, gmres

from campaign_inputs import Case, FFTGreen

class NativeFourierAPCS:
    def __init__(self, shape, mf, Vd, cost=None):
        self.shape = tuple(map(int, shape))
        mf=int(mf)
        if len(self.shape) != 2 or not 1 <= int(mf) <= min(self.shape)//2:
            raise ValueError('Two-dimensional grid and legal four-corner mask required')
        axes = [np.unique(np.r_[np.arange(mf), np.arange(s-mf, s)]) for s in self.shape]
        self.frequencies = np.array(np.meshgrid(*axes,indexing='ij')).reshape(2,-1).T
        self.Vd = np.asarray(Vd,complex)
        self.n = int(np.prod(self.shape)); self.k = len(self.frequencies)
        if self.Vd.ndim != 2 or self.Vd.shape[0] != self.n: raise ValueError('DPCS grid mismatch')
        self.cost = Counter() if cost is None else cost

    def project(self, x):
        self.cost['DPCS_projection_RHS'] += x.shape[1]
        return x-self.Vd@(self.Vd.conj().T@x)

    def apply(self, coefficients):
        a=np.asarray(coefficients,complex)
        if a.ndim != 2 or a.shape[0] != self.k: raise ValueError('Expected mask coefficients by source')
        packed=np.zeros(self.shape+(a.shape[1],),complex)
        packed[tuple(self.frequencies.T)] = a
        self.cost['coefficient_IFFT_calls'] += 1
        self.cost['coefficient_IFFT_2D_transforms'] += a.shape[1]
        field=ifftn(packed,axes=(0,1),norm='ortho').reshape(self.n,-1)
        return self.project(field)

    def adjoint(self, current):
        z=np.asarray(current,complex)
        if z.ndim != 2 or z.shape[0] != self.n: raise ValueError('Expected cell by source current')
        packed=self.project(z).reshape(self.shape+(z.shape[1],))
        self.cost['coefficient_FFT_calls'] += 1
        self.cost['coefficient_FFT_2D_transforms'] += z.shape[1]
        spectrum=fftn(packed,axes=(0,1),norm='ortho')
        return spectrum[tuple(self.frequencies.T)]

    def transport(self, old, old_frequencies):
        """Exact nested-mask zero padding without changing coefficient metric."""
        lookup={tuple(f): i for i,f in enumerate(old_frequencies)}
        out=np.zeros((self.k,old.shape[1]),complex)
        for i,f in enumerate(self.frequencies):
            if tuple(f) in lookup: out[i]=old[lookup[tuple(f)]]
        return out


def _readout(J, Q, m, beta, weights, rho, bounds, reg, has_reg, config, cost):
    """Direct shared REAL modified-contrast LS, then common-prior inner solve."""
    lo, hi = bounds
    if beta is None:
        V, T = Q, J
        lower, upper = lo, hi
    else:
        V, T = Q + beta*J, beta*J
        lower = beta*lo/(1+beta*lo)
        upper = beta*hi/(1+beta*hi)
    den = np.sum(weights[None, :] * np.abs(V)**2, axis=1)
    num = np.sum(weights[None, :] * np.real(V.conj()*T), axis=1)
    previous = m if beta is None else beta*m/(1+beta*m)
    r = np.divide(num, den, out=previous.copy(), where=den > np.finfo(float).tiny)
    r = np.clip(r, lower, upper)
    seed = r if beta is None else r/(beta*(1-r))
    seed = np.clip(seed, lo, hi)
    cost['material_readouts'] += 1
    if not has_reg:
        return seed, dict(material_inner_nit=0, material_inner_success=True)

    # R(m) is the SAME public material prior; a ridge on R is a different prior.
    def value_grad(z):
        if beta is None:
            R = J-z[:, None]*Q
            dR = -Q
        else:
            rr = beta*z/(1+beta*z)
            R = beta*J-rr[:, None]*V
            dR = -beta*V/(1+beta*z[:, None])**2
        val, grad = reg(z)
        cost['material_inner_evaluations'] += 1
        return (.5*rho*float(np.sum(weights[None, :]*np.abs(R)**2))+float(val),
                rho*np.sum(weights[None, :]*np.real(dR.conj()*R), axis=1)+np.asarray(grad, float))
    # The previous iterate is a legitimate fallback for an inexact inner solve.
    f_old = value_grad(m)[0]
    f_seed = value_grad(seed)[0]
    start = seed if f_seed < f_old else m.copy()
    opt = minimize(value_grad, start, jac=True, method='L-BFGS-B',
                   bounds=list(zip(lo, hi)), options={
                       'maxiter': int(config.get('material_inner_maxiter', 60)),
                       'ftol': float(config.get('material_inner_ftol', 1e-12)),
                       'gtol': float(config.get('material_inner_gtol', 1e-8))})
    z = np.asarray(opt.x, float)
    if not np.all(np.isfinite(z)) or value_grad(z)[0] > min(f_old, f_seed):
        z = start
    return z, dict(material_inner_nit=int(opt.nit), material_inner_success=bool(opt.success),
                   material_inner_message=str(opt.message))


def norm2(x):
    return float(np.vdot(x, x).real)


def total_transforms(counts):
    return sum(v for k, v in counts.items() if k.endswith("_2D_transforms"))


class Ports:
    def __init__(self, case: Case, counts: Counter):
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


def receiver_modes(case: Case, max_rank: int, counts: Counter, noise_cap: bool = True):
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
            k_eigh = min(max_rank, len(P))
            ev, u = la.eigh(P @ P.conj().T, check_finite=False, subset_by_index=(len(P) - k_eigh, len(P) - 1))
            s = np.sqrt(np.maximum(ev[::-1], 0.0))
            u = u[:, ::-1]
            active = s > 1e-12 * s[0]
            s, u = s[active], u[:, active]
            V = (P.conj().T @ u) / s
            counts["receiver_Gram_eigh"] += 1
        thresh = 0.1 * s[0] if (noise_cap and not case.measured) else 1e-12 * s[0]
        r = min(max_rank, max(1, int(np.count_nonzero(s >= thresh))))
        v = V[:, :r].copy()
        determ[:, columns] = v @ ((u[:, :r].conj().T @ case.Y[np.ix_(rows, columns)]) / s[:r, None])
        groups.append((np.asarray(columns), v))
    return determ, groups


class CoefficientSpace:
    def __init__(self, shape, mf, groups, counts):
        self.ops = [(cols, NativeFourierAPCS(shape, mf, v, counts)) for cols, v in groups]
        self.frequencies = self.ops[0][1].frequencies
        self.n = int(np.prod(shape))

    def apply(self, x):
        if len(self.ops) == 1:
            return self.ops[0][1].apply(x)
        f = np.zeros((self.n, x.shape[1]), dtype=complex)
        for cols, op in self.ops:
            f[:, cols] = op.apply(x[:, cols])
        return f

    def adjoint(self, x):
        if len(self.ops) == 1:
            return self.ops[0][1].adjoint(x)
        c = np.zeros((len(self.frequencies), x.shape[1]), dtype=complex)
        for cols, op in self.ops:
            c[:, cols] = op.adjoint(x[:, cols])
        return c


class SoftSpace:
    def __init__(self, shape, mf, groups, counts):
        self.counts = counts
        self.shape = shape
        axes = [np.unique(np.r_[np.arange(mf), np.arange(n - mf, n)]) for n in shape]
        self.mask = np.zeros(shape, dtype=bool)
        self.mask[np.ix_(*axes)] = True
        self.extra = []
        for cols, v in groups:
            rem = v - self.fourier(v)
            u, s, _ = la.svd(rem, full_matrices=False, check_finite=False)
            u = u[:, s > 1e-11].copy()
            self.extra.append((cols, u, u.conj().T.copy()))
            counts["soft_span_SVD"] += 1

    def fourier(self, x):
        self.counts["soft_FFT_2D_transforms"] += x.shape[1]
        self.counts["soft_IFFT_2D_transforms"] += x.shape[1]
        spec = fft.fftn(x.reshape(self.shape + (-1,)), axes=(0, 1), norm="ortho")
        spec[~self.mask] = 0
        return fft.ifftn(spec, axes=(0, 1), norm="ortho").reshape(x.shape)

    def project(self, x):
        y = self.fourier(x)
        if len(self.extra) == 1:
            _, u, uh = self.extra[0]
            return y + u @ (uh @ x)
        for cols, u, uh in self.extra:
            y[:, cols] += u @ (uh @ x[:, cols])
        return y


def _dense_green(green: FFTGreen):
    kernel = fft.ifftn(green.spectrum)
    rows, cols = np.indices(green.shape).reshape(2, -1)
    dr = (rows[:, None] - rows[None, :]) % green.pad[0]
    dc = (cols[:, None] - cols[None, :]) % green.pad[1]
    return np.asarray(kernel[dr, dc], dtype=complex)


class PhysicalAudit:
    def __init__(self, case: Case, green: FFTGreen, counts: Counter):
        self.case = case
        self.green = green
        self.counts = counts
        self.dense = None
        self.kernel = None
        self.previous = None

    def direct(self, m, rhs, indices):
        n = len(m)
        if n <= 1500:
            if self.dense is None:
                self.dense = _dense_green(self.green)
            g = self.dense if len(indices) == n else self.dense[np.ix_(indices, indices)]
        else:
            if self.kernel is None:
                self.kernel = fft.ifftn(self.green.spectrum)
            rows, cols = np.unravel_index(indices, self.green.shape)
            dr = (rows[:, None] - rows[None, :]) % self.green.pad[0]
            dc = (cols[:, None] - cols[None, :]) % self.green.pad[1]
            g = self.kernel[dr, dc]
        active = len(indices)
        A = np.empty((active, active), dtype=complex, order="F")
        np.multiply(g, -m[indices, None], out=A)
        A[np.diag_indices(active)] += 1.0
        lu = la.lu_factor(A, overwrite_a=True, check_finite=False)
        self.counts["LU"] += 1
        J = np.zeros_like(rhs)
        J[indices] = la.lu_solve(lu, rhs[indices], check_finite=False)
        return J

    def krylov(self, m, rhs):
        n, ns = rhs.shape
        op = LinearOperator((n, n), matvec=lambda v: v - m * self.green.apply(v), dtype=complex)
        diag = 1.0 - m * self.green.diagonal
        pre = LinearOperator((n, n), matvec=lambda v: v / diag, dtype=complex)
        res = np.empty_like(rhs)
        for s in range(ns):
            x0 = None if self.previous is None else self.previous[:, s]
            res[:, s], info = gmres(op, rhs[:, s], x0=x0, M=pre, rtol=1e-8, atol=0.0, restart=60, maxiter=3)
            if info:
                return self.direct(m, rhs, np.flatnonzero(m))
        return res

    def state(self, m):
        rhs = m[:, None] * self.case.B
        idx = np.flatnonzero(m)
        self.counts["physical_audits"] += 1
        if not len(idx):
            self.previous = np.zeros_like(rhs)
            return self.previous, 0.0
        J = self.direct(m, rhs, idx) if len(idx) <= 1500 else self.krylov(m, rhs)
        f = J - m[:, None] * self.green.apply(J) - rhs
        err = np.sqrt(norm2(f) / max(norm2(rhs), 1e-300))
        self.previous = J
        return J, err


def default_schedule(case: Case):
    if case.measured:
        return (6, 10, 16), (6.0, 2.0, 0.5), 5
    if case.case_id in ("austria_eps4_400MHz", "austria_eps5p5_400MHz", "austria_eps7_400MHz"):
        return (5, 8, 10), (8.0, 2.0, 0.5), 15
    if case.shape[0] <= 24:
        return (4, 6, 9), (6.0, 2.0, 0.5), 15
    return (5, 7, 10), (6.0, 2.0, 0.5), 15


def run_bp(case: Case) -> dict:
    t0, c0 = time.perf_counter(), time.process_time()
    counts = Counter()
    ports = Ports(case, counts)
    green0 = case.green(0.0, counts)
    exact = PhysicalAudit(case, green0, counts)
    J = ports.adjoint(case.Y)
    sy = ports.apply(J)
    J *= np.sum(abs(J) ** 2, axis=0) / np.maximum(np.sum(abs(sy) ** 2, axis=0), 1e-300)
    ws = 1.0 / np.maximum(np.sum(abs(case.B) ** 2, axis=0), 1e-300)
    m = np.sum(ws * (case.B.conj() * J).real, axis=1) / np.maximum(np.sum(ws * abs(case.B) ** 2, axis=1), 1e-300)
    m = np.clip(m, case.lower, case.upper)
    Je, _ = exact.state(m)
    pred = ports.apply(Je)
    rel_res = float(np.sqrt(norm2(pred - case.Y) / case.y2))
    phi = 0.5 * rel_res ** 2 + case.reg.evaluate(m)[0]
    return {
        "material": m, "phi": float(phi), "train_res": rel_res,
        "CPU_s": time.process_time() - c0, "wall_s": time.perf_counter() - t0,
        "FFT_2D": total_transforms(counts), "LU": counts["LU"], "updates": 1,
    }


def run_solver(case: Case, arm: str, per_stage: int = 300, audit_stride: int = 50) -> dict:
    """
    Arms:
      - bp       : Backpropagation (non-iterative Chen Xudong reference)
      - nie      : Zhong-Chen 2016 NIE (noise-capped DPCS, single-beta, coeff gate)
      - hard_cie : Native FFT-TSOM Dual-CIE (noise-capped DPCS, sourcewise PR+)
      - soft_cie : Soft-Visible Dual-CIE (span(V_r, F_M), global PR+, strongest baseline)
      - d2_cont  : Track 2 original D2 (Soft-Visible Single-beta, continuous alpha=(1-t)^2/L)
      - vl_dual  : Virtual-Loss Dual-CIE (Soft-Visible Dual-beta + 3-stage piecewise alpha=(1/L, 0.25/L, 0))
      - vl_single: Virtual-Loss Single-beta CIE (Soft-Visible Single-beta + 3-stage piecewise alpha=(1/L, 0.25/L, 0))
    """
    if arm == "bp":
        return run_bp(case)

    t0, c0 = time.perf_counter(), time.process_time()
    counts = Counter()
    ports = Ports(case, counts)
    green0 = case.green(0.0, counts)
    exact = PhysicalAudit(case, green0, counts)
    modes, stages, max_rank = default_schedule(case)
    b0, b1 = stages[0], stages[-1]
    schedule = lambda tau: b0 * (b1 / b0) ** tau
    reg = lambda x: case.reg.evaluate(x)[:2]
    bounds = (np.full(case.n, case.lower), np.full(case.n, case.upper))

    mat = np.clip(np.zeros(case.n), case.lower, case.upper)
    JD, groups = receiver_modes(case, max_rank, counts, noise_cap=True)
    wd = 1.0 / np.maximum(np.sum(abs(case.Y) ** 2, axis=0), 1e-300)
    ws = 1.0 / np.maximum(np.sum(abs(case.B) ** 2, axis=0), 1e-300)

    total = len(modes) * per_stage
    J = JD.copy()
    best_phi = np.inf
    best_mat = mat.copy()
    best_res = np.inf
    best_step = 0

    def checkpoint(step_idx):
        nonlocal best_phi, best_mat, best_res, best_step
        Je, _ = exact.state(mat)
        pred = ports.apply(Je)
        r2 = norm2(pred - case.Y) / case.y2
        phi = 0.5 * r2 + reg(mat)[0]
        if phi < best_phi:
            best_phi = float(phi)
            best_mat = mat.copy()
            best_res = float(np.sqrt(r2))
            best_step = step_idx

    checkpoint(0)

    use_coeff = arm in ("hard_cie", "nie")
    sourcewise_pr = arm in ("hard_cie", "nie")
    if arm == "vl_03":
        alpha_stages = (0.3 / case.roi_L, 0.075 / case.roi_L, 0.0)
    elif arm == "vl_10":
        alpha_stages = (1.0 / case.roi_L, 0.25 / case.roi_L, 0.0)
    else:
        alpha_stages = (0.0, 0.0, 0.0)

    old_coefficients = None
    step = 0

    for s_idx, mf in enumerate(modes):
        if use_coeff:
            space = CoefficientSpace(case.shape, mf, groups, counts)
            A = np.zeros((len(space.frequencies), case.ns), dtype=complex)
            if old_coefficients is not None:
                for i, mode in enumerate(space.frequencies):
                    if tuple(mode) in old_coefficients:
                        A[i] = old_coefficients[tuple(mode)]
            J = JD + space.apply(A)
        else:
            space = SoftSpace(case.shape, mf, groups, counts)
            J = space.project(J)

        if arm in ("vl_03", "vl_10"):
            alpha_s = alpha_stages[s_idx]
            green = case.green(alpha_s, counts) if alpha_s > 0.0 else green0
        else:
            green = green0
        E = case.B + green.apply(J)

        old_grad = old_dir = None
        for inner in range(per_stage):
            tau = step / max(total - 1, 1)
            if arm in ("hard_cie", "soft_cie", "vl_03", "vl_10"):
                bj, bm = b0, stages[s_idx]
            elif arm == "nie":
                bj = bm = stages[s_idx]
            elif arm == "d2_cont":
                bj = bm = schedule(tau)
                alpha_t = (1.0 - tau) ** 2 / case.roi_L
                green = case.green(alpha_t, counts) if alpha_t > 0.0 else green0
                E = case.B + green.apply(J)
            else:
                raise ValueError(f"Unknown arm {arm}")

            D = ports.apply(J) - case.Y
            p = (bj / (1.0 + bj * mat))[:, None]
            state = J - mat[:, None] * E
            q = p * ((p * state) * ws)
            grad_full = ports.adjoint(D * wd) + q - green.adjoint(mat[:, None] * q)
            g = space.adjoint(grad_full) if use_coeff else space.project(grad_full)

            axis = 0 if sourcewise_pr else None
            direction = -g
            if old_grad is not None:
                pr = np.maximum(
                    0.0,
                    np.sum((g.conj() * (g - old_grad)).real, axis=axis)
                    / np.maximum(np.sum(abs(old_grad) ** 2, axis=axis), 1e-300),
                )
                direction = direction + old_dir * pr
                bad = np.sum((g.conj() * direction).real, axis=axis) >= 0.0
                if sourcewise_pr:
                    direction[:, bad] = -g[:, bad]
                elif bad:
                    direction = -g

            dJ = space.apply(direction) if use_coeff else direction
            dE = green.apply(dJ)
            dD = ports.apply(dJ)
            dstate = dJ - mat[:, None] * dE
            bb = wd * np.sum(abs(dD) ** 2, axis=0) + ws * np.sum(abs(p * dstate) ** 2, axis=0)
            if not sourcewise_pr:
                bb = np.sum(bb)
            gd = np.sum((g.conj() * direction).real, axis=axis)
            length = -gd / np.maximum(bb, 1e-300)

            J = J + length * dJ
            E = E + length * dE
            if use_coeff:
                step_change = length * direction
                if arm == "nie":
                    delta2 = float(np.mean(np.sum(abs(step_change) ** 2, axis=0) / np.maximum(np.sum(abs(A) ** 2, axis=0), 1e-300)))
                A = A + step_change
            old_grad, old_dir = g, direction

            updated, _ = _readout(J, E, mat, float(bm), ws, 1.0, bounds, reg,
                                  True, {"cache_material_value_gradient": True}, counts)
            mat = updated
            step += 1

            nie_gate = (arm == "nie" and inner >= 1 and delta2 < (1e-4 if s_idx == 0 else 1e-6))
            stage_end = (inner == per_stage - 1) or nie_gate
            if step % audit_stride == 0 or stage_end:
                checkpoint(step)
            if nie_gate:
                break

        if use_coeff:
            old_coefficients = {tuple(mode): A[i].copy() for i, mode in enumerate(space.frequencies)}

    return {
        "material": best_mat, "material_final": mat,
        "phi": best_phi, "train_res": best_res, "best_step": best_step,
        "CPU_s": time.process_time() - c0, "wall_s": time.perf_counter() - t0,
        "FFT_2D": total_transforms(counts), "LU": counts["LU"], "updates": step,
    }


def score_material(pred: np.ndarray, truth: np.ndarray, host: float = 0.0) -> dict:
    """Compute standard Chen-Xudong + Maxwell metrics: Total L2, Interior L2, Air/Bg L2, NRMSE, IoU."""
    diff = pred - truth
    t_norm = max(float(np.linalg.norm(truth)), 1e-12)
    rel_l2 = float(np.linalg.norm(diff) / t_norm)
    peak = float(np.max(truth))
    nrmse = float(np.sqrt(np.mean(diff ** 2)) / max(peak - host, 1e-12))

    # Interior vs background
    if host > 0.0:
        obj_mask = truth > (host + 0.5)  # R13/R14 enhanced material above host=0.1
        iou_thresh = 1.0
    else:
        obj_mask = truth > 0.1 * peak
        iou_thresh = 0.5 * peak
    bg_mask = ~obj_mask

    int_norm = max(float(np.linalg.norm(truth[obj_mask])), 1e-12) if np.any(obj_mask) else 1.0
    int_l2 = float(np.linalg.norm(diff[obj_mask]) / int_norm) if np.any(obj_mask) else np.nan
    bg_l2 = float(np.linalg.norm(diff[bg_mask]) / t_norm) if np.any(bg_mask) else np.nan

    p_bin = pred > iou_thresh
    t_bin = truth > iou_thresh
    inter = int(np.count_nonzero(p_bin & t_bin))
    union = int(np.count_nonzero(p_bin | t_bin))
    iou = float(inter / union) if union > 0 else 1.0
    return {"rel_l2": rel_l2, "int_l2": int_l2, "bg_l2": bg_l2, "nrmse": nrmse, "iou": iou}
