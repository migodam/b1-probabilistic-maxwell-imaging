"""Shared current-subspace mechanism experiment and original TE audit.

All runtime inputs are the public fit NPZs. Array order is [y,x,polarization,source].
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy import fft, linalg, optimize

from te_operator import TEOperator


ROOT = Path(__file__).resolve().parent
METHODS = ("e_nie_soft", "e_cie1_soft", "e_cie1_staged_soft", "d_pullback_soft",
           "d_flux_soft", "som", "csi", "dbim")
AUDIT_STEPS = (0, 6, 12, 18, 24, 30, 42, 54, 60, 72, 84, 90)
MAX_STEPS = AUDIT_STEPS[-1]
STAGE_STEPS = 30
WALL = 18.0
PRIORS = (1e-4, 1e-4)
SOFT_RIDGE = 0.05
STAGED_BETAS = {
    "e_nie_soft": (8., 2., 0.5),
    "e_cie1_staged_soft": (6., 1., 0.5),
}
BORN_OBJECTS = ("001", "005", "009", "013")
MODE_RADII = (3, 5, 8)


def norm2(z, axis=None):
    return np.sum(z.real ** 2 + z.imag ** 2, axis=axis)


def material_prior(m):
    smooth, tv = PRIORS
    grad = np.zeros_like(m)
    value = 0.
    for d, left, right in [
        (np.diff(m, axis=0), (slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        (np.diff(m, axis=1), (slice(None), slice(None, -1)), (slice(None), slice(1, None))),
    ]:
        if not d.size:
            continue
        s = np.sqrt(d ** 2 + 0.01 ** 2)
        value += (smooth * np.sum(d ** 2) + tv * np.sum(s - 0.01)) / d.size
        term = (2 * smooth * d + tv * d / s) / d.size
        grad[left] -= term
        grad[right] += term
    return value, grad


class Hodge:
    """Periodic forward differences and their Euclidean longitudinal projector."""

    def __init__(self, n):
        delta = np.exp(2j * np.pi * fft.fftfreq(n)) - 1
        dx, dy = np.meshgrid(delta, delta)
        gradient = np.stack((dx, dy), axis=-1)
        length = np.sqrt(np.sum(abs(gradient) ** 2, axis=-1, keepdims=True))
        self.unit = np.divide(gradient, length, where=length > 0,
                              out=np.zeros_like(gradient))[..., None]
        self.scale = 1.0 / (1.0 + (n * n - 1.0) / (2.0 * n * n))

    def longitudinal(self, z):
        spectrum = fft.fft2(z, axes=(0, 1), norm="ortho")
        potential = np.sum(self.unit.conj() * spectrum, axis=2, keepdims=True)
        return fft.ifft2(self.unit * potential, axes=(0, 1), norm="ortho")

    def metric(self, z):
        return self.scale * (z + self.longitudinal(z))


class CurrentSpace:
    def __init__(self, n, V, Jd, method):
        self.n, self.V, self.Jd, self.method = n, V, Jd, method
        frequency = np.rint(fft.fftfreq(n) * n).astype(int)
        kx, ky = np.meshgrid(frequency, frequency)
        r = np.maximum(abs(kx), abs(ky))
        self.r = r[:, :, None, None]
        self.shape = Jd.shape
        self.nr = V.shape[1] if method.endswith("_soft") else 0
        self.nf = n * n * 2

    def zeros(self):
        return np.zeros((self.nf + self.nr, self.shape[-1]), dtype=complex)

    def aperture(self, p):
        return self.V.conj().T @ p.reshape(self.nf, -1)

    def apply(self, z, stage):
        if self.method == "csi":
            return z.reshape(self.shape)
        raw = z[:self.nf].reshape(self.shape)
        if self.method != "som":
            raw = fft.ifft2(raw * (self.r <= MODE_RADII[stage]), axes=(0, 1), norm="ortho")
        visible = self.aperture(raw)
        if self.nr:
            visible = visible - z[self.nf:]
        return raw - (self.V @ visible).reshape(self.shape)

    def adjoint(self, p, stage):
        if self.method == "csi":
            return p.reshape(self.nf, -1)
        visible = self.aperture(p)
        residual = p - (self.V @ visible).reshape(self.shape)
        if self.method != "som":
            residual = fft.fft2(residual, axes=(0, 1), norm="ortho")
            residual *= self.r <= MODE_RADII[stage]
        flat = residual.reshape(self.nf, -1)
        return np.concatenate((flat, visible), axis=0) if self.nr else flat

    def ridge(self, a):
        return a[self.nf:] if self.nr else a[:0]


@dataclass
class Audit:
    score: float
    relative_residual: float
    state_residual: float
    prediction: np.ndarray


class Physics:
    """Serial per-case operation ledger. Dense LU assembles unchanged FFT G."""

    def __init__(self, info):
        self.n = int(info["n"])
        self.op = TEOperator(n=self.n, side=float(info["side"]), k=float(info["k"]))
        self.inc = self.op.incident(info["theta"])
        self.S = self.op.receivers(info["rx_xy"], info["rx_pol"])
        self.Y = np.asarray(info["obs"], dtype=complex)
        self.shape = self.inc.shape
        self.nf = int(np.prod(self.shape[:-1]))
        self.wd = 1 / np.maximum(norm2(self.Y, axis=0), 1e-300) / self.Y.shape[1]
        self.ws = 1 / np.maximum(norm2(self.inc, axis=(0, 1, 2)), 1e-300) / self.Y.shape[1]
        self.lo, self.hi = float(info["eps_min"]) - 1, float(info["eps_max"]) - 1
        self.counts = Counter()
        self.G = None
        self.cache = None

    def matrix(self):
        if self.G is None:
            G = np.empty((self.nf, self.nf), dtype=complex, order="F")
            for start in range(0, self.nf, 48):
                cols = np.arange(start, min(start + 48, self.nf))
                impulses = np.zeros((self.nf, len(cols)), dtype=complex)
                impulses[cols, np.arange(len(cols))] = 1
                result = self.op.apply(impulses.reshape(self.shape[:-1] + (-1,)))
                G[:, cols] = result.reshape(self.nf, -1)
            self.G = G
            self.counts["dense_green_build"] += 1
            self.counts["green_forward_rhs"] += self.nf
        return self.G

    def green(self, p):
        self.counts["green_forward_rhs"] += p.shape[-1]
        return self.op.apply(p)

    def green_adjoint(self, p):
        self.counts["green_adjoint_rhs"] += p.shape[-1]
        return self.op.adjoint(p)

    def receiver(self, p):
        self.counts["receiver_forward_rhs"] += p.shape[-1]
        return self.S @ p.reshape(self.nf, -1)

    def receiver_adjoint(self, y):
        self.counts["receiver_adjoint_rhs"] += y.shape[-1]
        return (self.S.conj().T @ y).reshape(self.shape)

    def source_state(self, m, keep_factors=False):
        contrast = np.repeat(m.ravel(), 2)
        rhs = self.inc.reshape(self.nf, -1)
        if self.cache is not None and np.array_equal(self.cache[0], m):
            if not keep_factors or self.cache[-1] is not None:
                self.counts["physical_cache_hits"] += 1
                return self.cache[1:]
        G = self.matrix()
        system = np.array(-contrast[:, None] * G, order="F")
        system.flat[::self.nf + 1] += 1
        factors = linalg.lu_factor(system, overwrite_a=True, check_finite=False)
        self.counts["physical_lu"] += 1
        flat = linalg.lu_solve(factors, contrast[:, None] * rhs, check_finite=False)
        self.counts["physical_forward_rhs"] += rhs.shape[1]
        P = flat.reshape(self.shape)
        E = self.inc + self.green(P)
        pred = self.receiver(P)
        mismatch = float(np.linalg.norm(P - m[..., None, None] * E) /
                         max(np.linalg.norm(P), np.linalg.norm(self.inc), 1e-300))
        if not np.isfinite(mismatch) or mismatch > 1e-8:
            raise FloatingPointError(f"Original TE physical solve residual {mismatch}")
        self.cache = (m.copy(), E, pred, mismatch, factors if keep_factors else None)
        return self.cache[1:]

    def audit(self, m):
        if not np.all(np.isfinite(m)) or np.min(m) < self.lo or np.max(m) > self.hi:
            raise ValueError("Material outside common box")
        _, pred, mismatch, _ = self.source_state(m, keep_factors=True)
        delta = pred - self.Y
        value = 0.5 * np.sum(self.wd * norm2(delta, axis=0)) + material_prior(m)[0]
        relative = np.linalg.norm(delta) / max(np.linalg.norm(self.Y), 1e-300)
        self.counts["physical_audits"] += 1
        return Audit(float(value), float(relative), mismatch, pred)


class JointSolver:
    def __init__(self, physics, method, noise):
        self.p, self.method = physics, method
        U, values, Vh = linalg.svd(physics.S, full_matrices=False, check_finite=False)
        physics.counts["receiver_svd"] += 1
        self.rank = max(1, int(np.count_nonzero(values >= noise * 0.5 * values[0])))
        self.V = Vh[:self.rank, :].conj().T
        self.Jd = (self.V @ ((U[:, :self.rank].conj().T @ physics.Y) /
                             values[:self.rank, None])).reshape(physics.shape)
        self.space = CurrentSpace(physics.n, self.V, self.Jd, method)
        self.z = self.space.zeros()
        self.current = self.Jd.copy()
        self.field = physics.inc + physics.green(self.current)
        self.hodge = Hodge(physics.n) if method == "d_flux_soft" else None
        self.og = self.od = self.prev_stage = None

    def residual(self, m, beta, J, E):
        if self.method in ("d_pullback_soft", "d_flux_soft"):
            q = m / (1. + m)
            return J - q * (E + J)
        factor = 1. if beta is None else beta / (1. + beta * m)
        return factor * (J - m * E)

    def metric(self, z):
        if self.hodge is None:
            return z
        self.p.counts["hodge_projector"] += 1
        return self.hodge.metric(z)

    def state_mat(self, candidate, beta, J, E):
        m = candidate.reshape(self.p.n, self.p.n)
        m4 = m[..., None, None]
        state = self.residual(m4, beta, J, E)
        dual = self.metric(state) * self.p.ws
        if self.method in ("d_pullback_soft", "d_flux_soft"):
            dr = -(E + J) / (1. + m4) ** 2
        elif beta is None:
            dr = -E
        else:
            dr = -beta * (E + beta * J) / (1. + beta * m4) ** 2
        prior, dprior = material_prior(m)
        val = 0.5 * np.vdot(state, dual).real + prior
        grad = np.sum(np.real(dual.conj() * dr), axis=(2, 3)) + dprior
        self.p.counts["material_objective"] += 1
        return val, grad.ravel()

    def step(self, m, iteration):
        p, a = self.p, self.space
        stage = min((iteration - 1) // STAGE_STEPS, 2)
        beta = STAGED_BETAS.get(self.method, (1., 1., 1.))[stage] if self.method.endswith("_soft") else None
        if stage != self.prev_stage:
            self.og = self.od = None
            self.prev_stage = stage
        m4 = m[..., None, None]
        scale = 1. if beta is None else beta / (1. + beta * m4)
        J, E = self.current, self.field
        raw = p.receiver(J) - p.Y
        r = self.residual(m4, beta, J, E)
        dual = scale * self.metric(r) * p.ws
        g = a.adjoint(p.receiver_adjoint(raw * p.wd) + dual -
                      p.green_adjoint(m4 * dual), stage)
        if a.nr:
            g[a.nf:] += SOFT_RIDGE * p.ws * self.z[a.nf:]
        direction = -g
        if self.og is not None:
            pr = np.maximum(0., np.sum(np.real(g.conj() * (g - self.og)), axis=0) /
                            np.maximum(norm2(self.og, axis=0), 1e-300))
            direction = direction + self.od * pr
            bad = np.sum(np.real(g.conj() * direction), axis=0) >= 0.
            direction[:, bad] = -g[:, bad]
        dJ = a.apply(direction, stage)
        dE = p.green(dJ)
        dY = p.receiver(dJ)
        dr = scale * (dJ - m4 * dE)
        state_curve = np.sum(np.real(dr.conj() * self.metric(dr)), axis=(0, 1, 2))
        den = (p.wd * norm2(dY, axis=0) + p.ws * state_curve +
               SOFT_RIDGE * p.ws * norm2(a.ridge(direction), axis=0))
        num = -np.sum(np.real(g.conj() * direction), axis=0)
        alpha = np.divide(num, den, where=den > 1e-300, out=np.zeros_like(num))
        self.og, self.od = g, direction
        self.z += direction * alpha
        self.current = J + dJ * alpha
        self.field = E + dE * alpha
        cauchy = optimize.minimize(
            self.state_mat, m.ravel(), args=(beta, self.current, self.field),
            method="L-BFGS-B", jac=True, bounds=[(p.lo, p.hi)] * m.size,
            options={"maxiter": 4, "maxls": 12, "gtol": 1e-10, "ftol": 1e-12},
        )
        out = np.clip(cauchy.x.reshape(m.shape), p.lo, p.hi)
        # Evaluate both independently to catch sign and beta-transport errors.
        diag = {}
        if self.method.endswith("_soft"):
            x = out[..., None, None]
            electric = (self.current - x * self.field) / (1. + x)
            displacement = self.current - x / (1. + x) * (self.field + self.current)
            diag["pullback_rel"] = float(np.linalg.norm(electric - displacement) /
                                         max(np.linalg.norm(electric), 1e-300))
        return out, dict(stage=stage, beta=beta, Fourier_radius=MODE_RADII[stage],
                         material_iterations=int(cauchy.nit),
                         material_objective=float(cauchy.fun),
                         material_status=int(cauchy.status), **diag)


class DBIM:
    def __init__(self, physics):
        self.p = physics

    def step(self, m, iteration):
        p = self.p
        E, y, _, factors = p.source_state(m, keep_factors=True)
        # Linearized distorted model: R (I−χ G)^−1 diag(E) δχ.
        receiver = linalg.lu_solve(factors, p.S.conj().T, trans=2, check_finite=False).conj().T
        p.counts["distorted_adjoint_rhs"] += p.S.shape[0]
        rx = receiver.reshape(receiver.shape[0], m.size, 2)
        field = E.reshape(m.size, 2, E.shape[-1])
        J = np.einsum("rpc,pcs->rsp", rx, field, optimize=True)
        weights = np.sqrt(p.wd)[None, :]
        weighted = (J * weights[..., None]).reshape(-1, m.size)
        flat = np.concatenate((weighted.real, weighted.imag), axis=0)
        dy = ((y - p.Y) * weights).ravel()
        target = np.concatenate((dy.real, dy.imag))
        scale = 1e-3 * np.mean(np.sum(flat ** 2, axis=0))

        def reduced(candidate):
            dm = candidate - m.ravel()
            residual = target + flat @ dm
            val, grad = material_prior(candidate.reshape(m.shape))
            val += .5 * (np.dot(residual, residual) + scale * np.dot(dm, dm))
            grad = grad.ravel() + flat.T @ residual + scale * dm
            p.counts["distorted_material_objective"] += 1
            return val, grad

        out = optimize.minimize(reduced, m.ravel(), method="L-BFGS-B", jac=True,
                                bounds=[(p.lo, p.hi)] * m.size,
                                options={"maxiter": 4, "maxls": 12,
                                         "gtol": 1e-10, "ftol": 1e-12})
        return np.clip(out.x.reshape(m.shape), p.lo, p.hi), dict(
            material_iterations=int(out.nit), material_objective=float(out.fun),
            material_status=int(out.status), distortion_damping=float(scale))


def initial_material(p, style):
    if style == "constant":
        return np.full((p.n, p.n), np.clip(0.35, p.lo, p.hi))
    # Direct regularized Born least squares, using only the fit measurements.
    rx = p.S.reshape(p.S.shape[0], p.n * p.n, 2)
    field = p.inc.reshape(p.n * p.n, 2, p.inc.shape[-1])
    J = np.einsum("rpc,pcs->rsp", rx, field, optimize=True)
    weights = np.sqrt(p.wd)[None, :]
    weighted = (J * weights[..., None]).reshape(-1, p.n * p.n)
    flat = np.concatenate((weighted.real, weighted.imag), axis=0)
    y = (p.Y * weights).ravel()
    target = np.concatenate((y.real, y.imag))
    scale = 0.1 * np.mean(np.sum(flat ** 2, axis=0))

    def objective(x):
        r = flat @ x - target
        return .5 * (np.dot(r, r) + scale * np.dot(x, x)), flat.T @ r + scale * x

    start = np.zeros(p.n * p.n)
    fit = optimize.minimize(objective, start, method="L-BFGS-B", jac=True,
                            bounds=[(p.lo, p.hi)] * start.size,
                            options={"maxiter": 12, "maxls": 15})
    return np.clip(fit.x.reshape(p.n, p.n), p.lo, p.hi)


def result_path(base, obs_id, method, init):
    return base / obs_id / method / init


def text_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(path, method, init, output, wall):
    path = Path(path)
    output = Path(output)
    origin, cpu0 = time.perf_counter(), time.process_time()
    with np.load(path, allow_pickle=False) as record:
        info = {key: record[key] for key in (
            "n", "side", "k", "theta", "rx_xy", "rx_pol", "obs", "eps_min",
            "eps_max", "case_id", "noise_level")}
    case = str(info["case_id"])
    obs_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    out = result_path(output, case, method, init)
    if (out / "receipt.json").is_file() and (out / "snapshots.npz").is_file():
        receipt = json.loads((out / "receipt.json").read_text())
        if (receipt["wall_budget_seconds"] != wall or receipt["iteration_budget"] != MAX_STEPS
                or receipt["observation_sha256"] != obs_hash):
            raise ValueError(f"Output already contains another budget or input revision: {out}")
        return receipt
    noise = float(info["noise_level"])
    p = Physics(info)
    mat = initial_material(p, init)
    snapshots, iteration_rows = [], []
    fits, mats = [], []
    best = None

    def audit(iteration):
        nonlocal best
        initiated = time.perf_counter() - origin
        check = p.audit(mat)
        finished = time.perf_counter() - origin
        row = dict(step=iteration, started_wall=initiated, ended_wall=finished,
                   ended_cpu=time.process_time() - cpu0, physical_score=check.score,
                   fit_relative_residual=check.relative_residual,
                   state_relative_residual=check.state_residual,
                   within_wall_budget=finished <= wall)
        snapshots.append(row)
        mats.append(mat.copy())
        fits.append(check.prediction.copy())
        if row["within_wall_budget"] and (best is None or
                row["physical_score"] < snapshots[best]["physical_score"]):
            best = len(snapshots) - 1

    audit(0)
    solver = DBIM(p) if method == "dbim" else JointSolver(p, method, noise)
    status = "iteration_budget"
    for step in range(1, MAX_STEPS + 1):
        if time.perf_counter() - origin >= wall:
            status = "wall_budget"
            break
        mat, detail = solver.step(mat, step)
        iteration_rows.append(dict(step=step, ended_wall=time.perf_counter() - origin,
                                   ended_cpu=time.process_time() - cpu0, **detail))
        if step in AUDIT_STEPS and time.perf_counter() - origin < wall:
            audit(step)
    if time.perf_counter() - origin >= wall:
        status = "wall_budget"
    raw_step = len(iteration_rows)
    raw_audit_index = len(snapshots) - 1 if snapshots[-1]["step"] == raw_step else None
    raw_score_known = raw_audit_index is not None
    out.mkdir(parents=True, exist_ok=True)
    diagnostic = {} if method == "dbim" else {"receiver_rank": solver.rank}
    receipt = dict(obs_id=case, observation_file=path.name,
                   observation_sha256=obs_hash,
                   method=method, init=init, status=status, steps_completed=raw_step,
                   shared_candidate_rule="min 0.5 source-mean normalized fit SSE + shared material prior among completed in-budget original-TE audits, earliest tie",
                   wall_budget_seconds=wall, iteration_budget=MAX_STEPS,
                   end_to_end_wall=time.perf_counter() - origin,
                   end_to_end_cpu=time.process_time() - cpu0,
                   raw_step=raw_step, raw_audit_index=raw_audit_index,
                   selected_index=best, selected_step=None if best is None else snapshots[best]["step"],
                   counts=dict(p.counts), audits=snapshots, **diagnostic)
    arrays = dict(step=np.array([x["step"] for x in snapshots]), chi=np.stack(mats),
                  pred_fit=np.stack(fits), raw_chi=mat,
                  selected_chi=np.full(mat.shape, np.nan) if best is None else mats[best])
    if raw_score_known:
        arrays["raw_pred_fit"] = fits[raw_audit_index]
    if best is not None:
        arrays["selected_pred_fit"] = fits[best]
    # Finish arrays and trace before publishing the completion marker.
    np.savez_compressed(out / "snapshots.npz", **arrays)
    (out / "iterations.jsonl").write_text("".join(json.dumps(x, allow_nan=False) + "\n"
                                                 for x in iteration_rows))
    text_json(out / "receipt.json", receipt)
    return receipt


def _job(args):
    path, method, init, output, _ = args
    try:
        result = run(*args)
    except Exception:
        out = result_path(output, path.stem, method, init)
        out.mkdir(parents=True, exist_ok=True)
        (out / "failure.txt").write_text(traceback.format_exc())
        return path.stem, method, "failed", str(out / "failure.txt")
    out = result_path(output, result["obs_id"], method, init)
    (out / "failure.txt").unlink(missing_ok=True)
    return result["obs_id"], result["method"], result["status"], result["end_to_end_wall"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", nargs="+", type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--init", choices=("constant", "born"), default="constant")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "online")
    parser.add_argument("--wall", type=float, default=WALL)
    parser.add_argument("--jobs", type=int, default=1)
    ns = parser.parse_args()
    paths = ns.fit or sorted((ROOT / "data" / "train").glob("*.npz"))
    if ns.fit is None and ns.init == "born":
        paths = [path for path in paths if path.name.split("__")[0] in
                 {f"dfi26-{oid}" for oid in BORN_OBJECTS} and path.name.endswith("__n10.npz")]
    if not paths:
        parser.error("No public fit inputs")
    todo = [(path, method, ns.init, ns.output, ns.wall)
            for path in paths for method in ns.methods]
    def consume(rows):
        failed = False
        for row in rows:
            print(*row, flush=True)
            failed |= row[2] == "failed"
        return failed

    if ns.jobs == 1:
        failed = consume(map(_job, todo))
    else:
        with ProcessPoolExecutor(ns.jobs) as pool:
            failed = consume(pool.map(_job, todo))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
