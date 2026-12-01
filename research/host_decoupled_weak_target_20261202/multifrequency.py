"""Blind paired Debye inversions on the archived closed-shell acquisition."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dsyrk
from scipy.ndimage import binary_dilation, gaussian_filter, generate_binary_structure, label
from threadpoolctl import threadpool_limits

from online import Settings, make_host_basis, real_whiten, squared_norm


HERE = Path(__file__).resolve().parent
LD_SOURCE = HERE.parent / "multifrequency_loss_dispersion_20261202"
sys.path.insert(0, str(LD_SOURCE))
from design import FREQ, IMAGE_SHAPE, ImageBasis, SCALE_X, UPPER_X, make_waves, material_columns
from invert import reg_matrix
from roi_wave import WindowWave


METHODS = ("joint_debye", "identity_debye", "projected_debye", "projected_free_host")
SETTINGS = Settings()
WARM = 3
COST = ("calls", "factors", "forward_rhs", "transpose_rhs")
ATTRS = ("rank", "projected_df", "weak_operator_retention", "host_operator_retention",
         "direction_retention", "direction_signed_z", "gain_ratio", "alpha", "host_fraction",
         "projected_loss_change", "cauchy")


def select_host(low_frequency):
    grid = gaussian_filter(low_frequency.reshape(IMAGE_SHAPE), SETTINGS.host_smooth, mode="nearest")
    threshold = max(SETTINGS.host_threshold,
                    SETTINGS.host_relative_threshold * np.percentile(grid, SETTINGS.host_percentile))
    ids, count = label(grid >= threshold, structure=generate_binary_structure(2, 2))
    sizes = np.bincount(ids.ravel(), minlength=count + 1)
    sizes[0] = 0
    host = binary_dilation(sizes[ids] >= SETTINGS.host_min_component,
                           structure=generate_binary_structure(2, 1)).ravel()
    fraction = float(host.mean())
    return host, SETTINGS.host_min_fraction <= fraction <= SETTINGS.host_max_fraction


def projector(matrix, cutoff=1.0):
    return make_host_basis(matrix, "hard", rtol=0, atol=cutoff, host_damping=0)


class BandwiseProjector:
    def __init__(self, blocks):
        self.blocks = blocks
        self.rank = sum(block.rank for block in blocks)
        self.noise_trace = sum(block.noise_trace for block in blocks)

    def apply(self, value):
        return np.concatenate([block.apply(part) for block, part in
                               zip(self.blocks, np.split(value, len(self.blocks)), strict=True)])


class SpectrumProblem:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.y = data["Y"]
            self.sigma = float(data["noise_sigma"])
            self.amplitude = float(data["amplitude"])
            self.rx, self.tx = data["train_rx"], data["train_tx"]
            np.testing.assert_array_equal(data["frequencies_ghz"], FREQ)
        start = process_time()
        full = make_waves()
        self.basis = ImageBasis(full[0])
        self.waves = [WindowWave(wave, self.basis.ids) for wave in full]
        self.setup_cpu = process_time() - start
        self.coef = self.basis.ncoef
        self.spectra = np.asarray([material_columns(f, "debye") for f in FREQ])
        real_spectra = np.column_stack((self.spectra.real, self.spectra.imag))
        real_spectra = real_spectra.reshape(len(FREQ), 2, 3).reshape(-1, 3)
        spectrum_q = np.linalg.qr(real_spectra)[0].reshape(len(FREQ), 2, 3)
        self.orthogonal_spectra = spectrum_q[:, 0] + 1j * spectrum_q[:, 1]
        self.upper = np.repeat(UPPER_X["debye"] / SCALE_X["debye"], self.coef)
        self.reg = reg_matrix(3) * (2 * float(np.vdot(self.y, self.y).real) / self.sigma**2)
        self.cost = np.zeros(len(COST), dtype=int)

    def q(self, coeff):
        return self.spectra @ coeff.reshape(3, self.coef)

    def realify(self, value):
        return real_whiten(value, self.sigma)

    def evaluate(self, coeff, linear=False):
        pred, tangent = [], []
        for wave, contrast in zip(self.waves, self.q(coeff), strict=True):
            q = self.basis.to_nodes(contrast)
            nonzero = bool(np.any(q))
            self.cost += (1, nonzero or (linear and wave._background_lu is None),
                          len(self.tx) * nonzero, len(self.rx) * linear)
            ports, _, jac = wave.solve(q, source_indices=self.tx, receiver_indices=self.rx,
                                        derivative_indices=self.basis.ids if linear else None)
            pred.append(self.amplitude * ports)
            if linear:
                tangent.append(self.amplitude * self.basis.to_tangent(jac))
        residual = np.concatenate([self.realify(block.ravel()) for block in np.asarray(pred) - self.y])
        return residual, tuple(tangent)

    def real_tangent(self, blocks, spectrum):
        return np.asfortranarray(np.concatenate([self.realify(np.hstack([v * a for v in s]))
                                                 for a, s in zip(blocks, spectrum, strict=True)]))

    def host_matrix(self, blocks, host):
        return SETTINGS.host_mode_amplitude * self.real_tangent(
            tuple(a[:, host] for a in blocks), self.orthogonal_spectra,
        )

    def free_basis(self, blocks, host, cutoff=1):
        return BandwiseProjector(tuple(projector(
            SETTINGS.host_mode_amplitude * self.realify(np.hstack((a[:, host], 1j * a[:, host]))), cutoff,
        ) for a in blocks))

    def loss(self, coeff, residual):
        return .5 * (squared_norm(residual) + float(coeff @ (self.reg @ coeff)))

    def physical_limit(self, local, indices, limit):
        delta = np.zeros(len(self.upper))
        delta[indices] = local
        return max(1, float(np.max(abs(self.q(delta)))) / limit)


def compute_step(problem, x, residual, A, fit_A, fit_r, allow, weak):
    cap = SETTINGS.weak_limit if weak else SETTINGS.host_limit
    local_reg = problem.reg[np.ix_(allow, allow)]
    reg_grad = (problem.reg @ x)[allow]
    grad = fit_A.T @ fit_r + reg_grad
    normal = dsyrk(1, fit_A, trans=1, lower=1) + local_reg
    damping = SETTINGS.damping_relative * np.max(np.einsum("ij,ij->j", A, A))
    normal.flat[::len(normal) + 1] += damping
    raw = cho_solve(cho_factor(normal, lower=True, overwrite_a=True, check_finite=False),
                    -grad, check_finite=False)
    bounded = np.clip(x[allow] + raw / problem.physical_limit(raw, allow, cap), 0, problem.upper[allow]) - x[allow]
    fallback = float(grad @ bounded) >= 0
    if fallback:
        bounded = np.clip(x[allow] - grad / problem.physical_limit(-grad, allow, cap),
                          0, problem.upper[allow]) - x[allow]
        denom = squared_norm(fit_A @ bounded) + damping * squared_norm(bounded) + bounded @ local_reg @ bounded
        bounded *= np.clip(-(grad @ bounded) / denom, 0, 1) if denom else 0
    delta = np.zeros_like(x)
    delta[allow] = bounded
    return delta, fallback


def fit(problem, method, solve_cap, steps):
    x = np.zeros_like(problem.upper)
    initial = np.concatenate([problem.realify(-band.ravel()) for band in problem.y])
    eye = projector(np.empty((initial.size, 0)))
    records = dict(coefficients=[x.copy()], residual=[initial], paid=[problem.cost.copy()],
                   cpu_seconds=[0.], wall_seconds=[0.], phase=[], reason=[], host_masks=[],
                   proposals=[], actual=[], diagnostics=[])
    stop = "step_cap"
    start_cpu, start_wall = process_time(), perf_counter()
    cached = None
    for step in range(1, steps + 1):
        before = x
        r = records["residual"][-1]
        max_calls = len(FREQ) * solve_cap
        if problem.cost[0] + len(FREQ) * (2 if cached is None else 1) > max_calls:
            stop = "frequency_solve_cap"
            break
        if cached is None:
            r, blocks = problem.evaluate(x, linear=True)
            A = problem.real_tangent(blocks, problem.spectra)
            cached = r, blocks, A
        else:
            r, blocks, A = cached
        host, valid = select_host(problem.q(x)[0].real)
        active = valid and step > WARM and method != "joint_debye"
        weak = active and (step-WARM) % 2 == 1
        phase = "weak" if weak else "host" if active else "joint"
        allowed = np.tile(~host if weak else host if active else np.ones_like(host), 3)
        data_matrix = np.asfortranarray(A[:, allowed])
        host_tangent = problem.host_matrix(blocks, host) if weak else np.empty((len(r), 0))
        P = (projector(host_tangent) if weak and method == "projected_debye" else
             problem.free_basis(blocks, host) if weak and method == "projected_free_host" else eye)
        fitted = P.apply(data_matrix)
        rp = P.apply(r)
        retention = np.linalg.norm(fitted) / max(np.linalg.norm(data_matrix), np.finfo(float).tiny)
        host_retention = np.linalg.norm(P.apply(host_tangent)) / max(np.linalg.norm(host_tangent), 1e-250)
        values = dict(rank=P.rank, projected_df=P.noise_trace, weak_operator_retention=retention,
                      host_operator_retention=host_retention, host_fraction=float(host.mean()))
        delta = np.zeros_like(x)
        reason = "line_search_rejected"
        if weak and squared_norm(r) <= SETTINGS.noise_ratio_gate * len(r):
            reason = "low_training_discrepancy"
        elif weak and P.rank > SETTINGS.max_removed_fraction * len(r):
            reason = "excess_removed_modes"
        elif weak and retention < SETTINGS.minimum_weak_retention:
            reason = "low_weak_retention"
        else:
            delta, fallback = compute_step(problem, x, r, A, fitted, rp, allowed, weak)
            tangent = A @ delta
            tangent_p = P.apply(tangent)
            tangent_norm, projected_norm = np.linalg.norm(tangent), np.linalg.norm(tangent_p)
            z = -float(tangent_p @ rp) / projected_norm if projected_norm else 0.0
            values.update(direction_retention=projected_norm / tangent_norm if tangent_norm else 0,
                          direction_signed_z=z, cauchy=int(fallback))
            slope = float(tangent @ r + delta @ (problem.reg @ x))
            curvature = squared_norm(tangent) + float(delta @ (problem.reg @ delta))
            if weak and z < SETTINGS.minimum_template_z:
                reason = "weak_template_below_floor"
            elif slope >= 0:
                reason = "not_original_descent"
            else:
                start_loss = problem.loss(x, r)
                for alpha in SETTINGS.trial_alphas:
                    if problem.cost[0] + len(FREQ) > max_calls:
                        break
                    predicted = -alpha * slope - .5 * alpha**2 * curvature
                    if predicted <= 0:
                        continue
                    candidate = np.clip(x + alpha*delta, 0, problem.upper)
                    rt, _ = problem.evaluate(candidate)
                    gain = start_loss - problem.loss(candidate, rt)
                    if gain >= max(-SETTINGS.armijo * alpha * slope, SETTINGS.minimum_gain_ratio * predicted):
                        values.update(alpha=alpha, gain_ratio=gain / predicted,
                                      projected_loss_change=.5 * (squared_norm(rp) - squared_norm(P.apply(rt))))
                        reason = "accepted"
                        x, r, cached = candidate, rt, None
                        break
        records["phase"].append(phase)
        records["reason"].append(reason)
        records["coefficients"].append(x.copy())
        records["host_masks"].append(host)
        records["proposals"].append(delta)
        records["actual"].append(x - before)
        records["residual"].append(r)
        records["diagnostics"].append([values.get(key, np.nan) for key in ATTRS])
        records["paid"].append(problem.cost.copy())
        records["cpu_seconds"].append(process_time() - start_cpu)
        records["wall_seconds"].append(perf_counter() - start_wall)
    outputs = {key: np.asarray(value) for key, value in records.items()}
    np.testing.assert_array_equal(np.diff(outputs["coefficients"], axis=0), outputs["actual"])
    outputs.update(diagnostic_columns=ATTRS, cost_columns=COST, run_metadata=json.dumps(dict(
        method=method, n_attempts=len(outputs["phase"]), warm_steps=WARM, stop=stop, solve_cap=solve_cap,
        setup_cpu_seconds=problem.setup_cpu, setup_factors=len(FREQ),
    )))
    return outputs


def launch(job):
    path, out, method, cap, steps = job
    with threadpool_limits(limits=1):
        run = fit(SpectrumProblem(path), method, cap, steps)
    out.mkdir(exist_ok=True, parents=True)
    target = out / f"{path.stem}__{method}.npz"
    staging = target.with_suffix(".partial.npz")
    np.savez_compressed(staging, **run)
    staging.replace(target)
    return target.name, run["paid"][-1].tolist(), round(float(run["cpu_seconds"][-1]), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--calls-per-frequency", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    jobs = [(p, args.out, m, args.calls_per_frequency, args.steps) for p in args.public for m in args.methods
            if not (args.out / f"{p.stem}__{m}.npz").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for item in executor.map(launch, jobs):
            print(*item, flush=True)


if __name__ == "__main__":
    main()
