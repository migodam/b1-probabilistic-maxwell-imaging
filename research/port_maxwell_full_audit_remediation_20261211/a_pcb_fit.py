"""Fit each 4p material endpoint using only the cold five states and target OFF."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter, process_time
import json

import a_pcb_acquire as acq
from calibration import Chart, embedded, fit_chart
from bench import get_ideal
from network import load_transfer, upper, z_to_s
from touchstone_io import sym
import numpy as np
from scipy.optimize import minimize

FIT_PATH = acq.WORK / "fit"
TRI = np.triu_indices(acq.P)
METHODS = ("coupon", "workpoint")


def calibrate(standards, raw, sigma):
    banks = np.broadcast_to(standards, (acq.K, len(acq.old.STATES), acq.P, acq.P))
    ideal = get_ideal(banks)
    cov = np.eye(5 * acq.P * (acq.P + 1)) * (sigma**2 / 2.)
    pairs = [fit_chart(matrix, wave, seed, covariance=cov)
             for matrix, wave, seed in zip(banks, raw, ideal, strict=True)]
    chart = Chart(*(np.stack([getattr(c, key) for c, _ in pairs]) for key in ("a", "k", "q")))
    return chart, [audit for _, audit in pairs]


class Projector:
    def __init__(self, geometry, board, chart, sigma):
        self.board = board
        self.chart = chart
        self.sigma = sigma
        self.active = geometry["active"]
        self.gamma = geometry["gamma"]
        self.y_cold = embedded(board, geometry["u_blank"])
        self.eye = np.eye(acq.P)

    def forward(self, impedance, pullback=False):
        s, _ = z_to_s(impedance)
        f = load_transfer(s, self.active, self.gamma)
        active_wave = s[self.active] @ f
        e = np.linalg.solve(self.eye + active_wave.conj(), np.broadcast_to(self.eye, active_wave.shape))
        u_q = sym(2 * e - self.eye)
        pp, pq = self.board[:acq.P, :acq.P], self.board[:acq.P, acq.P:]
        qp, qq = self.board[acq.P:, :acq.P], self.board[acq.P:, acq.P:]
        q_solve = np.linalg.solve(qq + u_q, np.broadcast_to(qp, u_q.shape))
        y = sym(pp - pq @ q_solve)
        lft_solve = np.linalg.solve(self.chart.q + y - self.y_cold, self.chart.k.swapaxes(-2, -1))
        predicted = sym(self.chart.a + self.chart.k @ lft_solve)
        if not pullback:
            return predicted, u_q
        z_left = np.linalg.solve(np.eye(len(s)) + impedance, np.eye(len(s)))
        to_z = lft_solve.swapaxes(-1, -2) @ q_solve.swapaxes(-1, -2) @ e @ f.conj().swapaxes(-1, -2) @ z_left.conj()
        return predicted, u_q, to_z

    def exterior(self, u, standard, extras):
        matrices = np.broadcast_to(standard, (acq.K, len(acq.old.STATES), acq.P, acq.P))
        a, k, q = self.chart.a, self.chart.k, self.chart.q
        predicts = []
        for state, extra in zip(acq.HOLD_STATES, extras, strict=True):
            difference = embedded(self.board, u + extra) - self.y_cold + matrices[:, state]
            predicts.append(sym(a + k @ np.linalg.solve(q + difference, k.swapaxes(-2, -1))))
        return np.stack(predicts, axis=1)


class Objective:
    def __init__(self, fixture, projector, data, field_tolerance=2e-8):
        self.fixture = fixture
        self.projector = projector
        self.data = upper(data)
        self.shape = fixture.shape
        self.weight = 2. / projector.sigma**2
        self.amplitude = (6. / fixture.n)**3 / acq.FIT["amplitude"]**2
        self.smooth = (6. / fixture.n) / acq.FIT["smooth"]**2
        self.previous_field = None
        self.field_tolerance = field_tolerance
        self.trace = []

    def penalty(self, x):
        cost = .5 * self.amplitude * (x @ x)
        gradient = self.amplitude * x
        for axis in range(3):
            grid = np.moveaxis(x.reshape(self.shape), axis, 0)
            direction = np.moveaxis(gradient.reshape(self.shape), axis, 0)
            diff = np.diff(grid, axis=0)
            cost += .5 * self.smooth * np.sum(diff**2)
            direction[1:] += self.smooth * diff
            direction[:-1] -= self.smooth * diff
        return float(cost), gradient

    def evaluate(self, x):
        field = self.fixture.field(x, self.previous_field, tolerance=self.field_tolerance)
        self.previous_field = field
        z = self.fixture.impedance(x, field)
        pred, u_q, to_z = self.projector.forward(z, pullback=True)
        r = upper(pred) - self.data
        weighted = np.sqrt(self.weight)*np.r_[r.real.ravel(), r.imag.ravel()]
        prior_cost, _ = self.penalty(x)
        wave_cost = .5 * (weighted @ weighted)
        cost = wave_cost + prior_cost
        self.trace.append((float(cost), float(wave_cost), self.fixture.last_iteration, self.fixture.last_residual))
        return float(cost), weighted, field, to_z, x.copy(), pred, u_q

    def tangent(self, field, to_z):
        p = acq.P
        n = self.fixture.ports
        m = np.prod(self.shape)
        dz = self.fixture.jacobian(field).conj()
        left = (to_z.reshape(-1, n) @ dz.reshape(n, -1)).reshape(acq.K, p, n, m)
        through = 4 * (left.transpose(0, 3, 1, 2) @ to_z[:, None].swapaxes(-1, -2)).transpose(0, 2, 3, 1)
        flat = through[..., *TRI, :].reshape(-1, m)
        return np.sqrt(self.weight)*np.ascontiguousarray(np.concatenate((flat.real, flat.imag)))

    def minimize(self, initial, bounds):
        settings = acq.FIT
        best = self.evaluate(initial)
        proposal = best
        accepted, inner_calls = 0, 0
        while len(self.trace) < settings["max_calls"]:
            cost, r, field, to_z, x, _, _ = best
            jac = self.tangent(field, to_z)

            def local(next_x):
                linear = r + jac @ (next_x - x)
                prior, grad = self.penalty(next_x)
                return .5 * (linear @ linear) + prior, jac.T @ linear + grad

            fit = minimize(local, x, method="L-BFGS-B", jac=True, bounds=bounds,
                           options=dict(maxiter=settings["linearized_max_calls"], maxfun=settings["linearized_max_calls"],
                                        ftol=settings["ftol"], gtol=settings["gtol"]))
            inner_calls += fit.nfev
            if np.linalg.norm(fit.x-x, np.inf) < 1e-5:
                return best, "GAUSS_NEWTON_UPDATE_SMALL", True, accepted, inner_calls
            step = 1.
            while len(self.trace) < settings["max_calls"]:
                proposal = self.evaluate(x + step*(fit.x-x))
                if proposal[0] < cost:
                    best = proposal
                    accepted += 1
                    if (cost-best[0])/max(cost, 1.) <= 1e-6:
                        return best, "GAUSS_NEWTON_PHYSICAL_DECREASE_SMALL", True, accepted, inner_calls
                    break
                step *= .5
        return best, "FIXED_FULL_WAVE_EVALUATION_CAP", False, accepted, inner_calls


def init():
    global GEOMETRY, WAVES, FIXTURE
    GEOMETRY = acq.get_arrays(acq.WORK / "legal_geometry.npz")
    WAVES = acq.get_arrays(acq.WORK / "legal_wave.npz")
    FIXTURE = acq.coil(acq.FIT_N, acq.F_HZ, 0., False)
    difference = np.max(np.abs(FIXTURE.empty - GEOMETRY["z0"]))
    if difference > 1e-12:
        raise ArithmeticError(f"legal cold port impedance audit failed: {difference}")


def run_one(job):
    ni, ci, specimen, method = job
    outputs = [FIT_PATH / f"{ni}_{ci}_{mi}_{specimen}_{method}.npz" for mi in range(len(acq.MOTION))]
    if all(path.exists() for path in outputs):
        return job, "cached"
    started, cpu = perf_counter(), process_time()
    standard = WAVES[method][ci]
    chart, audits = calibrate(standard, WAVES["blank"][ni, ci, specimen], acq.NOISE[ni])
    cal_time, cal_cpu = perf_counter() - started, process_time() - cpu
    raw = WAVES["target"][ni, ci, :, specimen]
    board = WAVES["board"][ci]
    projector = Projector(GEOMETRY, board, chart, acq.NOISE[ni])
    c = acq.FIT
    initial = np.full(acq.FIT_N**3, c["initial"])
    bounds = [(0., c["bound"])] * len(initial)
    result_receipts = []
    for mi, (waves, path) in enumerate(zip(raw, outputs, strict=True)):
        if path.exists():
            continue
        started, cpu = perf_counter(), process_time()
        objective = Objective(FIXTURE, projector, waves)
        best, stop, success, iterations, inner_calls = objective.minimize(initial, bounds)
        cost, _, _, _, x, pred, uq = best
        ext = projector.exterior(uq, standard, GEOMETRY["external"])
        if not all(np.isfinite(a).all() for a in (x, pred, uq, ext)):
            raise ArithmeticError(f"Nonfinite inverse {job}, motion index {mi}")
        details = dict(fft_contraction="native" if acq.fft.DYADIC else "numpy",
                       stop=str(stop), success=success, n_iter=iterations, n_eval=len(objective.trace), linearized_evals=inner_calls, objective=cost,
                       seconds=perf_counter() - started, cpu_seconds=process_time()-cpu,
                       shared_calibration_seconds=cal_time, shared_calibration_cpu_seconds=cal_cpu,
                       rf_audit=dict(maximum_blank_rms=max(a["raw_wave_rms"] for a in audits),
                                     min_whitened_jac_sv=min(a["jacobian_sigma_min"] for a in audits),
                                     identifiable=sum(a["locally_identifiable"] for a in audits),
                                     fallback=sum(a["fallback"] for a in audits)))
        acq.old.save_npz(path, x=x.reshape(FIXTURE.shape), p=pred, u=uq, p_external=ext,
                         trace=objective.trace, receipt=np.asarray(json.dumps(details)),
                         chart_a=chart.a, chart_k=chart.k, chart_q=chart.q)
        result_receipts.append((details["seconds"], details["n_eval"]))
    return job, (cal_time, result_receipts)


def verify_gradient():
    init()
    (ni, ci, _, _) = (0, 4, 0, "coupon")
    chart, _ = calibrate(WAVES["coupon"][ci], WAVES["blank"][ni, ci, 0], acq.NOISE[ni])
    projector = Projector(GEOMETRY, WAVES["board"][ci], chart, acq.NOISE[ni])
    objective = Objective(FIXTURE, projector, WAVES["target"][ni, ci, 0, 0], field_tolerance=1e-11)
    rng = np.random.default_rng(202612110402)
    x = rng.uniform(.1, .4, np.prod(FIXTURE.shape))
    d = rng.standard_normal(len(x))
    d /= np.linalg.norm(d)
    _, residual, field, to_z, *_ = objective.evaluate(x)
    gradient = objective.tangent(field, to_z).T @ residual + objective.penalty(x)[1]
    step = 1e-3
    forward = objective.evaluate(x + step * d)[0]
    reverse = objective.evaluate(x - step * d)[0]
    ref, actual = float((forward - reverse) / (2 * step)), float(gradient @ d)
    rel = abs(actual - ref) / max(1., abs(ref))
    if rel > 2e-5:
        raise ArithmeticError((actual, ref, rel))
    acq.old.write_json(acq.EVIDENCE / "a_inverse_tangent.json",
                       dict(analytic=actual, finite_difference=ref, error=rel, step=step))
    print(f"analytic gradient check {rel:g}", flush=True)


def run(workers, pilot):
    FIT_PATH.mkdir(parents=True, exist_ok=True)
    verify_gradient()
    jobs = [(ni, ci, specimen, method) for ni in range(len(acq.NOISE)) for ci in range(len(acq.CAPS))
            for specimen in range(6) for method in METHODS]
    # Work towards interpretable comparison across the whole cohort first.
    jobs.sort(key=lambda j: ((j[1] not in (0, 4, 7)), j[1], j[0], j[2], j[3]))
    if pilot:
        jobs = [jobs[0], jobs[49]]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=init) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if pilot or index % 8 == 0 or index == len(jobs):
                print(index, len(jobs), result, flush=True)
    print(f"completed in {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    run(args.workers, args.pilot)
