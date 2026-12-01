"""Classical R8 FFT-TSOM/CIE with the fixed-load ports eliminated analytically."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np
from scipy.linalg import solve

from inverse_methods import Fit

NATIVE_ARMS = ("blind_native", "oracle_native")
NATIVE_OPTIONS = dict(
    fourier_sides=[4, 7, 10], beta=[4.0, 1.0, 0.25], cycles_per_stage=100,
    max_iterations=300, dpcs_rtol=0.01, audit_every=8, coefficient_tol=1e-6,
)


def import_native():
    vendor = Path(__file__).resolve().parent / "vendor" / "r8"
    sys.path.insert(0, str(vendor))
    from research.research_max_struct_r8.src import paper_cie_fft
    return paper_cie_fft


class EffectiveGreen:
    """Background CIE Green = disk FFT plus reciprocal fixed-load low rank."""

    def __init__(self, current, k_zero, count):
        self.current = current
        self.incident = current.illumination
        self.bridge = self.incident @ k_zero
        self.cost = count
        self.spectrum = current.spectrum

    def action(self, z):
        current = self.current
        return current.coeff * (
            current.off_apply(z) + current.diagonal * z
            + self.bridge @ (self.incident.T @ z)
        )

    def apply(self, z):
        self.count_action(z, "forward")
        return self.action(z)

    def count_action(self, z, key):
        self.cost[f"Green_{key}_calls"] += 1
        self.cost["Green_FFT_2D_transforms"] += z.shape[1]
        self.cost["Green_IFFT_2D_transforms"] += z.shape[1]
        self.cost[f"effective_rank_feedback_{key}_complex_rhs"] += z.shape[1]

    def adjoint(self, z):
        self.count_action(z, "adjoint")
        # Both the convolution and modeled reciprocal port feedback are symmetric.
        return self.action(z.conj()).conj()


class NativeModel:
    def __init__(self, fit, d, audit):
        self.shape = (fit.current.side,) * 2
        self.G = SimpleNamespace(shape=(fit.n, fit.n))
        self.cost = Counter()
        self.fit = fit
        self.audit = audit
        k_zero = solve(np.diag(d) - fit.goo, fit.eye, check_finite=False)
        self.cost["fixed_load_initial_port_solves"] += 1
        self.receiver = fit.current.illumination.T
        feed = fit.coupling
        self.E = fit.launch * (fit.current.illumination @ k_zero) * feed[None, :]
        self.S = 1j * fit.current.coeff * feed[:, None] * (k_zero @ self.receiver)
        self.background = fit.launch * (fit.eye + 1j * fit.port_gain * k_zero)
        self.green = EffectiveGreen(fit.current, k_zero, self.cost)
        self.target = fit.data - self.background

    def state(self, m):
        result = self.fit.evaluate(m)
        self.audit(m, result)
        return {"Y": result[4] - self.background}


def run_native(public, arm, options, seconds, d_oracle=None, cpu_seconds=None):
    class Deadline(Exception):
        pass

    started = time.perf_counter()
    c_started = time.process_time()
    library = import_native()
    source_arm = "blind" if arm == "blind_native" else "oracle"
    fit = Fit(public, source_arm, options, d_oracle=d_oracle)
    d = fit.d_nominal if source_arm == "blind" else d_oracle
    native = dict(NATIVE_OPTIONS)
    history = []
    best = None
    best_half = None
    stage = -1
    accepted_cycles = 0
    evaluated_late = 0
    model = None
    historical_receipt = None
    stage_receipts = []
    prior_coefficients = None

    def elapsed():
        return time.perf_counter() - started, time.process_time() - c_started

    def check_budget(stamp=None):
        wall, cpu = elapsed() if stamp is None else stamp
        if wall >= seconds or (cpu_seconds is not None and cpu >= cpu_seconds):
            raise Deadline

    def audit(m, result):
        nonlocal best, best_half, evaluated_late
        val, grad, metrics, estimate, b, k, h = result
        wall, cpu = elapsed()
        try:
            check_budget((wall, cpu))
        except Deadline:
            evaluated_late += 1
            raise
        gradient = m - np.clip(m - grad, 0, options["chi_upper"])
        metrics = dict(metrics, wall_seconds=wall, cpu_seconds=cpu, iteration=accepted_cycles,
                       stage=stage, projected_gradient_inf=float(np.max(abs(gradient))))
        image = m.copy().reshape(fit.current.side, fit.current.side)
        candidate = dict(chi=image, d=estimate.copy(), b_pred=b.copy(), K_pred=k.copy(),
                         H_pred=h.copy(), metrics=metrics)
        history.append(metrics)
        if best is None or val < best["metrics"]["objective"]:
            best = candidate
        if wall <= seconds / 2 and (cpu_seconds is None or cpu <= cpu_seconds / 2):
            if best_half is None or val < best_half["metrics"]["objective"]:
                best_half = candidate

    def iteration_callback(receipt):
        nonlocal accepted_cycles, stage, prior_coefficients
        accepted_cycles += 1
        wall, cpu = elapsed()
        next_stage = int(receipt["stage"])
        coef = receipt["coefficients"]
        if next_stage != stage:
            stage = next_stage
            prior_coefficients = None
            stage_receipts.append(dict(
                stage=stage, mf=native["fourier_sides"][stage], beta=native["beta"][stage],
                fourier_coefficients=int(coef.shape[0]), first_cycle_wall_seconds=wall,
                first_cycle_cpu_seconds=cpu, cycles=0, stage_closed=False))
        stage_record = stage_receipts[-1]
        stage_record.update(cycles=int(receipt["iteration"]), last_cycle_wall_seconds=wall,
                            last_cycle_cpu_seconds=cpu)
        if prior_coefficients is not None:
            change = coef - prior_coefficients
            squared = np.mean(np.sum(abs(change)**2, axis=0) /
                              np.maximum(np.sum(abs(prior_coefficients)**2, axis=0), 1e-300))
            stage_record["last_approx_source_rms_relative_coefficient_change"] = float(np.sqrt(squared))
        prior_coefficients = coef
        if accepted_cycles % native["audit_every"] == 0:
            check_budget()
            model.state(receipt["m"])

    def stage_callback(state):
        wall, cpu = elapsed()
        receipt = stage_receipts[-1]
        receipt.update(stage_closed=True, stage_end_wall_seconds=wall, stage_end_cpu_seconds=cpu,
                       receiver_rank=int(state["receiver_rank"]))

    reason = None
    error = None

    try:
        model = NativeModel(fit, d, audit)
        green_original = library.DiskPulseToeplitzGreen

        def effective_green(_centers, _shape, _radius, _k, count):
            model.green.cost = count
            count["Green_kernel_FFT_setup"] += 1
            return model.green

        library.DiskPulseToeplitzGreen = effective_green
        try:
            settings = dict(
                arm="cie_single", fft_geometry=dict(
                    coords=fit.current.centers,
                    radius=fit.current.width / fit.current.side / np.sqrt(np.pi),
                    k=fit.current.k,
                ),
                stages=[dict(mf=mf, beta=beta, maxiter=native["cycles_per_stage"])
                        for mf, beta in zip(native["fourier_sides"], native["beta"])],
                dpcs_rtol=native["dpcs_rtol"], sourcewise_cg=True,
                material_box=(0.0, options["chi_upper"]),
                max_iterations=native["max_iterations"], coefficient_tol=native["coefficient_tol"],
                data_weights=np.ones(fit.r),
                state_weights=1 / np.maximum(np.sum(abs(model.E)**2, axis=0), 1e-300),
                iteration_callback=iteration_callback, stage_callback=stage_callback,
                budget_check=check_budget,
            )
            result = library.run_cie_fft(model, model.target, fit.starting_point(), settings)
            reason = result["status"]
            historical_receipt = result["execution_receipt"]
            stage_events = {row["stage"]: row for row in result["history"]
                            if row.get("event") == "stage_end"}
            for row in stage_receipts:
                row["stage_stop_reason"] = stage_events[row["stage"]]["status"]
        finally:
            library.DiskPulseToeplitzGreen = green_original
    except Deadline as exc:
        reason = "wall_deadline" if elapsed()[0] >= seconds else "cpu_deadline"
        historical_receipt = getattr(exc, "cie_execution_receipt", None)
    except (FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
        reason = "numerical_failure"
        error = repr(exc)
        historical_receipt = getattr(exc, "cie_execution_receipt", None)

    wall, cpu = elapsed()
    info = dict(
        status=("OK" if best is not None and error is None else
                "NUMERICAL_FAILURE_WITH_STATE" if best is not None else "NO_VALID_CANDIDATE"),
        observation_id=str(public["observation_id"]), object_id=str(public["object_id"]),
        arm=arm, time_limit_wall_seconds=seconds, time_limit_cpu_seconds=cpu_seconds,
        wall_seconds=wall, cpu_seconds=cpu, stop_reason=reason, error=error,
        optimizer_iterations=accepted_cycles,
        budget_checks=dict(optimizer_evaluations=len(history), evaluated_after_deadline=evaluated_late),
        scipy_success=None, scipy_status=None,
        method_counts=dict(fit.numerical), physics_counts=dict(fit.current.count),
        highest_current_residual=fit.current.max_relative_residual,
        max_profile_projected_gradient=None,
        Kobs_condition_if_explicit=None, native_options=native,
        native_r8_receipt=historical_receipt, native_stage_receipts=stage_receipts,
        selection="Lowest raw objective among audited R8 FFT-TSOM/CIE states within the common deadline",
        selected=best["metrics"] if best is not None else None,
        selected_half=best_half["metrics"] if best_half is not None else None,
        trajectory=history, options=options,
    )
    arrays = {}
    for prefix, state in (("", best), ("half_", best_half)):
        if state is not None:
            arrays.update({prefix + key: value for key, value in state.items() if key != "metrics"})
    return info, arrays
