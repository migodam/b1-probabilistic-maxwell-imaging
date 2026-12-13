"""Frequency-shared 3-D FFT-TSOM using the archived Fresnel physical operators."""

from math import prod
from time import perf_counter, process_time

import numpy as np

from cie3d import _Fourier, _Frequency, _normcols, _ratio


PAPER_REFERENCE = "https://doi.org/10.1109/TAP.2010.2103027"
DEFAULT_STAGES = ((6, 1000), (10, 1000))


class _TsomFrequency(_Frequency):
    """Maintain the linear field images of the current within one Fourier stage."""

    def __init__(self, block, xp, dtype, noise_relative, host_coefficients):
        super().__init__(block, xp, dtype, noise_relative, host_coefficients)
        self.deterministic = self.rec.dpcs()

    def refresh(self, fourier):
        coeff = self.xp.asarray(self.coeff)
        self.current_field = self.deterministic + self.rec.project(fourier.decode(coeff))
        self.total_field = self.inc + self._green(self.current_field)
        self.wave_error = self.xp.where(self.rec.mask, self.rec.apply(self.current_field) - self.rec.data, 0)

    def born_initialization(self, bounds):
        xp = self.xp
        incident = self.inc.reshape(-1, 3, self.inc.shape[1])
        deterministic = self.deterministic.reshape(incident.shape)
        numerator = xp.sum((incident.conj() * deterministic).real * self.ws, axis=(1, 2))
        denominator = xp.sum(abs(incident)**2 * self.ws, axis=(1, 2))
        estimate = numerator / xp.where(denominator > 0, denominator, 1)
        return xp.clip(estimate, *bounds)

    def step_tsom(self, material, fourier, pr_plus):
        xp = self.xp
        coeff = xp.asarray(self.coeff)
        resid = self.current_field - material * self.total_field
        weighted = resid * self.ws
        data_grad = self.rec.adjoint(self.wave_error * self.wd)
        field_grad = data_grad + weighted - self._green(material * weighted, adjoint=True)
        grad = fourier.adjoint(self.rec.project(field_grad))
        direction = -grad
        if self.previous_gradient is not None:
            previous = xp.asarray(self.previous_gradient)
            cross = xp.sum((grad.conj() * (grad - previous)).real, axis=(0, 1))
            den = _normcols(previous.reshape(-1, previous.shape[2]), xp)
            pr = xp.where(den > 0, cross / xp.where(den > 0, den, 1), 0)
            if pr_plus:
                pr = xp.maximum(pr, 0)
            direction += xp.asarray(self.previous_direction) * pr
        slope = xp.sum((grad.conj() * direction).real, axis=(0, 1))
        direction = xp.where(slope >= 0, -grad, direction)
        slope = xp.sum((grad.conj() * direction).real, axis=(0, 1))
        dj = self.rec.project(fourier.decode(direction))
        dq = self._green(dj)
        dw = xp.where(self.rec.mask, self.rec.apply(dj), 0)
        den = _normcols(dj - material * dq, xp) * self.ws + _normcols(dw, xp) * self.wd
        alpha = xp.where(den > 0, -slope / xp.where(den > 0, den, 1), 0)
        delta = direction * alpha
        power = _normcols(coeff.reshape(-1, coeff.shape[2]), xp)
        change = _ratio(_normcols(delta.reshape(-1, coeff.shape[2]), xp), power, xp)
        self.coeff = self._store(coeff + delta)
        self.previous_gradient = self._store(grad)
        self.previous_direction = self._store(direction)
        self.current_field += dj * alpha
        self.total_field += dq * alpha
        self.wave_error += dw * alpha

        current = self.current_field.reshape(-1, 3, coeff.shape[2])
        total = self.total_field.reshape(current.shape)
        numerator = xp.sum((total.conj() * current).real * self.ws, axis=(1, 2))
        denominator = xp.sum(abs(total)**2 * self.ws, axis=(1, 2))
        constant = xp.sum(_normcols(self.current_field, xp) * self.ws)
        data_misfit = xp.sum(_normcols(self.wave_error, xp) * self.wd)
        return numerator, denominator, constant, data_misfit, xp.sum(change), xp.sum(power)


def _sync(xp):
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()


def solve_tsom(blocks, shape, *, xp=np, bounds=(0., 7.), stages=DEFAULT_STAGES, noise_relative=.10,
               coefficient_tol=1e-3, dtype=None, on_iterate=None, host_coefficients=False,
               pr_plus=False, wall_seconds=None, return_currents=False):
    """Return the last admissible real contrast and optimizer receipts.

    The blocks carry physical Green callbacks and actual observed PP masks. The
    least-squares material update shares one contrast over all frequencies.
    The callback only receives a material copy and scalar progress. Original VIE
    verification and blind prediction belong to the caller after fitting.
    """
    blocks, shape, stages = tuple(blocks), tuple(shape), tuple(stages)
    if len(shape) != 3 or min(shape) < 2 or not blocks or not stages:
        raise ValueError("Expected a three-dimensional grid, frequency blocks and stages")
    if any(block.incident.shape != (3 * prod(shape), block.observed.shape[1]) for block in blocks):
        raise ValueError("Incident and observed source dimensions disagree")
    mfs = [mf for mf, _ in stages]
    if mfs != sorted(mfs) or any(not 1 <= mf <= min(shape) // 2 or cap < 1 for mf, cap in stages):
        raise ValueError("Expected nonempty nested Fourier supports and positive work caps")
    if not (0 <= bounds[0] <= bounds[1] < np.inf and 0 <= noise_relative < 1 and coefficient_tol > 0):
        raise ValueError("Expected valid real bounds, receiver cutoff and stopping tolerance")
    if wall_seconds is not None and wall_seconds <= 0:
        raise ValueError("Wall budget must be positive")
    dtype = np.dtype(dtype or np.result_type(*(b.incident.dtype for b in blocks), np.complex64))
    if dtype not in (np.dtype("complex64"), np.dtype("complex128")):
        raise ValueError("Use complex64 or complex128 CIEBlock arrays")
    _sync(xp)
    clock, cpu = perf_counter(), process_time()
    frequencies = [_TsomFrequency(block, xp, dtype, noise_relative, host_coefficients) for block in blocks]
    chi = frequencies[0].born_initialization(bounds)
    # The Fresnel driver supplies blocks in ascending frequency order.
    n_sources = sum(block.incident.shape[1] for block in blocks)
    _sync(xp)
    prep_seconds = perf_counter() - clock
    history, reports = [], []
    if wall_seconds is not None and prep_seconds > wall_seconds:
        chi = xp.zeros_like(chi)
    stop, fourier, total_steps = "schedule_completed", None, 0
    if on_iterate is not None and (wall_seconds is None or prep_seconds <= wall_seconds):
        on_iterate(chi.copy(), dict(step=0, stage=0, stage_step=0, wall_seconds=prep_seconds,
                                    eligible=True, coefficient_rms=None, event="born_initialization"))

    for number, (mf, cap) in enumerate(stages):
        if wall_seconds is not None and perf_counter() - clock >= wall_seconds:
            stop = "wall_limit"
            break
        previous_fourier, fourier = fourier, _Fourier(shape, mf, xp)
        for freq in frequencies:
            freq.expand(fourier, previous_fourier)
            freq.refresh(fourier)
        reason, done = "iteration_limit", 0
        for inner in range(1, cap + 1):
            if wall_seconds is not None and perf_counter() - clock >= wall_seconds:
                reason = "wall_limit"
                break
            # Refresh the two linear images occasionally to limit float accumulation.
            if inner > 1 and (inner - 1) % 32 == 0:
                for freq in frequencies:
                    freq.refresh(fourier)
            material = xp.repeat(chi, 3)[:, None]
            numerator, denominator = xp.zeros_like(chi), xp.zeros_like(chi)
            constant, data_sum, change_sum, previous_power = 0, 0, 0, 0
            for freq in frequencies:
                ni, di, ci, data_i, change_i, power_i = freq.step_tsom(material, fourier, pr_plus)
                numerator += ni
                denominator += di
                constant += ci
                data_sum += data_i
                change_sum += change_i
                previous_power += power_i
            active = denominator > 0
            candidate = xp.clip(xp.where(active, numerator / xp.where(active, denominator, 1), chi), *bounds)
            state_term = float(xp.maximum(0, constant + xp.sum(candidate * (denominator * candidate - 2 * numerator))))
            data_term = float(data_sum)
            change = float(xp.sqrt(change_sum / n_sources))
            has_previous = float(previous_power) > 0
            delta = float(xp.linalg.norm(candidate - chi))
            material_change = delta / max(delta, float(xp.linalg.norm(chi)), np.finfo(chi.dtype).tiny)
            if not np.isfinite(data_term + state_term + material_change) or np.isnan(change):
                raise FloatingPointError("FFT-TSOM generated a nonfinite material or iterate")
            total_steps += 1
            elapsed = perf_counter() - clock
            eligible = wall_seconds is None or elapsed <= wall_seconds
            converged = has_previous and change < coefficient_tol and material_change < coefficient_tol
            stationary = not has_previous and change == 0 and delta == 0
            receipt = dict(step=total_steps, stage=number, stage_step=inner, eligible=eligible,
                           coefficient_rms=change if has_previous and np.isfinite(change) else None,
                           material_relative_change=material_change, auxiliary_training_term=data_term,
                           auxiliary_state_term=state_term, wall_seconds=elapsed)
            history.append(receipt)
            if not eligible:
                reason = "wall_limit"
                break
            chi, done = candidate, inner
            if on_iterate is not None:
                on_iterate(chi.copy(), receipt.copy())
            if converged or stationary:
                reason = "coefficient_and_material_tolerance" if converged else "zero_coefficient_stationary"
                break
        reports.append(dict(stage=number, mf=mf, steps=done, reason=reason))
        if reason == "wall_limit":
            stop = reason
            break
    if stop == "schedule_completed" and any(row["reason"] == "iteration_limit" for row in reports):
        stop = "schedule_with_iteration_limit"
    if return_currents and stop == "wall_limit":
        raise ValueError("Auxiliary currents may include an unfinished step at a wall limit")
    currents = [freq.current_field for freq in frequencies] if return_currents else None
    _sync(xp)
    return dict(contrast=chi.reshape(shape), auxiliary_currents=currents, history=history, stages=reports, stop=stop,
                prep_seconds=prep_seconds, wall_seconds=perf_counter() - clock, cpu_seconds=process_time() - cpu,
                coefficient_tol=coefficient_tol, pr_plus=pr_plus,
                frequencies=[dict(label=freq.block.label, dominant_rank=freq.rec.ranks.tolist(),
                                  receiver_gram=1, receiver_eigh=len(freq.rec.groups),
                                  receiver=freq.rec.apply_count, receiver_rhs=freq.rec.apply_rhs,
                                  receiver_adjoint=freq.rec.adjoint_count,
                                  receiver_adjoint_rhs=freq.rec.adjoint_rhs, **freq.counts) for freq in frequencies])
