"""Zhong–Xu (2019) 3-D FFT-TSOM/CIE-I on supplied physical operators."""

from dataclasses import dataclass
from math import prod
import time

import numpy as np


@dataclass(frozen=True)
class CIEStage:
    mf: int
    beta_current: float
    beta_material: float
    max_steps: int = 1000


PAPER_STAGES = (CIEStage(6, 6, 6), CIEStage(10, 1, 1))
PAPER_HOLLOW_STAGES = (CIEStage(4, 6, 6), CIEStage(8, 1, 1), CIEStage(10, .5, .5))


@dataclass(frozen=True)
class PointReceiver:
    """Physical rows in [receiver, 3*voxel] order and optional matched callbacks."""

    rows: object
    apply: object = None
    adjoint: object = None


@dataclass(frozen=True)
class CIEBlock:
    """One frequency. Columns index sources, and rows index voxel xyz or receiver."""

    incident: object
    observed: object
    receiver: object
    green: object
    green_adjoint: object
    mask: object = None
    label: object = None


@dataclass(frozen=True)
class PackedTraining:
    source_keys: np.ndarray
    receiver_keys: np.ndarray
    observed: np.ndarray
    mask: np.ndarray


def pack_fresnel_training(keys, waveform, frequency_mhz):
    """Pack online fit rows [MHz, Tx az, Tx polar, Rx az, Rx pol]."""
    keys, waveform = np.asarray(keys), np.asarray(waveform)
    if keys.ndim != 2 or keys.shape[1] != 5 or waveform.shape != (len(keys),):
        raise ValueError("Expected online fit keys [rows,5] and waveform [rows]")
    chosen = keys[:, 0] == frequency_mhz
    key, wave = keys[chosen], waveform[chosen]
    if not len(key) or len(np.unique(key, axis=0)) != len(key):
        raise ValueError("Expected unique online channels at the requested frequency")
    if np.any(key[:, 4] != 0):
        raise ValueError("The frozen Fresnel training split contains PP only")
    if not np.iscomplexobj(wave) or not np.all(np.isfinite(wave)):
        raise ValueError("Training waveforms must be finite and complex")
    sources, src = np.unique(key[:, 1:3], axis=0, return_inverse=True)
    receivers, rx = np.unique(key[:, 3:5], axis=0, return_inverse=True)
    observed = np.zeros((len(receivers), len(sources)), dtype=wave.dtype)
    mask = np.zeros(observed.shape, dtype=bool)
    observed[rx.ravel(), src.ravel()] = wave
    mask[rx.ravel(), src.ravel()] = True
    return PackedTraining(sources, receivers, observed, mask)


def fresnel_cie_block(ports, waveform, instrument, green, green_adjoint):
    """Build a CIE block from PP training ports and frozen independent calibration.

    Green callbacks here accept [source, 3, x, y, z], as do the physical ports.
    The returned CIE block uses [3*voxel, source]. No data-derived phase is fitted.
    """
    pack = pack_fresnel_training(ports.keys, waveform, ports.frequency_mhz)
    if (not np.array_equal(ports.tx_keys[:, :2], pack.source_keys)
            or not np.array_equal(ports.rx_keys, pack.receiver_keys[:, 0])):
        raise ValueError("Packed channel ordering does not match the physical Fresnel modes")
    if not np.isfinite(instrument.gain_pp) or instrument.gain_pp == 0:
        raise ValueError("The frozen PP calibration gain must be finite and nonzero")
    xp = ports.xp
    shape = ports.tx_incident.shape[2:]
    observed = pack.observed / instrument.gain_pp
    if instrument.conjugate_model:
        observed = observed.conj()
    incident = ports.tx_incident.transpose(0, 2, 3, 4, 1).reshape(len(ports.tx_keys), -1).T
    rows = ports.rx_scale * ports.rx_incident.transpose(0, 2, 3, 4, 1).reshape(len(ports.rx_keys), -1)

    def adapt(op):
        def apply(columns):
            batch = columns.T.reshape((-1, *shape, 3)).transpose(0, 4, 1, 2, 3)
            result = op(xp.ascontiguousarray(batch))
            return result.transpose(0, 2, 3, 4, 1).reshape(columns.shape[1], -1).T
        return apply

    return CIEBlock(incident, observed, rows, adapt(green), adapt(green_adjoint), pack.mask,
                    label=ports.frequency_mhz)


def _normcols(x, xp):
    return xp.sum(x.real * x.real + x.imag * x.imag, axis=0)


def _ratio(num, den, xp):
    """Keep the exact ratio on nonzero denominators and the limit on zero columns."""
    return xp.where(den > 0, num / xp.where(den > 0, den, 1), xp.where(num == 0, 0, xp.inf))


class _ReceiverSubspace:
    """Store the dominant SVD in receiver coordinates, grouped by observed mask."""

    def __init__(self, block, xp, dtype, noise_relative):
        receiver = block.receiver if isinstance(block.receiver, PointReceiver) else PointReceiver(block.receiver)
        rows = xp.asarray(receiver.rows, dtype=dtype)
        mask = np.ones(block.observed.shape, dtype=bool) if block.mask is None else _host(block.mask, xp).astype(bool)
        if mask.shape != block.observed.shape or rows.shape != (mask.shape[0], block.incident.shape[0]):
            raise ValueError("Receiver rows, observation mask and incident dimensions disagree")
        if not np.all(mask.any(axis=0)):
            raise ValueError("Each train source must have at least one observed receiver")
        self.xp = xp
        self.mask = xp.asarray(mask)
        self._apply = receiver.apply if receiver.apply is not None else lambda j: rows @ j
        self._adjoint = receiver.adjoint if receiver.adjoint is not None else lambda r: rows.conj().T @ r
        self.apply_count, self.adjoint_count = 0, 0
        self.apply_rhs, self.adjoint_rhs = 0, 0
        # Principal submatrices give H_l H_l^H for every observed mask H_l.
        gram = rows @ rows.conj().T
        y = xp.where(self.mask, xp.asarray(block.observed, dtype=dtype), 0)
        patterns, pattern_id = np.unique(mask.T, axis=0, return_inverse=True)
        pattern_id = pattern_id.ravel()
        self.groups, self.ranks = [], np.zeros(mask.shape[1], dtype=int)
        for k, pattern in enumerate(patterns):
            obs = xp.asarray(np.flatnonzero(pattern))
            src_cpu = np.flatnonzero(pattern_id == k)
            src = xp.asarray(src_cpu)
            eig, u = xp.linalg.eigh(gram[obs[:, None], obs[None, :]])
            top = float(eig[-1])
            # The relative floor avoids resolving numerical zeroes via the Gram matrix.
            floor = max(noise_relative**2, np.finfo(np.empty((), dtype=dtype).real.dtype).eps * len(obs))
            keep = eig > top * floor
            self.ranks[src_cpu] = int(xp.count_nonzero(keep))
            self.groups.append((obs, src, u[:, keep] / xp.sqrt(eig[keep])))
        self.dpcs_rhs = self._inverse_dominant(y)
        self.data = y

    def apply(self, j):
        self.apply_count += 1
        self.apply_rhs += j.shape[1]
        return self._apply(j)

    def adjoint(self, r):
        self.adjoint_count += 1
        self.adjoint_rhs += r.shape[1]
        return self._adjoint(r)

    def _inverse_dominant(self, values):
        supported = self.xp.zeros_like(values)
        for rows, src, factor in self.groups:
            sub = rows[:, None], src[None, :]
            supported[sub] = factor @ (factor.conj().T @ values[sub])
        return supported

    def project(self, current):
        return current - self.adjoint(self._inverse_dominant(self.apply(current)))

    def dpcs(self):
        return self.adjoint(self.dpcs_rhs)


def _host(x, xp):
    return np.asarray(x) if xp is np or isinstance(x, np.ndarray) else xp.asnumpy(x)


class _Fourier:
    def __init__(self, shape, mf, xp):
        axes = [np.fft.fftfreq(n) * n for n in shape]
        x, y, z = [(np.rint(a) >= -mf) & (np.rint(a) < mf) for a in axes]
        self.shape, self.n, self.xp = shape, prod(shape), xp
        self.indices = np.flatnonzero((x[:, None, None] & y[None, :, None] & z[None, None, :]).ravel())
        self.device_indices = xp.asarray(self.indices)

    def decode(self, coeff):
        full = self.xp.zeros((self.n, 3, coeff.shape[2]), dtype=coeff.dtype)
        full[self.device_indices] = coeff
        grid = full.reshape((*self.shape, 3, coeff.shape[2]))
        return self.xp.fft.ifftn(grid, axes=(0, 1, 2), norm="ortho").reshape(self.n * 3, -1).astype(coeff.dtype, copy=False)

    def adjoint(self, field):
        grid = field.reshape((*self.shape, 3, field.shape[1]))
        transformed = self.xp.fft.fftn(grid, axes=(0, 1, 2), norm="ortho")
        return transformed.reshape(self.n, 3, -1)[self.device_indices].astype(field.dtype, copy=False)


def _material_least_squares(target, old, beta, bounds, xp):
    """Minimize distance to the fitted xi over the specified physical chi box."""
    if bounds is None:
        denominator = beta * (1 - target)
        if bool(xp.any(denominator == 0)):
            raise FloatingPointError("Unbounded CIE material readout reached xi=1")
        return target / denominator
    (r0, r1), (i0, i1) = bounds
    if i0 == i1 == 0:
        xi = xp.clip(target.real, beta * r0 / (1 + beta * r0), beta * r1 / (1 + beta * r1))
        return (xi / (beta * (1 - xi))).astype(old.dtype)
    eps = np.finfo(np.empty((), dtype=old.dtype).real.dtype).eps
    pole = abs(1 - target) <= eps
    inverse = target / (beta * xp.where(pole, 1, 1 - target))
    inside = ((inverse.real >= r0) & (inverse.real <= r1)
              & (inverse.imag >= i0) & (inverse.imag <= i1) & ~pole)
    best = xp.where(inside, inverse, old)
    best_dist = abs(1 - 1 / (1 + beta * best) - target)**2
    for start, end in ((complex(r0, i0), complex(r1, i0)), (complex(r0, i1), complex(r1, i1)),
                       (complex(r0, i0), complex(r0, i1)), (complex(r1, i0), complex(r1, i1))):
        a, b = 1 + beta * start, beta * (end - start)
        if not b:
            continue
        w = 1 - target
        n0 = 1 - 2 * (w * a).real
        n1 = -2 * (w * b).real
        d0, d1, d2 = abs(a)**2, 2 * (a.conjugate() * b).real, abs(b)**2
        qa, qb, qc = -n1 * d2, -2 * n0 * d2, n1 * d0 - n0 * d1
        discriminant = qb**2 - 4 * qa * qc
        root = xp.sqrt(xp.maximum(discriminant, 0))
        q = -.5 * (qb + xp.where(qb >= 0, root, -root))
        quadratic = (qa != 0) & (discriminant >= 0)
        first = xp.where(quadratic, q / xp.where(qa != 0, qa, 1), 0)
        second = xp.where(quadratic & (q != 0), qc / xp.where(q != 0, q, 1), 0)
        linear = xp.where((qa == 0) & (qb != 0), -qc / xp.where(qb != 0, qb, 1), 0)
        for t in (0, 1, first, second, linear):
            candidate = start + (end - start) * xp.clip(xp.asarray(t), 0, 1)
            distance = abs(1 - 1 / (1 + beta * candidate) - target)**2
            improve = distance < best_dist
            best, best_dist = xp.where(improve, candidate, best), xp.where(improve, distance, best_dist)
    return best.astype(old.dtype, copy=False)


class _Frequency:
    def __init__(self, block, xp, dtype, noise_relative, host_coefficients):
        self.block, self.xp, self.dtype = block, xp, dtype
        self.host_coefficients = host_coefficients
        self.inc = xp.asarray(block.incident, dtype=dtype)
        self.rec = _ReceiverSubspace(block, xp, dtype, noise_relative)
        state_power = _normcols(self.inc, xp)
        data_power = _normcols(self.rec.data, xp)
        if bool(xp.any(~xp.isfinite(state_power) | (state_power <= 0) | ~xp.isfinite(data_power) | (data_power <= 0))):
            raise ValueError("Each train source requires finite, nonzero incident and observed norms")
        self.ws, self.wd = 1 / state_power, 1 / data_power
        self.coeff, self.previous_gradient, self.previous_direction = None, None, None
        self.counts = dict(green=0, green_adjoint=0, green_rhs=0, green_adjoint_rhs=0)

    def _store(self, coeff):
        return _host(coeff, self.xp) if self.host_coefficients else coeff

    def expand(self, fourier, previous_fourier):
        xp = np if self.host_coefficients else self.xp
        expanded = xp.zeros((len(fourier.indices), 3, self.inc.shape[1]), dtype=self.dtype)
        if self.coeff is not None:
            expanded[xp.asarray(np.searchsorted(fourier.indices, previous_fourier.indices))] = self.coeff
        self.coeff, self.previous_gradient, self.previous_direction = expanded, None, None

    def _green(self, x, adjoint=False):
        name = "green_adjoint" if adjoint else "green"
        self.counts[name] += 1
        self.counts[name + "_rhs"] += x.shape[1]
        return getattr(self.block, name)(x)

    def current(self, coeff, fourier):
        return self.rec.dpcs() + self.rec.project(fourier.decode(coeff))

    def step(self, chi, fourier, stage, pr_plus):
        xp = self.xp
        coeff = xp.asarray(self.coeff)
        j = self.current(coeff, fourier)
        q = self.inc + self._green(j)
        d = xp.where(self.rec.mask, self.rec.apply(j) - self.rec.data, 0)
        material = xp.repeat(chi, 3)[:, None]
        p = stage.beta_current / (1 + stage.beta_current * material)
        r = p * (j - material * q)
        v = p.conj() * r * self.ws
        field_grad = self.rec.adjoint(d * self.wd) + v - self._green(material.conj() * v, True)
        grad = fourier.adjoint(self.rec.project(field_grad))
        direction = -grad
        if self.previous_gradient is not None:
            old = xp.asarray(self.previous_gradient)
            cross = xp.sum((grad.conj() * (grad - old)).real, axis=(0, 1))
            den = _normcols(old.reshape(-1, old.shape[2]), xp)
            pr = xp.where(den > 0, cross / xp.where(den > 0, den, 1), 0)
            if pr_plus:
                pr = xp.maximum(pr, 0)
            direction += xp.asarray(self.previous_direction) * pr
        slope = xp.sum((grad.conj() * direction).real, axis=(0, 1))
        # Guard an ascent direction when the other block changed since the previous step.
        direction = xp.where(slope >= 0, -grad, direction)
        slope = xp.sum((grad.conj() * direction).real, axis=(0, 1))
        dj = self.rec.project(fourier.decode(direction))
        dq = self._green(dj)
        dd = xp.where(self.rec.mask, self.rec.apply(dj), 0)
        dr = p * (dj - material * dq)
        den = _normcols(dd, xp) * self.wd + _normcols(dr, xp) * self.ws
        alpha = xp.where(den > 0, -slope / xp.where(den > 0, den, 1), 0)
        delta = direction * alpha
        previous_power = _normcols(coeff.reshape(-1, coeff.shape[2]), xp)
        change = _ratio(_normcols(delta.reshape(-1, coeff.shape[2]), xp), previous_power, xp)
        self.coeff = self._store(coeff + delta)
        self.previous_gradient, self.previous_direction = self._store(grad), self._store(direction)
        j += dj * alpha
        q += dq * alpha
        d += dd * alpha
        beta = stage.beta_material
        target = (beta * j).reshape(-1, 3, j.shape[1])
        regressor = (q + beta * j).reshape(target.shape)
        numerator = xp.sum(regressor.conj() * target * self.ws, axis=(1, 2))
        denominator = xp.sum(abs(regressor)**2 * self.ws, axis=(1, 2))
        constant = xp.sum(_normcols(target.reshape(j.shape), xp) * self.ws)
        return (numerator, denominator, constant, xp.sum(change), xp.sum(previous_power),
                xp.sum(_normcols(d, xp) * self.wd))


def solve_cie3d(blocks, shape, *, stages=PAPER_STAGES, xp=np, bounds=None, noise_relative=.10,
                wall_seconds=None, coefficient_tol=1e-3, initial=None, dtype=None, on_iterate=None,
                pr_plus=False, host_coefficients=False, return_currents=True):
    """Alternating FFT-CIE-I. Return isotropic physical contrast and a timed receipt.

    Shape is the voxel grid in the same C order as the physical operators. Bounds,
    when supplied, are ((Re_min, Re_max), (Im_min, Im_max)); (0,0) enforces a real
    material. beta1 controls current and beta2 the material LS. The optional
    on_iterate(chi_flat, receipt) may audit training physics; its time is charged.
    Use host_coefficients=True to trade host transfers for device memory.
    """
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()
    clock, cpu = time.perf_counter(), time.process_time()
    blocks, shape, stages = tuple(blocks), tuple(shape), tuple(stages)
    if not blocks or len(shape) != 3 or not stages or min(shape) < 2:
        raise ValueError("Expected a cuboid, ≥1 train frequency and ≥1 stage")
    if not 0 <= noise_relative < 1 or coefficient_tol <= 0 or (wall_seconds is not None and wall_seconds <= 0):
        raise ValueError("Invalid noise, coefficient tolerance, or wall budget")
    for block in blocks:
        if block.incident.ndim != 2 or block.observed.ndim != 2 or block.incident.shape != (3 * prod(shape), block.observed.shape[1]):
            raise ValueError("Expected incident [3*voxel, source] and observed [receiver, source]")
    for k, stage in enumerate(stages):
        if stage.mf < 1 or stage.mf > min(shape) // 2 or min(stage.beta_current, stage.beta_material) <= 0 or stage.max_steps < 1:
            raise ValueError("Every stage requires admissible Fourier corners, positive beta and a work cap")
        if k and stage.mf < stages[k - 1].mf:
            raise ValueError("Fourier support must be nested between consecutive stages")
    if bounds is not None:
        (r0, r1), (i0, i1) = bounds
        betamax = max(max(s.beta_current, s.beta_material) for s in stages)
        if r0 <= -1 / betamax or r0 > r1 or i0 > i1 or not np.all(np.isfinite((r0, r1, i0, i1))):
            raise ValueError("Material bounds must be ordered and on the positive-denominator branch")
    dtype = np.dtype(dtype or np.result_type(*(b.incident.dtype for b in blocks), np.complex64))
    if dtype not in (np.dtype("complex64"), np.dtype("complex128")):
        raise ValueError("Use complex64 or complex128")
    chi = xp.zeros(prod(shape), dtype=dtype) if initial is None else xp.asarray(initial, dtype=dtype).reshape(-1).copy()
    if chi.size != prod(shape) or not bool(xp.all(xp.isfinite(chi))):
        raise ValueError("Initial contrast must contain one finite value per voxel")
    if bounds is not None and bool(xp.any((chi.real < r0) | (chi.real > r1) | (chi.imag < i0) | (chi.imag > i1))):
        raise ValueError("Initial contrast is outside the specified box")

    frequencies = [_Frequency(b, xp, dtype, noise_relative, host_coefficients) for b in blocks]
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()
    prep_seconds = time.perf_counter() - clock
    fourier, total_steps = None, 0
    history, reports = [], []
    stop = "schedule_completed"
    for number, stage in enumerate(stages):
        if wall_seconds is not None and time.perf_counter() - clock >= wall_seconds:
            stop = "wall_limit"
            break
        previous_fourier, fourier = fourier, _Fourier(shape, stage.mf, xp)
        for freq in frequencies:
            freq.expand(fourier, previous_fourier)
        stage_stop, done = "iteration_limit", 0
        for inner in range(stage.max_steps):
            if wall_seconds is not None and time.perf_counter() - clock >= wall_seconds:
                stage_stop = "wall_limit"
                break
            previous_coefficients = ([f.coeff for f in frequencies]
                                     if wall_seconds is not None and return_currents else None)
            num = xp.zeros(chi.shape, dtype=dtype)
            den = xp.zeros(chi.shape, dtype=chi.real.dtype)
            change_sum, data_sum, previous_power, state_constant = 0, 0, 0, 0
            for freq in frequencies:
                ni, di, constant, ci, power, ei = freq.step(chi, fourier, stage, pr_plus)
                num += ni
                den += di
                state_constant += constant
                change_sum += ci
                previous_power += power
                data_sum += ei
            beta = stage.beta_material
            target = xp.where(den > 0, num / xp.where(den > 0, den, 1), beta * chi / (1 + beta * chi))
            next_chi = _material_least_squares(target, chi, beta, bounds, xp)
            xi = beta * next_chi / (1 + beta * next_chi)
            state_term = float(xp.maximum(0, state_constant + xp.sum(abs(xi)**2 * den - 2 * (xi.conj() * num).real)))
            has_previous = float(previous_power) > 0
            change = float(xp.sqrt(change_sum / sum(b.incident.shape[1] for b in blocks)))
            zero_stationary = not has_previous and change == 0 and bool(xp.all(next_chi == chi))
            data_term = float(data_sum)
            if not bool(xp.all(xp.isfinite(next_chi))) or not np.isfinite(data_term + state_term) or np.isnan(change):
                raise FloatingPointError("CIE-I generated a nonfinite material or iterate")
            total_steps += 1
            elapsed = time.perf_counter() - clock
            eligible = wall_seconds is None or elapsed <= wall_seconds
            receipt = dict(step=total_steps, stage=number, stage_step=inner + 1, eligible=eligible,
                           coefficient_rms=change if np.isfinite(change) and has_previous else None,
                           auxiliary_training_term=data_term, auxiliary_state_term=state_term,
                           wall_seconds=elapsed)
            history.append(receipt)
            if not eligible:
                if previous_coefficients is not None:
                    for freq, coeff in zip(frequencies, previous_coefficients, strict=True):
                        freq.coeff = coeff
                stage_stop = "wall_limit"
                break
            chi = next_chi
            done = inner + 1
            if on_iterate is not None:
                on_iterate(chi.copy(), receipt.copy())
            if wall_seconds is not None and time.perf_counter() - clock >= wall_seconds:
                stage_stop = "wall_limit"
                break
            if zero_stationary:
                stage_stop = "zero_coefficient_stationary"
                break
            if has_previous and change < coefficient_tol:
                stage_stop = "paper_coefficient_gate"
                break
        reports.append(dict(stage=number, mf=stage.mf, beta_current=stage.beta_current, beta_material=stage.beta_material,
                            steps=done, reason=stage_stop))
        if stage_stop == "wall_limit":
            stop = stage_stop
            break
    if stop == "schedule_completed" and any(r["reason"] == "iteration_limit" for r in reports):
        stop = "schedule_with_iteration_limit"
    currents = None
    if return_currents and fourier is not None:
        currents = [freq.current(xp.asarray(freq.coeff), fourier) for freq in frequencies]
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()
    return dict(contrast=chi.reshape(shape), auxiliary_currents=currents, history=history, stages=reports, stop=stop,
                prep_seconds=prep_seconds, wall_seconds=time.perf_counter() - clock, cpu_seconds=time.process_time() - cpu,
                coefficient_tol=coefficient_tol, pr_plus=pr_plus,
                frequencies=[dict(label=f.block.label, dominant_rank=f.rec.ranks.tolist(),
                                  receiver_gram=1, receiver_eigh=len(f.rec.groups),
                                  receiver=f.rec.apply_count, receiver_rhs=f.rec.apply_rhs,
                                  receiver_adjoint=f.rec.adjoint_count, receiver_adjoint_rhs=f.rec.adjoint_rhs,
                                  **f.counts) for f in frequencies])
