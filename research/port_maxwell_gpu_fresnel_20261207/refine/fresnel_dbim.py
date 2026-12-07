"""Blind Fresnel 3-D DBIM–LM on masked complex data and the original Maxwell VIE."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import json

import numpy as np


FIT_MHZ = tuple(f for f in range(4000, 7251, 250) if f != 5250)
HELD_MHZ = (5250, 7500, 7750, 8000)
C0 = 299792458.0
LOSS_REF_MHZ = 6000.0


def _host(xp, array):
    return array if xp is np else xp.asnumpy(array)


def _sync(xp):
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()


def wave_number(frequency_mhz):
    return 2 * np.pi * frequency_mhz * 1e6 / C0


def transverse_dyadic(radius, k):
    """Transverse eigenvalue of free-space k²G at a nonzero radius."""
    return np.exp(1j * k * radius) / (4 * np.pi * radius) * (
        k**2 + 1j * k / radius - radius**-2
    )


def _basis(azimuth_deg, polar_deg):
    az, polar = np.deg2rad([azimuth_deg, polar_deg])
    sa, ca, sp, cp = np.sin(az), np.cos(az), np.sin(polar), np.cos(polar)
    return (
        np.stack((sp * ca, sp * sa, cp), axis=-1),
        np.stack((cp * ca, cp * sa, -sp), axis=-1),
        np.stack((-sa, ca, np.zeros_like(az)), axis=-1),
    )


def _dipole_columns(points, direction, polarization, radius, k):
    delta = points[None, :, :] - radius * direction[:, None, :]
    length = np.linalg.norm(delta, axis=-1)
    unit = delta / length[..., None]
    longitudinal = unit * np.einsum("mnc,mc->mn", unit, polarization)[..., None]
    inverse = 1 / length
    tail = (1j * k * inverse - inverse**2)[..., None]
    pol = polarization[:, None, :]
    return (np.exp(1j * k * length) * inverse / (4 * np.pi))[..., None] * (
        k**2 * (pol - longitudinal) + tail * (pol - 3 * longitudinal)
    )


@dataclass(frozen=True)
class FresnelGeometry:
    n: int
    width_m: float = 0.125
    tx_az_offset_deg: float = 0.0
    rx_az_offset_deg: float = 0.0
    tx_mode: str = "plane"
    radius_m: float = 1.796
    center_z_m: float = 0.0

    def __post_init__(self):
        values = (self.width_m, self.radius_m, self.tx_az_offset_deg, self.rx_az_offset_deg, self.center_z_m)
        if self.n < 1 or not np.all(np.isfinite(values)) or self.width_m <= 0:
            raise ValueError("Require a positive cube and finite Fresnel geometry")
        if self.radius_m <= abs(self.center_z_m) + np.sqrt(3) * self.width_m / 2:
            raise ValueError("Antenna radius intersects the reconstruction box")
        if self.tx_mode not in ("plane", "dipole"):
            raise ValueError("tx_mode must be plane or dipole")

    @property
    def h(self):
        return self.width_m / self.n

    @property
    def points(self):
        axis = self.h * (np.arange(self.n) - (self.n - 1) / 2)
        return np.stack(np.meshgrid(axis, axis, axis + self.center_z_m, indexing="ij"), axis=-1).reshape(-1, 3)


def _validate_keys(keys):
    if keys.ndim != 2 or keys.shape[1] != 5 or keys.dtype.kind not in "iu" or not len(keys):
        raise ValueError("Expected nonempty integer keys [MHz, Tx az, Tx polar, Rx az, polarization]")
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError("Duplicate acquisition keys")
    if (np.any(keys[:, 0] <= 0) or np.any((keys[:, [1, 3]] < 0) | (keys[:, [1, 3]] >= 360))
            or np.any((keys[:, 2] < 0) | (keys[:, 2] > 180))
            or not np.all(np.isin(keys[:, 4], (0, 1)))):
        raise ValueError("Acquisition keys outside the frequency, angle or polarization contract")


@dataclass(frozen=True)
class Instrument:
    gain_pp: complex
    gain_tp: complex
    leak_tp_from_pp: complex
    fit_weight: float
    conjugate_model: bool

    def map_wave(self, physical, pol, pure_pp=None):
        if self.conjugate_model:
            physical = physical.conj()
            if pure_pp is not None:
                pure_pp = pure_pp.conj()
        wave = physical * np.where(pol == 0, self.gain_pp, self.gain_tp)
        if pure_pp is not None:
            wave = wave + (pol == 1) * self.leak_tp_from_pp * pure_pp
        return wave


class Calibration:
    """Frozen instrument model from the independent standard."""
    def __init__(self, metadata):
        self.id = metadata["calibration_id"]
        self.observation = metadata["observation"]
        if self.observation not in ("raw_difference", "iop_processed"):
            raise ValueError("Use the raw difference or official IOP acquisition view")
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Require a calibration identifier")
        self.geometry_overrides = dict(metadata.get("geometry", {}))
        if set(self.geometry_overrides) - {"tx_az_offset_deg", "rx_az_offset_deg", "tx_mode", "radius_m"}:
            raise ValueError("Only scanner geometry is allowed in calibration")
        conjugate = metadata["conjugate_model"]
        if type(conjugate) is not bool:
            raise ValueError("conjugate_model must be boolean")
        self.by_frequency = {}
        for key, entry in metadata["by_frequency"].items():
            pp, tp = complex(*entry["gain_pp"]), complex(*entry["gain_tp"])
            leak = complex(*entry.get("leak_tp_from_pp", [0., 0.]))
            weight = float(entry.get("fit_weight", 1.0))
            if not np.all(np.isfinite((pp, tp, leak, weight))) or weight <= 0 or pp == 0:
                raise ValueError(f"Invalid complex gain or positive weight at {key} MHz")
            self.by_frequency[int(key)] = Instrument(pp, tp, leak, weight, conjugate)

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def geometry(self, n, width_m=0.125, *, center_z_m=0.0):
        return FresnelGeometry(n, width_m, **self.geometry_overrides, center_z_m=center_z_m)


@dataclass
class StateSolution:
    """Original VIE J and E from an audited solve, in [mode, 3, x, y, z] layout."""
    current: object
    total: object
    original_residual: object


@dataclass
class WaveState:
    waveform: object
    tx: object
    rx: object
    residual_max: float


class FresnelPorts:
    """Exact discrete dyadic observation, with spherical receiver-mode virtual sources."""
    def __init__(self, geometry, keys, xp=np, dtype=np.complex64):
        keys = np.asarray(keys)
        _validate_keys(keys)
        if len(np.unique(keys[:, 0])) != 1:
            raise ValueError("Port object must contain a single frequency")
        self.keys, self.geometry, self.xp = keys, geometry, xp
        self.dtype = np.dtype(dtype)
        self.frequency_mhz = int(keys[0, 0])
        self.pol = keys[:, 4]
        source_keys = keys[:, [1, 2, 4]]
        tx_keys, source_rows = np.unique(source_keys, return_inverse=True, axis=0)
        self.tx_keys = tx_keys
        self.source_rows = source_rows
        self.rx_keys, self.receive_rows = np.unique(keys[:, 3], return_inverse=True)
        self._source_rows = xp.asarray(self.source_rows)
        self._receive_rows = xp.asarray(self.receive_rows)
        self.tx_ids = tuple(("tx", *map(int, row)) for row in self.tx_keys)
        self.rx_ids = tuple(("rx", int(az), 90, 0) for az in self.rx_keys)
        k = wave_number(self.frequency_mhz)
        radius, points = geometry.radius_m, geometry.points
        scale = transverse_dyadic(radius, k)
        self.rx_scale = self.dtype.type(geometry.h**3 * scale)

        def incident(az, polar, pol, *, dipole):
            direction, phi, theta = _basis(az, polar)
            polarization = np.where(pol[:, None] == 0, phi, theta)
            if dipole:
                field = _dipole_columns(points, direction, polarization, radius, k) / scale
            else:
                phase = np.exp(-1j * k * (direction @ points.T))
                field = phase[..., None] * polarization[:, None, :]
            ordered = field.transpose(0, 2, 1).reshape(-1, 3, geometry.n, geometry.n, geometry.n)
            return xp.asarray(np.ascontiguousarray(ordered, dtype=self.dtype))

        self.tx_incident = incident(
            tx_keys[:, 0] + geometry.tx_az_offset_deg, tx_keys[:, 1], tx_keys[:, 2],
            dipole=geometry.tx_mode == "dipole",
        )
        self.rx_incident = incident(
            self.rx_keys + geometry.rx_az_offset_deg, np.full(len(self.rx_keys), 90),
            np.zeros(len(self.rx_keys)), dipole=True,
        )

    def _flat(self, field):
        return field.reshape(len(field), -1)

    def direct_wave(self, current):
        rectangle = self._flat(self.rx_incident) @ self._flat(current).T
        return self.rx_scale * rectangle[self._receive_rows, self._source_rows]

    def reciprocal_wave(self, current):
        rectangle = self._flat(current) @ self._flat(self.tx_incident).T
        return self.rx_scale * rectangle[self._receive_rows, self._source_rows]

    def _solve(self, backend, contrast, incident, mode_ids, state_tolerance):
        result = backend.solve(contrast, incident, mode_ids=mode_ids)
        residual = np.asarray(_host(self.xp, result.original_residual))
        if residual.shape != (len(incident),) or not np.all(np.isfinite(residual)):
            raise ArithmeticError("Backend must report one finite original VIE residual per mode")
        if result.current.shape != incident.shape or result.total.shape != incident.shape:
            raise ValueError("Backend state layout differs from incident layout")
        if np.min(residual) < 0 or np.max(residual) > state_tolerance:
            raise ArithmeticError(f"{self.frequency_mhz} MHz original VIE residual {np.max(residual):.3g}")
        return result, float(np.max(residual))

    def physical(self, contrast, backend, *, reciprocal=True, linearize=False,
                 cached=None, state_tolerance=1e-5):
        """Predict only the requested rows. Both transmit and receive fields are needed for Jv."""
        xp = self.xp
        zero = not bool(xp.any(contrast))
        if zero:
            return WaveState(
                xp.zeros(len(self.keys), dtype=self.dtype),
                self.tx_incident if linearize else None,
                self.rx_incident if linearize else None,
                0.0,
            )
        tx, rx, residual = None, None, 0.0
        if cached is not None:
            waveform, residual = cached.waveform, cached.residual_max
            tx = xp.asarray(cached.tx) if cached.tx is not None else None
            rx = xp.asarray(cached.rx) if cached.rx is not None else None
        elif reciprocal:
            rx, residual = self._solve(backend, contrast, self.rx_incident, self.rx_ids,
                                       state_tolerance)
            waveform = self.reciprocal_wave(rx.current)
            rx = rx.total
        else:
            tx, residual = self._solve(backend, contrast, self.tx_incident, self.tx_ids,
                                       state_tolerance)
            waveform = self.direct_wave(tx.current)
            tx = tx.total
        if linearize:
            if tx is None:
                tx_state, tx_err = self._solve(backend, contrast, self.tx_incident, self.tx_ids,
                                               state_tolerance)
                tx, residual = tx_state.total, max(residual, tx_err)
            if rx is None:
                rx_state, rx_err = self._solve(backend, contrast, self.rx_incident, self.rx_ids,
                                               state_tolerance)
                rx, residual = rx_state.total, max(residual, rx_err)
        return WaveState(waveform, tx, rx, residual)

    def jv(self, tx_total, rx_total, dcontrast):
        rectangle = self._flat(rx_total) @ self._flat(tx_total * dcontrast).T
        return self.rx_scale * rectangle[self._receive_rows, self._source_rows]

    def jh(self, tx_total, rx_total, direction):
        rectangle = self.xp.zeros((len(self.rx_keys), len(self.tx_keys)), dtype=self.dtype)
        rectangle[self._receive_rows, self._source_rows] = self.rx_scale.conjugate() * direction
        # The zero entries here are adjoint scatter-add padding, never measured data.
        pulled_back = rectangle @ self._flat(tx_total.conj())
        return (rx_total.conj() * pulled_back.reshape(rx_total.shape)).sum(axis=(0, 1))


@dataclass(frozen=True)
class LMOptions:
    steps: int = 6
    trials_per_step: int = 3
    cg_steps: int = 10
    cg_rtol: float = 0.1
    initial_damping: float = 0.05
    ridge: float = 0.001
    smoothness: float = 0.02
    eps_max: float = 8.0
    loss_max: float = 0.4
    state_tolerance: float = 1e-5
    cache_fields_on_host: bool = False
    budget_seconds: float | None = None

    def __post_init__(self):
        scalars = (self.cg_rtol, self.initial_damping, self.ridge, self.smoothness,
                   self.eps_max, self.loss_max, self.state_tolerance)
        if (not np.all(np.isfinite(scalars)) or self.steps < 0 or self.cg_steps < 1
                or self.trials_per_step < 1 or not 0 < self.cg_rtol < 1
                or min(self.initial_damping, self.state_tolerance) <= 0
                or min(self.ridge, self.smoothness, self.loss_max) < 0 or self.eps_max <= 1
                or (self.budget_seconds is not None and not 0 <= self.budget_seconds < np.inf)):
            raise ValueError("Invalid LM iteration, material, tolerance or budget settings")


@dataclass
class FitResult:
    material: np.ndarray
    fit_waveform: np.ndarray
    history: list
    stop_reason: str
    fit_seconds: float

    @property
    def epsilon_real(self):
        return 1 + self.material[0]

    @property
    def loss_at_6_ghz(self):
        return self.material[1]


class _BudgetReached(Exception):
    pass


def contrast_at(material, frequency_mhz):
    """Isotropic material with shared epsilon real and nonnegative, constant conductivity."""
    return material[0] + (1j * LOSS_REF_MHZ / frequency_mhz) * material[1]


def _cg(xp, normal, rhs, steps, rtol):
    x = xp.zeros_like(rhs)
    residual = rhs.copy()
    direction = residual.copy()
    rr = float(xp.vdot(residual, residual).real)
    target = rtol**2 * rr
    if rr == 0:
        return x, 0, 0.0
    for iteration in range(1, steps + 1):
        image = normal(direction)
        curvature = float(xp.vdot(direction, image).real)
        if not np.isfinite(curvature) or curvature <= 0:
            raise ArithmeticError("Nonpositive Gauss–Newton CG curvature")
        step = rr / curvature
        x += step * direction
        residual -= step * image
        new_rr = float(xp.vdot(residual, residual).real)
        if new_rr <= target:
            break
        direction = residual + (new_rr / rr) * direction
        rr = new_rr
    return x, iteration, np.sqrt(new_rr / float(xp.vdot(rhs, rhs).real))


class FresnelDBIM:
    """Masked, real-parameter LM with separately timed exact physical trial audits."""

    def __init__(self, geometry, calibration, backend_factory, *, xp=np, dtype=np.complex64,
                 options=LMOptions(), reciprocal=True):
        self.geometry, self.calibration = geometry, calibration
        self.backend_factory, self.xp, self.dtype = backend_factory, xp, np.dtype(dtype)
        self.rd = np.float64 if self.dtype == np.complex128 else np.float32
        self.options, self.reciprocal = options, reciprocal
        self.backends = {}
        self.calls = {"jacobian_products": 0, "adjoint_products": 0, "physical_trials": 0}

    def backend(self, frequency_mhz):
        if frequency_mhz not in self.backends:
            self.backends[frequency_mhz] = self.backend_factory(frequency_mhz, self.geometry)
        return self.backends[frequency_mhz]

    def _prior(self, material):
        n = self.geometry.n
        ridge = self.options.ridge / n**3
        smoothness = self.options.smoothness / n**3
        result = ridge * material
        if smoothness:
            for axis in range(1, 4):
                difference = self.xp.diff(material, axis=axis)
                lo = [slice(None)] * 4
                hi = lo.copy()
                lo[axis] = slice(None, -1)
                hi[axis] = slice(1, None)
                result[tuple(lo)] -= smoothness * difference
                result[tuple(hi)] += smoothness * difference
        return result

    def _fit_state(self, material, by_frequency, check_budget):
        xp = self.xp
        states = {}
        for frequency, (_, ports, _) in by_frequency.items():
            check_budget()
            contrast = contrast_at(material, frequency)
            # Air is the exact analytic solution, so creating a GPU operator is unnecessary.
            backend = self.backend(frequency) if bool(xp.any(contrast)) else None
            state = ports.physical(contrast, backend, reciprocal=self.reciprocal,
                                   state_tolerance=self.options.state_tolerance)
            if self.options.cache_fields_on_host:
                if state.rx is not None:
                    state.rx = _host(xp, state.rx)
                if state.tx is not None:
                    state.tx = _host(xp, state.tx)
            states[frequency] = state
        return states

    def fit(self, keys, waveform, *, initial=None, on_checkpoint=None, enforce_contract=True):
        """Fit from a single legal PP view. Callback sees only fully audited checkpoints."""
        keys, waveform = np.asarray(keys), np.asarray(waveform)
        _validate_keys(keys)
        frequencies = tuple(map(int, np.unique(keys[:, 0])))
        if np.any(keys[:, 4] != 0) or (enforce_contract and frequencies != FIT_MHZ):
            raise ValueError("Fit requires PP only, with precisely the 13 legal Fresnel frequencies")
        if waveform.shape != (len(keys),) or not np.iscomplexobj(waveform) or not np.all(np.isfinite(waveform)):
            raise ValueError("Require a finite complex waveform matching the fit keys")
        xp, options = self.xp, self.options
        started = perf_counter()
        deadline = np.inf if options.budget_seconds is None else started + options.budget_seconds

        def check_budget():
            if perf_counter() >= deadline:
                raise _BudgetReached

        by_frequency = {}
        norm2 = 0.0
        for frequency in frequencies:
            positions = np.flatnonzero(keys[:, 0] == frequency)
            instrument = self.calibration.by_frequency[frequency]
            norm2 += instrument.fit_weight**2 * np.vdot(waveform[positions], waveform[positions]).real
            ports = FresnelPorts(self.geometry, keys[positions], xp, self.dtype)
            by_frequency[frequency] = positions, ports, instrument
        norm = np.sqrt(norm2) if norm2 else 1.0
        observed = xp.asarray(waveform, dtype=self.dtype)
        box = xp.asarray([options.eps_max - 1, options.loss_max], dtype=self.rd)[:, None, None, None]
        shape = (2,) + (self.geometry.n,) * 3
        material = xp.zeros(shape, dtype=self.rd) if initial is None else xp.asarray(initial, dtype=self.rd).copy()
        if (material.shape != shape or not bool(xp.all(xp.isfinite(material)))
                or bool(xp.any(material < 0)) or bool(xp.any(material > box))):
            raise ValueError("Common initial material is outside the finite fixed material box")

        def normalized(states, candidate):
            prediction = xp.empty(len(keys), dtype=self.dtype)
            weighted_residual = {}
            data_cost = 0.0
            for frequency, (positions, _, instrument) in by_frequency.items():
                z = states[frequency].waveform
                if instrument.conjugate_model:
                    z = z.conj()
                predicted = self.dtype.type(instrument.gain_pp) * z
                prediction[positions] = predicted
                weighted = (predicted - observed[positions]) * (instrument.fit_weight / norm)
                weighted_residual[frequency] = weighted
                data_cost += float(xp.vdot(weighted, weighted).real)
            if not np.isfinite(data_cost):
                raise ArithmeticError("Nonfinite original acquisition waveform")
            prior_cost = float(xp.vdot(candidate, self._prior(candidate)).real)
            return 0.5 * (data_cost + prior_cost), data_cost, prediction, weighted_residual

        history = []

        def checkpoint(stage, data_cost, objective, states, current, prediction):
            _sync(xp)
            event = {
                "event": stage, "fit_objective": objective,
                "weighted_fit_relative_l2": float(np.sqrt(data_cost)) if norm2 else None,
                "original_vie_residual_max": max(state.residual_max for state in states.values()),
                "elapsed_s": perf_counter() - started,
                "counts": self.calls.copy(),
            }
            history.append(event)
            if on_checkpoint is not None:
                on_checkpoint(_host(xp, current).copy(), _host(xp, prediction).copy(), dict(event))

        # The analytic air state is always eligible, including at a zero-time budget.
        initial_check = (lambda: None) if not bool(xp.any(material)) else check_budget
        states = self._fit_state(material, by_frequency, initial_check)
        value, data_cost, prediction, residuals = normalized(states, material)
        checkpoint("initial", data_cost, value, states, material, prediction)
        damping = None
        stop = "iteration_limit"
        try:
            for step in range(options.steps):
                check_budget()
                linearization_started = perf_counter()
                linearization_residual_max = 0.0
                fields = {}
                for frequency, (_, ports, _) in by_frequency.items():
                    check_budget()
                    contrast = contrast_at(material, frequency)
                    backend = self.backend(frequency) if bool(xp.any(contrast)) else None
                    state = ports.physical(
                        contrast, backend, reciprocal=self.reciprocal, linearize=True,
                        cached=states[frequency],
                        state_tolerance=options.state_tolerance,
                    )
                    linearization_residual_max = max(linearization_residual_max, state.residual_max)
                    if options.cache_fields_on_host:
                        fields[frequency] = _host(xp, state.tx), _host(xp, state.rx)
                    else:
                        fields[frequency] = state.tx, state.rx
                _sync(xp)
                history.append({
                    "event": "linearization", "step": step,
                    "field_seconds": perf_counter() - linearization_started,
                    "original_vie_residual_max": linearization_residual_max,
                })

                def transfer(frequency):
                    tx, rx = fields[frequency]
                    return xp.asarray(tx), xp.asarray(rx)

                def pull(ports, tx, rx, direction, gain, conjugate):
                    self.calls["adjoint_products"] += 1
                    physical_direction = gain * direction.conj() if conjugate else gain.conjugate() * direction
                    return ports.jh(tx, rx, physical_direction)

                gradient = self._prior(material)
                for frequency, (_, ports, instrument) in by_frequency.items():
                    check_budget()
                    tx, rx = transfer(frequency)
                    gain = self.dtype.type(instrument.gain_pp * instrument.fit_weight / norm)
                    row = pull(ports, tx, rx, residuals[frequency], gain, instrument.conjugate_model)
                    gradient[0] += row.real
                    gradient[1] += (LOSS_REF_MHZ / frequency) * row.imag
                free = (box > 0) & ((material > 0) | (gradient < 0)) & ((material < box) | (gradient > 0))
                rhs = -gradient * free
                rr = float(xp.vdot(rhs, rhs).real)
                if not np.isfinite(rr):
                    raise ArithmeticError("Nonfinite projected gradient")
                if rr <= np.finfo(self.rd).tiny:
                    stop = "projected_stationary"
                    break

                def normal(direction):
                    result = self._prior(direction)
                    for frequency, (_, ports, instrument) in by_frequency.items():
                        check_budget()
                        tx, rx = transfer(frequency)
                        gain = self.dtype.type(instrument.gain_pp * instrument.fit_weight / norm)
                        row = ports.jv(tx, rx, contrast_at(direction, frequency))
                        self.calls["jacobian_products"] += 1
                        if instrument.conjugate_model:
                            row = row.conj()
                        back = pull(ports, tx, rx, gain * row, gain, instrument.conjugate_model)
                        result[0] += back.real
                        result[1] += (LOSS_REF_MHZ / frequency) * back.imag
                    return result * free

                if damping is None:
                    scale = float(xp.vdot(rhs, normal(rhs)).real) / rr
                    damping = options.initial_damping * max(scale, np.finfo(self.rd).eps)
                accepted = False
                for attempt in range(options.trials_per_step):
                    check_budget()
                    cg_start = perf_counter()
                    direction, iterations, cg_residual = _cg(
                        xp, lambda p: normal(p) + damping * p, rhs, options.cg_steps, options.cg_rtol,
                    )
                    cg_seconds = perf_counter() - cg_start
                    trial = xp.clip(material + direction, 0, box)
                    event = {"event": "trial", "step": step, "attempt": attempt,
                             "damping": damping, "cg_iterations": iterations,
                             "cg_relative_residual": cg_residual, "cg_seconds": cg_seconds}
                    audit_start = perf_counter()
                    self.calls["physical_trials"] += 1
                    try:
                        trial_states = self._fit_state(trial, by_frequency, check_budget)
                        trial_value, trial_cost, trial_prediction, trial_residuals = normalized(trial_states, trial)
                        event["fit_objective"] = trial_value
                        event["original_vie_residual_max"] = max(state.residual_max for state in trial_states.values())
                    except ArithmeticError as error:
                        trial_value = np.inf
                        event["reject_reason"] = str(error)
                    except _BudgetReached:
                        event["reject_reason"] = "time_budget_in_original_audit"
                        event["accepted"] = False
                        event["audit_seconds"] = perf_counter() - audit_start
                        history.append(event)
                        raise
                    event["audit_seconds"] = perf_counter() - audit_start
                    if perf_counter() >= deadline:
                        event["reject_reason"] = "time_budget_after_original_audit"
                        event["accepted"] = False
                        history.append(event)
                        raise _BudgetReached
                    event["accepted"] = trial_value < value
                    history.append(event)
                    if event["accepted"]:
                        material, states, value, data_cost = trial, trial_states, trial_value, trial_cost
                        prediction, residuals = trial_prediction, trial_residuals
                        damping *= 0.5
                        checkpoint("accepted", data_cost, value, states, material, prediction)
                        accepted = True
                        break
                    damping *= 4.0
                if not accepted:
                    stop = "no_audited_lm_decrease"
                    break
        except _BudgetReached:
            stop = "time_budget"
        except ArithmeticError as error:
            history.append({"event": "solver_stop", "reason": str(error)})
            stop = "original_state_or_linear_solve_failure"
        _sync(xp)
        return FitResult(_host(xp, material), _host(xp, prediction), history, stop, perf_counter() - started)

    def predict(self, material, keys, *, enforce_contract=True):
        """Predict the requested held keys in acquisition order and original physical units."""
        keys = np.asarray(keys)
        _validate_keys(keys)
        legal = (np.isin(keys[:, 0], HELD_MHZ)
                 | (np.isin(keys[:, 0], FIT_MHZ) & (keys[:, 4] == 1)))
        if enforce_contract and not np.all(legal):
            raise ValueError("Prediction design includes unused or fit-only Fresnel channels")
        material = self.xp.asarray(material, dtype=self.rd)
        if material.shape != (2,) + (self.geometry.n,) * 3 or not bool(self.xp.all(self.xp.isfinite(material))):
            raise ValueError("Prediction requires a finite, frequency-shared material grid")
        waveform = np.empty(len(keys), dtype=self.dtype)
        per_frequency = []
        for frequency in np.unique(keys[:, 0]):
            started = perf_counter()
            f = int(frequency)
            positions = np.flatnonzero(keys[:, 0] == f)
            batch = keys[positions]
            instrument = self.calibration.by_frequency[f]
            original_positions = np.arange(len(batch))
            augmented_positions = None
            if instrument.leak_tp_from_pp and np.any(batch[:, 4] == 1):
                pp_keys = batch.copy()
                pp_keys[:, 4] = 0
                batch, inverse = np.unique(np.concatenate((batch, pp_keys)), axis=0, return_inverse=True)
                original_positions, augmented_positions = np.split(inverse, 2)
            ports = FresnelPorts(self.geometry, batch, self.xp, self.dtype)
            contrast = contrast_at(material, f)
            backend = self.backend(f) if bool(self.xp.any(contrast)) else None
            state = ports.physical(contrast, backend, reciprocal=self.reciprocal,
                                   state_tolerance=self.options.state_tolerance)
            physical = _host(self.xp, state.waveform)
            extra = physical[augmented_positions] if augmented_positions is not None else None
            waveform[positions] = instrument.map_wave(physical[original_positions], keys[positions, 4], extra)
            _sync(self.xp)
            per_frequency.append({"frequency_MHz": f, "rows": len(positions),
                                  "virtual_receive_modes": len(ports.rx_keys) if self.reciprocal else 0,
                                  "transmit_modes": len(ports.tx_keys) if not self.reciprocal else 0,
                                  "original_vie_residual_max": state.residual_max,
                                  "elapsed_s": perf_counter() - started})
        if not np.all(np.isfinite(waveform)):
            raise ArithmeticError("Original Maxwell prediction is nonfinite")
        return waveform, per_frequency


def load_online(online, target_id, calibration):
    """Read only the explicitly named online view and whitelist both packet schemas."""
    online = Path(online)
    if target_id not in {"target-01", "target-02", "target-03"}:
        raise ValueError("Expected the sealed anonymous target identifier")
    observation = (online / "fit_observation.txt").read_text(encoding="utf-8").strip()
    if observation != calibration.observation:
        raise ValueError("Calibration and fit acquisition views differ")
    with np.load(online / f"{target_id}_fit.npz", allow_pickle=False) as packet:
        if set(packet.files) != {"keys", "waveform"}:
            raise ValueError("Fit packet contains fields outside the online contract")
        keys, waveform = packet["keys"], packet["waveform"]
    with np.load(online / f"{target_id}_predict_keys.npz", allow_pickle=False) as packet:
        if set(packet.files) != {"keys"}:
            raise ValueError("Prediction packet may contain geometry keys only")
        design = packet["keys"]
    _validate_keys(keys)
    _validate_keys(design)
    fit_geometry = np.all(np.isin(keys[:, 1], np.arange(0, 360, 40))) and np.all(
        np.isin(keys[:, 2], np.arange(30, 151, 15))
    ) and np.all(np.isin(keys[:, 3], np.arange(0, 360, 10)))
    if not fit_geometry or np.any(keys[:, 4] != 0) or tuple(np.unique(keys[:, 0])) != FIT_MHZ:
        raise ValueError("Fit packet must use the frozen Fresnel scanner and fit frequencies")
    grouped, counts = np.unique(design[:, [0, 4]], axis=0, return_counts=True)
    expected = {(f, 1) for f in FIT_MHZ} | {(f, pol) for f in HELD_MHZ for pol in (0, 1)}
    if set(map(tuple, grouped)) != expected or not np.all(counts == 2187):
        raise ValueError("Prediction design must contain all five full held channel groups")
    return keys, waveform, design


def save_predictions(path, keys, waveform):
    """Atomically seal the existing fresnel_score.py keys and waveform contract."""
    keys, waveform = np.asarray(keys), np.asarray(waveform)
    _validate_keys(keys)
    if waveform.shape != (len(keys),) or not np.iscomplexobj(waveform) or not np.all(np.isfinite(waveform)):
        raise ValueError("Need a finite complex value for every requested prediction key")
    path = Path(path)
    pending = path.with_name(path.name + ".part")
    with pending.open("wb") as stream:
        np.savez(stream, keys=keys, waveform=waveform)
    pending.replace(path)
