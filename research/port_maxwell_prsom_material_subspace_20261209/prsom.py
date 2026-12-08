"""Data-anchored PR-SOM on the same material state and RF audit as the baselines."""

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr, svd
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from backend_fit import SPLIT_RANKS, STATE_WEIGHT, Deadline, fourier_basis, receiver_split


MODES = ("prsom", "prsom_closed", "prsom_fourier")


class WallLimit(Exception):
    """The next operation would run after the shared deadline."""


def relative_norm(numerator, denominator):
    return float(np.linalg.norm(numerator) / max(np.linalg.norm(denominator), 1e-30))


@dataclass(frozen=True)
class PortGeometry:
    """The same physical driven operator with a measured-port term factored out."""

    band: object
    feedback: np.ndarray
    open_apply: object

    def apply(self, current, check, *, closed=False):
        values = np.empty_like(current)
        for first in range(0, current.shape[1], 8):
            check()
            part = slice(first, first + 8)
            operation = self.band.apply_green if closed else self.open_apply
            values[:, part] = operation(current[:, part])
        check()
        return values


def vector_geometry(band):
    """Leave the unobserved termination in the background Green operator."""
    d = band.active_drive
    feedback = np.linalg.solve(band.u_background.T, band.drive.T).T
    remainder = band.all_drive - d @ np.linalg.solve(band.u_background, d.T)
    # In PEC the whole array is active. In TE the Schur remainder has only
    # its hidden-hidden block. Apply only that block.
    hidden = np.setdiff1d(np.arange(len(band.all_drive)), band.active)
    hidden_drive = band.open_drive[:, hidden] @ remainder[np.ix_(hidden, hidden)]
    hidden_receiver = band.open_receiver[hidden]

    def opened(current):
        band.interaction_counts["prsom_open_green_calls"] += 1
        band.interaction_counts["prsom_open_green_rhs"] += current.shape[1]
        field = band.open_green(current)
        if hidden.size:
            field -= hidden_drive @ (hidden_receiver @ current)
        return field

    return PortGeometry(band, feedback, opened)


def born_anchor(geometries, decoded, material, low, high, check):
    """Smooth a nonnegative adjoint of the legal decoded port increments."""
    band = geometries[0].band
    anchor = np.zeros_like(material)
    isotropic = band.n_iso
    for geometry, increment in zip(geometries, decoded, strict=True):
        check()
        b = geometry.band
        energy = np.linalg.norm(b.rx) * np.linalg.norm(b.drive)
        weighted = b.rx.conj().T @ increment
        anchor += b.material_gradient(material, b.drive, weighted) / max(energy**2, 1e-30)
    positive = anchor[:isotropic].reshape(band.material_shape).clip(min=0.)
    positive = gaussian_filter(positive, sigma=1.15, mode="nearest").ravel()
    anchor.fill(0.)
    if positive.max() <= 1e-30:
        anchor[:isotropic] = .05 * high[:isotropic]
        return anchor

    anchor[:isotropic] = positive / positive.max()
    numerator, denominator = 0., 0.
    for geometry, increment in zip(geometries, decoded, strict=True):
        check()
        b = geometry.band
        response = b.rx @ b.material_apply(anchor, b.drive)
        scale = max(np.linalg.norm(increment)**2, 1e-30)
        numerator += np.vdot(response, increment).real / scale
        denominator += np.vdot(response, response).real / scale
    scale = max(numerator / max(denominator, 1e-30), .05 * np.max(high[:isotropic]))
    return np.clip(anchor * scale, low, high)


def rank_stage(iteration, rank):
    return min(rank, SPLIT_RANKS[min((iteration - 1) // 4, len(SPLIT_RANKS) - 1)])


class CurrentSpace:
    """Fix the measured current coordinates and expand their physical complement."""

    def __init__(self, geometry, increment, state_weight, n_bands, mode, check):
        self.geometry, self.band, self.mode = geometry, geometry.band, mode
        self.check = check
        b = self.band
        left, singular, right = svd(b.rx, full_matrices=False, check_finite=False)
        cutoff = np.finfo(float).eps * max(b.rx.shape) * singular[0]
        self.received = right[singular > cutoff].conj().T
        # The baseline cutoff limits noise in the measured affine origin.
        # The structural projector uses every resolved row of R.
        det_left, det_sigma, self.visible = receiver_split(b.rx)
        self.origin = self.visible @ ((det_left.conj().T @ increment) / det_sigma[:, None])
        self.origin_ports = b.rx @ self.origin
        self.decoded_mismatch = relative_norm(self.origin_ports - increment, increment)
        self.affine_drive = b.drive + self.geometry.feedback @ self.origin_ports
        if mode == "prsom_closed":
            self.field_offset = b.drive + geometry.apply(self.origin, check, closed=True)
        else:
            self.field_offset = self.affine_drive + geometry.apply(self.origin, check)
        self.weight = state_weight / (n_bands * b.drive.shape[1])
        self.weight /= np.maximum(np.sum(abs(b.drive)**2, axis=0), 1e-30)
        self.basis = np.empty((b.dof, 0), complex)
        self.green_basis = np.empty_like(self.basis)
        self.current = self.origin
        self.field = self.field_offset
        self.coefficients = np.empty((0, b.drive.shape[1]), complex)
        self.current_material = np.empty(0)
        self.mask_index = 0
        self.seed_count = 0
        self.fourier_count = 0
        self.krylov_count = 0
        self.local_count = 0
        self.current_change = None
        self.fourier_examined = 0
        self.closure_test = self.audit_closure()

    def audit_closure(self):
        """Verify the factorization against both an affine and a generic direction."""
        b = self.band
        direction = np.arange(b.dof, dtype=float)
        probe = (np.cos(.032 * direction) + 1j * np.sin(.037 * direction))[:, None]
        bundle = np.column_stack((self.origin[:, :1], probe))
        closed = self.geometry.apply(bundle, self.check, closed=True)
        opened = self.geometry.apply(bundle, self.check)
        rebuilt = opened + self.geometry.feedback @ (b.rx @ bundle)
        return relative_norm(rebuilt - closed, closed)

    def project(self, values):
        values = values - self.received @ (self.received.conj().T @ values)
        if self.basis.shape[1]:
            values -= self.basis @ (self.basis.conj().T @ values)
        return values

    def append(self, candidates, wanted):
        self.check()
        if not candidates.shape[1] or wanted <= 0:
            return 0
        norm = np.linalg.norm(candidates, axis=0)
        candidates = self.project(candidates)
        keep = np.linalg.norm(candidates, axis=0) > 1e-9 * max(norm.max(), 1e-30)
        if not keep.any():
            return 0
        candidates = candidates[:, keep] / norm[keep]
        vectors, triangular, _ = qr(candidates, mode="economic", pivoting=True, check_finite=False)
        pivots = np.abs(triangular.diagonal())
        size = min(wanted, int(np.count_nonzero(pivots > 1e-8 * pivots[0])))
        if not size:
            return 0
        # QR of a nearly dependent block can leak into a previously accepted
        # direction. Orthogonalize again before applying the Green operator.
        vectors, _ = qr(self.project(vectors[:, :size]), mode="economic", check_finite=False)
        image = self.geometry.apply(vectors, self.check, closed=self.mode == "prsom_closed")
        self.basis = np.column_stack((self.basis, vectors))
        self.green_basis = np.column_stack((self.green_basis, image))
        self.coefficients = np.pad(self.coefficients, ((0, size), (0, 0)))
        return size

    def localized_incident(self, material, count):
        b = self.band
        incident = b.spatial_read(b.material_apply(material, self.affine_drive))
        if np.linalg.norm(incident) <= 1e-30:
            incident = b.spatial_read(self.affine_drive)
        axes = np.meshgrid(*(np.linspace(0., 1., n) for n in b.grid_shape), indexing="ij")
        locations = np.column_stack([axis.ravel() for axis in axes])
        nodes = 3 if len(b.grid_shape) == 2 else 2
        centers = np.meshgrid(*(np.linspace(.12, .88, nodes) for _ in b.grid_shape), indexing="ij")
        locations_of_centers = np.column_stack([center.ravel() for center in centers])
        windows = np.exp(-np.sum((locations[:, None] - locations_of_centers)**2, axis=-1) / (2 * .24**2))
        seed_fields = []
        for index in range(self.mask_index, self.mask_index + count):
            component, quotient = index % b.components, index // b.components
            region, source = quotient % windows.shape[1], (quotient // windows.shape[1]) % b.drive.shape[1]
            field = np.zeros((b.spatial, b.components, 1), complex)
            field[:, component, 0] = windows[:, region] * incident[:, component, source]
            seed_fields.append(b.spatial_write(field))
        self.mask_index += count
        return np.column_stack(seed_fields)

    def expand(self, requested_rank, material, anchor):
        target = min(requested_rank, self.band.dof - self.received.shape[1])
        if target <= self.basis.shape[1]:
            return
        b = self.band
        if self.mode == "prsom_fourier":
            self.fill_with_fourier(target)
            return
        material = .75 * material + .25 * anchor if np.any(material) else anchor
        if self.basis.shape[1] == 0:
            first = b.material_apply(material, self.affine_drive)
            self.seed_count += self.append(first, min(first.shape[1], target))
        for _ in range(4):
            missing = target - self.basis.shape[1]
            if missing <= 0:
                break
            local = self.localized_incident(material, min(24, max(8, (missing + 1) // 2)))
            room = max(1, (missing + 1) // 2)
            self.local_count += self.append(local, room)
            missing = target - self.basis.shape[1]
            if missing <= 0 or not self.green_basis.shape[1]:
                continue
            fields = self.green_basis[:, -min(24, missing + 4):]
            self.krylov_count += self.append(b.material_apply(material, fields), missing)
        if self.basis.shape[1] < target:
            self.fill_with_fourier(target)

    def fill_with_fourier(self, target):
        while self.basis.shape[1] < target and self.fourier_examined < self.band.dof:
            needed = target - self.basis.shape[1]
            tested = min(self.band.dof, self.fourier_examined + needed)
            modes = fourier_basis(self.band, tested)[:, self.fourier_examined:]
            self.fourier_count += self.append(modes, needed)
            self.fourier_examined = tested

    def update_current(self, material):
        self.check()
        old = self.current
        b = self.band
        tangent = self.basis - b.material_apply(material, self.green_basis)
        rhs = b.material_apply(material, self.field_offset) - self.origin
        h = tangent.conj().T
        gram = h @ tangent
        if gram.size:
            scale = np.max(gram.diagonal().real)
            gram.flat[::len(gram) + 1] += max(1e-11 * scale, 1e-30)
            factored = cho_factor(gram, check_finite=False)
            self.coefficients = cho_solve(factored, h @ rhs, check_finite=False)
        self.current = self.origin + self.basis @ self.coefficients
        self.field = self.field_offset + self.green_basis @ self.coefficients
        self.current_material = material.copy()
        self.check()
        self.current_change = relative_norm(self.current - old, self.current)

    def material_objective(self, material):
        defect = self.current - self.band.material_apply(material, self.field)
        dual = defect * self.weight
        return .5 * np.vdot(defect, dual).real, -self.band.material_gradient(material, self.field, dual)

    def statistics(self):
        b = self.band
        receiver_on_basis = b.rx @ self.basis
        return {
            "ambiguous_rank": int(self.basis.shape[1]),
            "receiver_deterministic_rank": int(self.visible.shape[1]),
            "receiver_projected_rank": int(self.received.shape[1]),
            "receiver_remaining_ratio": relative_norm(receiver_on_basis, b.rx),
            "feedback_on_basis_ratio": relative_norm(self.geometry.feedback @ receiver_on_basis, self.green_basis),
            "split_closure_relative": self.closure_test,
            "decoded_mismatch": self.decoded_mismatch,
            "source_seed_count": self.seed_count,
            "localized_count": self.local_count,
            "krylov_count": self.krylov_count,
            "fourier_count": self.fourier_count,
        }

    def diagnostics(self):
        return {
            "basis": self.basis,
            "visible": self.visible,
            "receiver_row_basis": self.received,
            "origin": self.origin,
            "origin_ports": self.origin_ports,
            "drive": self.band.drive,
            "affine_drive": self.affine_drive,
            "feedback": self.geometry.feedback,
            "receiver": self.band.rx,
            "current": self.current,
            "coefficients": self.coefficients,
            "current_material": self.current_material,
        }


def _fit(geometries, decoded, material, low, high, prior, check, iterations,
         mode, rank, state_weight, audit):
    if mode not in MODES:
        raise ValueError(f"Unknown PR-SOM mode {mode!r}")
    if not 1 <= rank <= SPLIT_RANKS[-1]:
        raise ValueError(f"Rank must be between 1 and {SPLIT_RANKS[-1]}")
    selected = []
    spaces = []
    anchor = None
    timings = dict(anchor_s=0., basis_s=0., current_s=0., material_s=0., audit_s=0.)
    stop, error = "iteration limit", None
    attempted, finished, rejected, improved = 0, 0, 0, 0
    bounds = list(zip(low, high, strict=True))

    @contextmanager
    def charge(stage):
        start = perf_counter()
        try:
            yield
        finally:
            timings[stage] += perf_counter() - start

    try:
        with charge("anchor_s"):
            anchor = born_anchor(geometries, decoded, material, low, high, check)
        with charge("basis_s"):
            for entry, increment in zip(geometries, decoded, strict=True):
                spaces.append(CurrentSpace(entry, increment, state_weight, len(geometries), mode, check))
        previous = None
        for iteration in range(1, iterations + 1):
            check()
            limit = rank_stage(iteration, rank)
            if limit != previous:
                with charge("basis_s"):
                    for space in spaces:
                        space.expand(limit, material, anchor)
                previous = limit
            with charge("current_s"):
                for space in spaces:
                    space.update_current(material)

            def material_loss(candidate):
                check()
                value, gradient = prior(candidate)
                for space in spaces:
                    local_value, local_gradient = space.material_objective(candidate)
                    value += local_value
                    gradient += local_gradient
                return value, gradient

            with charge("material_s"):
                result = minimize(material_loss, material, method="L-BFGS-B", jac=True, bounds=bounds,
                                  options={"maxiter": 7, "maxls": 12, "gtol": 1e-7, "ftol": 1e-9})
            material = result.x
            details = {"basis": [space.statistics() for space in spaces],
                       "coefficient_step": [space.current_change for space in spaces],
                       "auxiliary_material_status": int(result.status)}
            attempted += 1
            with charge("audit_s"):
                accepted = audit(material, iteration, details)
            if accepted is None:
                rejected += 1
                continue
            finished += 1
            if accepted:
                improved += 1
                selected = [space.diagnostics() for space in spaces]
    except (WallLimit, Deadline):
        stop = "wall limit"
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        stop, error = "solver error", f"{type(exc).__name__}: {exc}"
    diagnostics = {
        "anchor": anchor,
        "bases": [space.diagnostics() for space in spaces],
        "selected_bases": selected,
    }
    metadata = {"stop": stop, "error": error, "iterations_audited": finished,
                "audit_attempts": attempted, "rejected_original_states": rejected,
                "improving_original_audits": improved,
                "rank_cap": rank, "basis": [space.statistics() for space in spaces],
                "timing": timings}
    return metadata, diagnostics


def prsom_fit(objective, material, initial, iterations, *, mode="prsom", rank=128, deadline=None):
    """Fit the full TE/PEC backend with deadline-paid original-model incumbent audits.

    Deadlines are absolute perf_counter times. Diagnostics contain physical
    grid current arrays under 'bases' and 'selected_bases', independently of
    the JSON-safe trace and metadata. Projection scoring uses basis, origin
    and visible from the same band and iteration.
    """
    if deadline is None:
        deadline = objective.clock.start + objective.clock.seconds

    def check():
        if perf_counter() >= deadline:
            raise WallLimit
        objective.clock.check()

    if objective.best is None:
        objective.audit(material, initial, 0)
    earlier = initial

    def audit(candidate, iteration, details):
        nonlocal earlier
        check()
        try:
            result = objective.trial(candidate, earlier)
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            objective.trace.append({"iteration": iteration, "wall_s": objective.clock.elapsed(),
                                    "selected": False, "rejected_state": str(exc), **details})
            return None
        check()
        objective.audit(candidate, result, iteration, **details)
        earlier = result
        return bool(objective.trace[-1]["selected"])

    def prior(candidate):
        value, gradient, _ = objective.prior.evaluate(candidate, derivative=True)
        return value, gradient

    geometries = [vector_geometry(band) for band in objective.bands]
    decoded = [objective.observation.native_increment_band(k) for k in range(len(geometries))]
    metadata, diagnostics = _fit(geometries, decoded, material, objective.low, objective.high,
                                 prior, check, iterations, mode, rank, STATE_WEIGHT, audit)
    return objective.best[0].copy(), metadata, diagnostics


class TMBand:
    """Scalar physical currents and a rectangular real/imaginary material box."""

    components = 1

    def __init__(self, block, shape):
        self.block = block
        self.drive = block.B
        self.rx = block.S_rx
        self.grid_shape = self.material_shape = tuple(shape)
        self.n_iso = self.spatial = self.dof = self.drive.shape[0]

    def apply_green(self, current):
        return self.block.apply_G(current)

    def spatial_read(self, values):
        return values.reshape(self.spatial, 1, -1)

    def spatial_write(self, values):
        return values.reshape(self.spatial, -1)

    def material(self, material):
        return material[:self.dof] + 1j * material[self.dof:]

    def material_apply(self, material, field):
        return self.material(material)[:, None] * field

    def material_gradient(self, material, field, covector):
        gradient = np.sum(covector * field.conj(), axis=1)
        return np.r_[gradient.real, gradient.imag]


def tm_geometry(band, reference_block, link, shift, fit_ports):
    """Keep the RF feedback inaccessible to the masked raw-wave ports in G_0."""
    a = np.linalg.inv(link.D + shift)
    wave_coupling = link.T[fit_ports]
    gain = wave_coupling @ a
    u = gain @ wave_coupling.T
    feedback = np.linalg.solve(u.T, band.drive.T).T
    remainder = a - gain.T @ np.linalg.solve(u, gain)
    open_drive = reference_block.B @ remainder

    def opened(current):
        counts = band.block.counts
        counts["prsom_open_green_calls"] = counts.get("prsom_open_green_calls", 0) + 1
        counts["prsom_open_green_rhs"] = counts.get("prsom_open_green_rhs", 0) + current.shape[1]
        return reference_block.apply_G(current) - open_drive @ (reference_block.S_rx @ current)

    return PortGeometry(band, feedback, opened)


def prsom_fit_tm(history, reference_block, link, shift, fit_ports, measured,
                  initial=None, iterations=None, *, mode="prsom", rank=128, deadline=None):
    """Use the existing masked TM physical state and raw-wave History audits.

    Pass the unmasked latent reference block from prepared_front and its RF
    link, plus the exact masked physical block already held by History. The
    first result and the diagnostic anchor are complex on the TM grid.
    """
    from graft_solvers import Deadline as TMDeadline
    from port_maxwell_block import StateNearResonance, StateToleranceNotMet

    band = TMBand(history.block, history.prior.shape)
    if deadline is None:
        deadline = history.budget.start + history.budget.wall_seconds
    if iterations is None:
        iterations = history.budget.iterations
    if initial is None:
        initial = np.zeros(band.dof, complex)
    initial = np.asarray(initial).ravel()

    def check():
        if perf_counter() >= deadline:
            raise WallLimit
        try:
            history.budget.check()
        except TMDeadline as exc:
            raise WallLimit from exc

    def audit(candidate, iteration, details):
        check()
        phase = min((iteration - 1) // 4, len(SPLIT_RANKS) - 1) if iteration else -2
        try:
            result = history.audit(band.material(candidate), None, iteration, phase)
        except TMDeadline as exc:
            raise WallLimit from exc
        except (StateNearResonance, StateToleranceNotMet, np.linalg.LinAlgError) as exc:
            history.points.append({"iteration": iteration, "wall_seconds": history.budget.elapsed(),
                                   "selected": False, "rejected_state": str(exc), **details})
            return None
        selected = history.best is result
        history.points[-1].update(details, selected=selected)
        return selected

    def prior(candidate):
        contrast = band.material(candidate)
        gradient = history.prior._lagged_laplacian(contrast) @ contrast
        return history.prior.value(contrast), np.r_[gradient.real, gradient.imag]

    packed = np.r_[initial.real, initial.imag]
    if history.best is None:
        audit(packed, 0, {})
    geometry = tm_geometry(band, reference_block, link, shift, np.asarray(fit_ports))
    decoded = np.asarray(measured) - history.block.absolute_background
    low = np.zeros_like(packed)
    high = np.repeat(history.limits, band.dof)
    metadata, diagnostics = _fit(
        [geometry], [decoded], packed, low, high, prior, check,
        iterations, mode, rank, history.state_penalty * band.drive.shape[1], audit,
    )
    if diagnostics["anchor"] is not None:
        diagnostics["anchor"] = band.material(diagnostics["anchor"])
    for entry in diagnostics["bases"] + diagnostics["selected_bases"]:
        if entry["current_material"].size:
            entry["current_material"] = band.material(entry["current_material"])
    return history.best.chi.copy(), metadata, diagnostics
