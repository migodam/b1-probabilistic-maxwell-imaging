"""Port–Maxwell state operators on the existing independent TE and PEC rigs.

Only rig definitions are imported here. Case materials and the holdout packets
are intentionally absent from this module.
"""

from collections import Counter
from contextlib import contextmanager
from copy import copy
from functools import lru_cache
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
from scipy import sparse


STUDY = Path(__file__).resolve().parents[1] / "port_maxwell_wideband_blind_20261208"
TRAIN_BANDS = ("T88", "T100", "T112")


@contextmanager
def source_modules(subdirectory):
    path = str(STUDY / subdirectory)
    sys.path.insert(0, path)
    try:
        yield
    finally:
        sys.path.remove(path)


@lru_cache(maxsize=5)
def te_grid(n, f, model):
    with source_modules("te"):
        electric = import_module("vie").Electric(n, f, "te", drop=model == "drop_long")
        rig = import_module("rig")
    if model == "point":
        from point_fields import replace_te_aperture

        replace_te_aperture(electric)
    return electric, rig


@lru_cache(maxsize=5)
def pec_grid(n, gap, loss, reference, fixed_tuner, block, exact_port, scheme, model):
    with source_modules("em"):
        models = import_module("blind_models")
        array = models.make_array(gap=gap, loss=loss, reference=reference)
        if model == "point":
            fixture, _ = pec_grid(n, gap, loss, reference, fixed_tuner, block, exact_port, scheme, "full")
            fixture = copy(fixture)
            green = import_module("pec_vie").green_at(fixture.frequency, models.EPS_BACKGROUND)
            from point_fields import replace_3d_aperture

            replace_3d_aperture(fixture, green)
        else:
            fixture = import_module("acquisition").make_fixture(
                n, array, block, scheme, workers=1, fixed_tuner=fixed_tuner, exact_port=exact_port)
    return fixture, models


def grid_edges(shape):
    grid = np.arange(np.prod(shape)).reshape(shape)
    low, high = [], []
    for direction in range(len(shape)):
        ordered = np.moveaxis(grid, direction, 0)
        low.append(ordered[:-1].ravel())
        high.append(ordered[1:].ravel())
    return np.concatenate(low), np.concatenate(high)


class BandState:
    """Exact conversion from open-current fields to active-voltage fields.

    In TE the same native hidden termination is absorbed before doing the
    Schur reduction. The active shunt array remains part of the readout.
    """

    def port_reduction(self, z_background, active, hidden_admittance=None):
        self.z_background = np.asarray(z_background, dtype=complex)
        self.active = np.asarray(active, dtype=int)
        n = len(self.z_background)
        mod = self.z_background.copy()
        if hidden_admittance is not None:
            hidden = np.setdiff1d(np.arange(n), self.active)
            mod[np.ix_(hidden, hidden)] += np.linalg.inv(hidden_admittance)
        self.all_drive = np.linalg.inv(mod)
        self.active_drive = self.all_drive[:, self.active]
        self.u_background = self.active_drive[self.active]
        self.drive = self.open_drive @ self.active_drive
        self.rx = -self.active_drive.T @ self.open_receiver
        self.nport = self.drive.shape[1]
        self.spatial = int(np.prod(self.grid_shape))
        self.dof = self.spatial * self.components
        self.feedback_left = self.open_drive @ self.all_drive
        self.interaction_counts = Counter()

    def _interaction(self, current, batch):
        result = np.empty_like(current)
        for first in range(0, current.shape[1], batch):
            step = slice(first, first + batch)
            part = current[:, step]
            result[:, step] = self.open_green(part) - self.feedback_left @ (self.open_receiver @ part)
        return result

    def apply_green(self, current, batch=8):
        """Apply the voltage-driven interaction to a bundle of currents."""
        self.interaction_counts["green_forward_calls"] += 1
        self.interaction_counts["green_forward_rhs"] += current.shape[1]
        return self._interaction(current, batch)

    def apply_green_adjoint(self, field):
        # The spatial quadrature weight is common to all entries, and the
        # underlying Green matrix and all impedances are transpose symmetric.
        self.interaction_counts["green_adjoint_calls"] += 1
        self.interaction_counts["green_adjoint_rhs"] += field.shape[1]
        return self._interaction(field.conj(), 8).conj()

    def exact_current(self, material, state):
        """Voltage-driven current reconstructed from a solved open-current field."""
        z, total, *_ = state
        loaded = z + self.hidden_series
        active_drive = np.linalg.solve(loaded, np.eye(len(loaded))[:, self.active])
        return self.material_apply(material, self.flatten_total(total) @ active_drive)

    def active_increment(self, z, tangent=None):
        """Board-plane increment with precisely one physical ablation if specified."""
        if self.model == "drop_feedback":
            f = self.active_drive
            delta = -(f.T @ (z - self.z_background) @ f)
        else:
            f = np.linalg.solve(z + self.hidden_series, np.eye(len(z))[:, self.active])
            delta = f[self.active] - self.u_background
        derivative = None if tangent is None else -(f.T @ tangent @ f)
        if self.model == "drop_cross":
            mode = self.fixture.array.polarization
            mask = mode[:, None] == mode[None, :]
            delta *= mask
            if derivative is not None:
                derivative *= mask
        return delta, derivative


class TEBand(BandState):
    def __init__(self, n, f, z_background, part="train", model="full"):
        electric, rig = te_grid(n, f, model)
        self.electric, self.rig = electric, rig
        self.model = model
        self.frequency = f
        self.components, self.grid_shape = 2, (electric.width, electric.width)
        self.open_drive = electric.b.T
        self.open_receiver = 1j * electric.k * electric.h**2 * electric.b
        self.material_shape = (33, 33)
        self.n_iso = electric.modes.shape[1]
        self.low = np.zeros(self.n_iso)
        self.high = np.full(self.n_iso, 7.)
        self.dispersion = electric.dispersion
        active, hidden = (rig.HOLD, rig.FIT) if part == "h1" else (rig.FIT, rig.HOLD)
        hidden_admittance = rig.loading(f == rig.FREQUENCIES[-1])[np.ix_(hidden, hidden)]
        self.hidden_series = np.zeros_like(z_background)
        self.hidden_series[np.ix_(hidden, hidden)] = np.linalg.inv(hidden_admittance)
        self.port_reduction(z_background, active, hidden_admittance)

    def open_green(self, current):
        return self.electric.internal(current.T).T

    def flatten_total(self, fields):
        return fields.T

    def spatial_read(self, full):
        return full.reshape(self.components, self.spatial, -1).transpose(1, 0, 2)

    def spatial_write(self, full):
        return full.transpose(1, 0, 2).reshape(self.dof, -1)

    def material_matrix(self, material):
        scalar = self.dispersion * np.asarray(self.electric.modes @ material)
        return scalar[:, None, None] * np.eye(self.components)

    def material_apply(self, material, field):
        scalar = self.dispersion * np.asarray(self.electric.modes @ material)
        return np.tile(scalar, self.components)[:, None] * field

    def material_gradient(self, material, field, covector):
        values = (covector.conj() * self.dispersion * field).reshape(self.components, self.spatial, -1)
        return np.asarray(self.electric.modes.T @ values.real.sum(axis=(0, 2)))

    def state(self, material, earlier=None):
        contrast = np.asarray(self.electric.modes @ material).reshape(self.grid_shape)
        if not np.any(material):
            return self.z_background, self.electric.b, 0., 0
        dz, field, residual, iterations = self.electric.total(contrast, rtol=2e-8)
        return self.z_background + dz, field, residual, iterations

    def jacobian(self, material, state):
        field = self.spatial_read(self.flatten_total(state[1]))
        local = np.einsum("vcp,vcq->vpq", field, field, optimize=True)
        factor = 1j * self.electric.k * self.electric.h**2 * self.dispersion
        return (factor * (self.electric.modes.T @ local.reshape(self.spatial, -1))).reshape(
            self.n_iso, len(self.z_background), len(self.z_background))


class PECBand(BandState):
    def __init__(self, n, block, z_background, packet, *, chart="normalized",
                 exact_port=False, scheme="pulse", model="full"):
        fixture, models = pec_grid(n, float(packet["gap"]), float(packet["loss"]),
                                   float(packet["reference"]), bool(packet["fixed_tuner"]),
                                   block, exact_port, scheme, model if model == "point" else "full")
        self.fixture, self.models = fixture, models
        self.model = model
        self.frequency = fixture.frequency
        self.chart = models.Chart(fixture.points, chart)
        self.components, self.grid_shape = 3, (fixture.n,) * 3
        self.open_drive = fixture.drive.reshape(-1, fixture.array.nport)
        self.open_receiver = (-1j * fixture.omega) * fixture.rx
        self.material_shape = (self.chart.nodes,) * 3
        self.n_iso = self.chart.n_iso
        self.low, self.high = self.chart.bounds()
        self.dispersion = 1 + 1j * models.LOSS_TANGENT / fixture.frequency
        self.hidden_series = np.zeros_like(z_background)
        self.port_reduction(z_background, np.arange(len(z_background)))

    def open_green(self, current):
        operators = self.fixture.kernel.apply(current.T.reshape(-1, self.spatial, self.components))
        return (-1j * self.fixture.omega * operators).reshape(-1, self.dof).T

    def flatten_total(self, fields):
        return fields.reshape(self.dof, -1)

    def spatial_read(self, full):
        return full.reshape(self.spatial, self.components, -1)

    def spatial_write(self, full):
        return full.reshape(self.dof, -1)

    def material_matrix(self, material):
        return self.chart.evaluate(material, self.frequency)

    def material_apply(self, material, field):
        local = np.einsum("vij,vjp->vip", self.material_matrix(material), self.spatial_read(field))
        return self.spatial_write(local)

    def material_gradient(self, material, field, covector):
        a, tensor = self.chart.components(material)
        e = self.spatial_read(field)
        q = self.spatial_read(covector).conj() * self.dispersion
        products = np.einsum("vip,vjp->vij", q, e, optimize=True).real
        grad_iso = np.eye(3) + (1 - 2 * a / self.models.MAX_ISO)[:, None, None] * tensor
        scalar = self.chart.iso.T @ np.sum(products * grad_iso, axis=(1, 2))
        local = np.einsum("vij,tij->vt", products, self.models.PAULI, optimize=True)
        scale = self.models.ANISOTROPY * a * (1 - a / self.models.MAX_ISO)
        anisotropic = self.chart.aniso.T @ (local * scale[:, None])
        return np.concatenate((scalar, anisotropic.ravel()))

    def state(self, material, earlier=None):
        contrast = self.material_matrix(material)
        dz, field, residual, iterations = self.fixture.state(contrast, tolerance=2e-7, start=earlier)
        return self.z_background + dz, field, residual, iterations

    def jacobian(self, material, state):
        return self.chart.jacobian(material, state[1], self.fixture.h, self.fixture.frequency)


class MaterialPrior:
    """The prior used by all backends. Anisotropy and TV have separate terms."""

    def __init__(self, shape, n_dim, terms):
        self.terms = terms
        self.n_iso = int(np.prod(shape))
        self.size = n_dim
        self.edges = grid_edges(shape)
        if len(shape) == 2:
            self.epsilon, self.weight = .075, .035 / len(self.edges[0])
            self.ridge = np.zeros(n_dim)
        else:
            self.epsilon, self.weight = .18, 2. / terms
            self.ridge = np.r_[np.full(self.n_iso, .08), np.full(n_dim-self.n_iso, .7)] / terms

    def evaluate(self, material, derivative=False):
        low, high = self.edges
        diff = material[high] - material[low]
        rms = np.hypot(diff, self.epsilon)
        value = .5 * np.dot(self.ridge, material**2) + self.weight * np.sum(rms - self.epsilon)
        if not derivative:
            return float(value)
        weight = self.weight / rms
        grad = self.ridge * material
        np.add.at(grad, high, weight * diff)
        np.add.at(grad, low, -weight * diff)
        matrix = sparse.coo_matrix((np.r_[weight, weight, -weight, -weight],
                                    (np.r_[low, high, low, high], np.r_[low, high, high, low])),
                                   shape=(self.size, self.size)).tocsr()
        return float(value), grad, matrix + sparse.diags(self.ridge, format="csr")


def make_bands(case, z_background, te_grid_size=64, pec_grid_size=10, packet=None, model="full"):
    if case.startswith("TEWB"):
        return [TEBand(te_grid_size, f, z, model=model)
                for f, z in zip((.88, 1., 1.12), z_background, strict=True)]
    if packet is None:
        raise ValueError("3-D legal rig metadata is required")
    return [PECBand(pec_grid_size, block, z, packet, model=model)
            for block, z in zip(TRAIN_BANDS, z_background, strict=True)]
