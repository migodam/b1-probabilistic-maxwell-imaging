"""Legal fixtures, chart and raw power-wave observation for the blind 3D campaign."""

import numpy as np
from scipy.interpolate import BSpline

from pec_vie import Array, part_hermitian


WIDTH = .30
CENTER = np.array([0., 0., .25])
SIGMA = 2e-4
EPS_BACKGROUND = 1. + .01j
LOSS_TANGENT = .012
FREQUENCIES = (.88, 1., 1.12, 1.18)
OBS_BLOCKS = ("T88", "T100", "T112", "H1", "H2")
ISO_NODES = 5
TENSOR_NODES = 2
PAULI = np.array([
    [[1., 0., 0.], [0., -1., 0.], [0., 0., 0.]],
    [[-.5, 0., 0.], [0., -.5, 0.], [0., 0., 1.]],
    [[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]],
    [[0., 0., 1.], [0., 0., 0.], [1., 0., 0.]],
    [[0., 0., 0.], [0., 0., 1.], [0., 1., 0.]],
])
ANISOTROPY = .12
MAX_ISO = 7.


def make_array(gap=.04, loss=.25, reference=1.):
    side = WIDTH / 2 + gap + .055
    high = CENTER[2] + side
    centers = np.array([
        [-.085, -.071, high], [.082, .071, high + .006],
        [-side, .031, .308], [side + .009, -.037, .319],
        [-.035, -side, .333], [.042, side + .008, .327],
        [.083, -.084, high + .012], [-.091, .084, high + .004],
    ])
    original_axes = np.eye(3)[:2]
    axes = np.stack([original_axes] * len(centers))
    sizes = np.array([.11, .107, .104, .110, .102, .110, .109, .107])
    return Array(centers, sizes, axes, loss, reference)


def select_array(array, block):
    selection = slice(6, 8) if block == "H1" else slice(0, 6)
    return Array(array.centers[selection], array.widths[selection], array.axes[selection],
                 array.loss, array.reference)


def frequency_for(block):
    return FREQUENCIES[(0, 1, 2, 1, 3)[OBS_BLOCKS.index(block)]]


def shunt_states(array, block):
    n = array.nport
    p = np.arange(n)
    baseline = np.zeros((n, n), complex)
    if block == "H2":
        bridge = baseline + np.diag(.035 + .010j + .010 * (p % 3))
        for i, j in [(0, 3), (2, 5), (7, 10), (9, 11)]:
            incidence = np.eye(n)[i] - np.eye(n)[j]
            bridge += (.035 - .014j) * np.outer(incidence, incidence)
        return (bridge,)
    if block == "H1":
        return (baseline,)
    other = np.diag(.14 + .09 * ((p % 4) / 3) + .025j)
    return (baseline, other)


def rf_terms(array, block):
    p = np.arange(array.nport)
    cf = frequency_for(block)
    direct = np.diag(.03 * np.exp(1j * (.16 * p + .19 * cf)))
    tracking = np.diag(.86 * np.exp(1j * (.035 * p + .22 * cf)))
    match = np.diag(.075 * np.exp(-1j * (.04 * p + .42 * cf)))
    box = np.block([[direct, tracking], [tracking, match]])
    if np.linalg.norm(box, 2) >= 1:
        raise ArithmeticError("instrument is not strictly passive")
    return direct, tracking, match


def apply_load(z, dz, array, block, arm="full", tangent=None):
    """Reciprocal DUT and calibrated non-ideal readout, with exact wave tangent."""
    direct, track, match = rf_terms(array, block)
    ident = np.eye(array.nport)
    ub = np.linalg.inv(z)
    if arm == "drop_feedback":
        u = ub - ub @ dz @ ub
        factor = ub
    else:
        u = np.linalg.inv(z + dz)
        factor = u
    deriv = None if tangent is None else -(factor @ tangent @ factor)
    if arm == "drop_cross":
        pol = array.polarization
        same = pol[:, None] == pol[None, :]
        u = ub + (u - ub) * same
        if deriv is not None:
            deriv *= same

    all_waves, all_tangents = [], []
    for load in shunt_states(array, block):
        left = np.linalg.inv(ident + array.reference * (u + load))
        s = 2 * left - ident
        rx = np.linalg.solve(ident - s @ match, s)
        wave = direct + track @ rx @ track.T
        all_waves.append(wave)
        if tangent is not None:
            te = np.linalg.solve(ident - s @ match, left)
            tf = track @ te
            all_tangents.append(-2 * array.reference * (tf @ deriv @ tf.T))
    return np.stack(all_waves), np.stack(all_tangents) if tangent is not None else None


def upper_indices(array, block, *, arm="full", group=None):
    # No reciprocal sample counts twice. Held blocks score only crossed modes.
    i, j = np.triu_indices(array.nport)
    cross = array.polarization[i] != array.polarization[j]
    if block in ("H1", "H2") or group == "cross":
        i, j = i[cross], j[cross]
    elif arm == "co_only" or group == "co":
        i, j = i[~cross], j[~cross]
    return i, j


def tensor_nodes(points, n, variant):
    centered = points - CENTER
    if n == TENSOR_NODES:
        # The coarse tensor modes are smooth over the whole unknown scalar support.
        upper = np.clip(centered / WIDTH + .5, 0, 1)
        hats = np.stack([1 - upper, upper], axis=-1)
    elif variant in ("centered", "normalized"):
        # Zero extension of centered compact cubic B-splines. All weights are nonnegative.
        step = WIDTH / (n - 1 if variant == "normalized" else n + 3)
        knots = (np.arange(n) - (n - 1) / 2) * step
        r = abs(centered[:, :, None] - knots) / step
        hats = np.where(r < 1, (4 - 6 * r*r + 3 * r*r*r)/6, np.maximum(2-r, 0)**3/6)
        if variant == "normalized":
            unit = np.clip(centered / WIDTH + .5, 0, 1)
            collar = np.clip(np.minimum(unit, 1-unit) / .10, 0, 1)
            hats /= np.maximum(hats.sum(axis=2, keepdims=True), 1e-12)
            hats *= (collar**3*(10-15*collar+6*collar**2))[:,:,None]
    elif variant == "clamped":
        # Partition of unity in the public box except for its fixed outer collar.
        unit = np.clip(centered / WIDTH + .5, 0, 1)
        knots = np.r_[np.zeros(4), np.arange(1, n-3)/(n-3), np.ones(4)]
        hats = BSpline.design_matrix(unit.ravel(), knots, 3).toarray().reshape(len(points), 3, n)
        r = np.minimum(unit, 1-unit) / .11
        r = np.clip(r, 0, 1)
        hats *= (r**3 * (10-15*r+6*r*r))[:, :, None]
    else:
        raise ValueError(f"unknown chart version {variant}")
    return np.einsum("vi,vj,vk->vijk", hats[:, 0], hats[:, 1], hats[:, 2]).reshape(len(points), -1)


def regularization_matrix(n):
    fields = np.arange(n**3).reshape(n, n, n)
    rows = []
    for axis in range(3):
        left = np.take(fields, np.arange(n - 1), axis).ravel()
        right = np.take(fields, np.arange(1, n), axis).ravel()
        diff = np.zeros((len(left), fields.size))
        diff[np.arange(len(left)), left] = 1.
        diff[np.arange(len(left)), right] = -1.
        rows.append(diff)
    return np.vstack(rows)


class Chart:
    n_tensor = TENSOR_NODES**3

    def __init__(self, points, variant="clamped"):
        self.nodes = self.nodes_for(variant)
        self.n_iso = self.nodes**3
        self.dim = self.dimension_for(variant)
        self.iso = tensor_nodes(points, self.nodes, variant)
        self.aniso = tensor_nodes(points, TENSOR_NODES, variant)

    @staticmethod
    def nodes_for(variant):
        return 8 if variant == "normalized" else ISO_NODES

    @classmethod
    def dimension_for(cls, variant):
        return cls.nodes_for(variant)**3 + cls.n_tensor*len(PAULI)

    def bounds(self):
        n = self.dim - self.n_iso
        return np.r_[np.zeros(self.n_iso), -np.ones(n)], np.r_[np.full(self.n_iso, MAX_ISO), np.ones(n)]

    def split(self, material):
        return material[:self.n_iso], material[self.n_iso:].reshape(self.n_tensor, len(PAULI))

    def components(self, material):
        iso, anis = self.split(material)
        a = self.iso @ iso
        directions = ANISOTROPY * (self.aniso @ anis)
        tensor = np.einsum("vt,tij->vij", directions, PAULI)
        return a, tensor

    def evaluate(self, material, frequency=1.):
        a, tensor = self.components(material)
        scale = a * (1 - a / MAX_ISO)
        result = a[:, None, None] * np.eye(3) + scale[:, None, None] * tensor
        return (1 + 1j * LOSS_TANGENT / frequency) * result

    def jacobian(self, material, field, h, frequency):
        a, tensor = self.components(material)
        nports = field.shape[-1]
        weight = 1j * 2 * np.pi * frequency * h**3 * (1 + 1j * LOSS_TANGENT / frequency)
        grad_iso = np.eye(3) + (1 - 2 * a / MAX_ISO)[:, None, None] * tensor
        weighted = np.einsum("vij,vjp->vip", grad_iso, field)
        products = np.einsum("vip,viq->vpq", field, weighted)
        scalar = self.iso.T @ products.reshape(len(a), -1)
        aniso = np.empty((self.n_tensor, len(PAULI), nports**2), complex)
        for i, matrix in enumerate(PAULI):
            test = np.einsum("ij,vjp->vip", matrix, field)
            state = np.einsum("vip,viq->vpq", field, test)
            scale = ANISOTROPY * a * (1 - a / MAX_ISO)
            aniso[:, i] = (self.aniso.T * scale) @ state.reshape(len(a), -1)
        tangent = np.concatenate([scalar, aniso.reshape(-1, nports**2)])
        return weight * tangent.reshape(-1, nports, nports)


def passivity(z, waves):
    return {"minimum_hermitian_impedance": float(np.linalg.eigvalsh(part_hermitian(z))[0]),
            "maximum_raw_scattering_sv": float(np.max(np.linalg.svd(waves, compute_uv=False)))}
