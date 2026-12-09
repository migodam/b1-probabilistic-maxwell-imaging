"""Passive full-wave compact-aperture and enclosed-PEC Port–Maxwell fixtures."""

from dataclasses import dataclass, replace
from functools import lru_cache
import importlib.util
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
PILOT = HERE.parent / "port_maxwell_vector_20261206"
SELECTION = ROOT / ".artifacts" / HERE.name / "geometry_selection.json"


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


parent = import_file("_highq_parent_forward", PARENT / "forward.py")
CENTER = np.array(parent.VECTOR_CENTER)
WIDTH = parent.VECTOR_WIDTH
ORIENTATIONS = parent.VECTOR_POLARIZATIONS


@dataclass(frozen=True)
class Geometry:
    name: str
    sites: tuple
    aperture_side: float
    transformer_power: float
    series_resistance: float
    boundary: str = "open"
    conductivity: float = .01
    lengths: tuple = (.80, .72, .64)
    epsilon_real: float = 1.
    polarizations: tuple = ORIENTATIONS
    reactance_bias: float = 0.
    match_secondary: float = 0.
    matching_pole: float = 1.0583
    matching_q: float = 120.
    modal_feed_density: int = 0
    tuner_modal_density: int = 100


COMPACT = ((-.174, -.082, .305), (-.092, -.174, .320), (.175, -.068, .328),
           (.074, .174, .309), (-.174, .067, .328), (-.043, .052, .452), (.102, -.025, .457))
SHELL = ((-.184, -.076, .300), (-.074, -.184, .287), (.183, -.051, .328),
         (.050, .184, .323), (-.109, .096, .456), (.085, .020, .103), (.103, -.076, .455))
AXIAL = ((-.175, -.075, .320), (.055, -.177, .334), (.177, -.017, .319),
         (.067, .177, .292), (-.169, .101, .319), (-.049, -.045, .454), (.103, .054, .454))
BROAD = ((-.216, -.092, .341), (-.061, -.201, .296), (.196, -.105, .363),
         (.193, .148, .275), (-.063, .211, .350), (-.122, .021, .453), (.080, .048, .455))
PRESETS = {
    "near_open": Geometry("near_open", COMPACT, .066, .16, .055),
    "near_shell": Geometry("near_shell", SHELL, .068, .20, .052),
    "near_axial": Geometry("near_axial", AXIAL, .064, .15, .055),
    "broader_open": Geometry("broader_open", BROAD, .084, .17, .055),
    "closed_loaded": Geometry("closed_loaded", COMPACT, .066, .10, .052, "closed", .025,
                              epsilon_real=1.05),
    "closed_sharp": Geometry("closed_sharp", COMPACT, .066, .10, .052, "closed", .005,
                             epsilon_real=1.05),
}
PRESETS["closed_balanced"] = replace(PRESETS["closed_loaded"], name="closed_balanced",
                                    conductivity=.04, transformer_power=.04)
PRESETS["closed_modal_balanced"] = replace(PRESETS["closed_balanced"], name="closed_modal_balanced",
                                          modal_feed_density=100)
PRESETS["closed_modal_sharp"] = replace(PRESETS["closed_sharp"], name="closed_modal_sharp",
                                       modal_feed_density=100)
PRESETS["closed_modal_dual"] = replace(PRESETS["closed_modal_sharp"], name="closed_modal_dual",
                                      conductivity=.003, epsilon_real=1., transformer_power=.055,
                                      match_secondary=1.12, matching_q=150., matching_pole=1.052)
PRESETS["near_axial_dual_band"] = Geometry("near_axial_dual_band", AXIAL, .064, .22, .04,
                                          match_secondary=1.12)
PRESETS["dual_broad_q150"] = replace(PRESETS["broader_open"], name="dual_broad_q150",
                                    transformer_power=.20, series_resistance=.04,
                                    match_secondary=1.12, matching_q=150., matching_pole=1.052)


def active_geometry(geometry=None):
    if geometry is None:
        if SELECTION.is_file():
            parameters = selection_parameters(json.loads(SELECTION.read_text())["selected"])
            return Geometry(**parameters)
        return PRESETS["near_open"]
    if isinstance(geometry, Geometry):
        return geometry
    if geometry == "parent":
        return geometry
    return PRESETS[geometry]


def selection_parameters(parameters):
    parameters = dict(parameters)
    for key in ("sites", "polarizations"):
        parameters[key] = tuple(tuple(pair) for pair in parameters[key])
    parameters["lengths"] = tuple(parameters["lengths"])
    return parameters


def _dimensions(n, geometry):
    h = WIDTH / n
    lengths = np.asarray(geometry.lengths)
    box_shape = np.rint(lengths / h).astype(int)
    if not np.allclose(box_shape * h, lengths, atol=1e-12, rtol=0) or np.any((box_shape - n) % 2):
        raise ValueError("The closed box and unchanged target ROI must share a centered cubical mesh")
    return h, tuple(box_shape), (box_shape - n) // 2


def _geometry_check(geometry):
    if geometry.boundary not in {"open", "closed"}:
        raise ValueError(f"Unsupported boundary {geometry.boundary!r}")
    sites = np.asarray(geometry.sites)
    h = geometry.aperture_side / 2
    if len(sites) != 7 or geometry.series_resistance <= 0 or geometry.transformer_power <= 0:
        raise ValueError("Seven passive dual-polarized stations are required")
    outside = np.max(np.abs(sites - CENTER), axis=1) - (.5 * WIDTH + h)
    i, j = np.triu_indices(len(sites), 1)
    spacing = np.max(np.abs(sites[i] - sites[j]), axis=1) - 2 * h
    wall = sites[:, 2] - h if geometry.boundary == "open" else np.min(
        np.asarray(geometry.lengths) / 2 - np.abs(sites - CENTER) - h, axis=1)
    if min(outside.min(), spacing.min(), wall.min()) <= 0:
        raise ValueError("A finite aperture overlaps material, another station or a PEC wall")
    if geometry.epsilon_real < 1 or geometry.conductivity <= 0:
        raise ValueError("The homogeneous background must be a passive dielectric with positive conductivity")
    return dict(roi_gap=float(outside.min()), aperture_gap=float(spacing.min()), wall_gap=float(wall.min()))


def _port_layout(geometry, holdout):
    sites = np.asarray(geometry.sites[:7 if holdout else 6])
    station_id = np.repeat(np.arange(len(sites)), 2)
    axes = np.asarray(geometry.polarizations[:len(sites)]).ravel()
    return sites, station_id, axes


def _tuning(radiation, pivot, frequency, geometry, pivot2=None):
    diag = -np.diag(pivot).imag + geometry.reactance_bias
    if pivot2 is None:
        inductive = np.minimum(diag, 0) * frequency
        capacitive = np.maximum(diag, 0) / frequency
        matching = 1j * (inductive + capacitive)
    else:
        alpha, series_inductance, series_capacitance = _foster_components(geometry, diag, -np.diag(pivot2).imag)
        matching = (alpha*_foster_unit(geometry, frequency)
                    + 1j*(series_capacitance/frequency - series_inductance*frequency))
    feed = radiation + np.diag(geometry.series_resistance + matching)
    asymmetry = np.linalg.norm(feed - feed.T) / np.linalg.norm(feed)
    if asymmetry > 1e-9:
        raise ArithmeticError(f"Loss or geometry breaks the reciprocal aperture chart, asymmetry={asymmetry:.3g}")
    return (feed + feed.T) / 2


def _foster_unit(geometry, frequency):
    pole, q = geometry.matching_pole, geometry.matching_q
    return 1 / (1/(q*pole) + 1j*(1/frequency - frequency/pole**2))


def _foster_components(geometry, first, second):
    high, pole, q = geometry.match_secondary, geometry.matching_pole, geometry.matching_q
    if not 1 < pole < high or q <= 0:
        raise ValueError("Two-band matching requires a positive-Q parallel pole between the anchor frequencies")
    p1, p2 = _foster_unit(geometry, 1.).imag, _foster_unit(geometry, high).imag
    difference = second - high*first
    alpha = np.maximum(difference/(p2 - high*p1), 0)
    series_capacitance = np.maximum(difference/(1/high - high), 0)
    series_inductance = alpha*p1 + series_capacitance - first
    if min(alpha.min(), series_inductance.min()) < 0:
        raise ValueError("The prescribed empty reactances do not admit the chosen positive Foster circuit")
    return alpha, series_inductance, series_capacitance


def matching_components(geometry, holdout=False, bandwidth_center_hz=3e9):
    """Return equivalent positive RLC elements, with normalized transformer work."""
    if not geometry.match_secondary:
        raise ValueError("Set a second matching frequency first")
    if geometry.boundary == "open":
        args = (geometry.conductivity, geometry.sites, geometry.aperture_side, geometry.polarizations, holdout)
        r1 = _open_radiation(1., *args)
        r2 = _open_radiation(geometry.match_secondary, *args)
    elif geometry.modal_feed_density:
        r1 = closed_modal_radiation(geometry, 1., holdout, density=geometry.tuner_modal_density)
        r2 = closed_modal_radiation(geometry, geometry.match_secondary, holdout, density=geometry.tuner_modal_density)
    else:
        raise ValueError("Use one common modal chart to design the closed PEC matching circuit")
    first = -geometry.transformer_power * np.diag(r1).imag
    second = -geometry.transformer_power * np.diag(r2).imag
    alpha, series, capacitance = _foster_components(geometry, first + geometry.reactance_bias, second)
    omega = 2*np.pi*bandwidth_center_hz
    lp = 50*alpha/omega
    cp = np.divide(1., (omega*geometry.matching_pole)**2*lp, out=np.zeros_like(lp), where=lp > 0)
    cs = np.divide(1., omega*50*capacitance, out=np.zeros_like(capacitance), where=capacitance > 0)
    return dict(series_inductance_henry=(50*series/omega).tolist(),
                parallel_inductance_henry=lp.tolist(),
                parallel_capacitance_farad=cp.tolist(), series_capacitance_farad=cs.tolist(),
                parallel_resistance_ohm=(50*alpha*geometry.matching_q*geometry.matching_pole).tolist())


@lru_cache(maxsize=8)
def open_pilot(frequency, conductivity):
    pilot = import_file(f"_highq_open_{frequency:.8g}_{conductivity:.8g}", parent.VIE_SOURCE)
    pilot.OMEGA = 2 * np.pi * frequency
    pilot.EB = 1 + 1j * conductivity / frequency
    pilot.K2 = pilot.OMEGA**2 * pilot.EB
    pilot.KB = np.sqrt(pilot.K2)
    return pilot


@lru_cache(maxsize=40)
def _open_radiation(frequency, conductivity, sites_all, aperture, polarizations, holdout):
    geometry = Geometry("aperture", sites_all, aperture, 1., .05, conductivity=conductivity,
                        polarizations=polarizations)
    sites, station, pol = _port_layout(geometry, holdout)
    pilot = open_pilot(frequency, conductivity)
    delta = sites[:, None] - sites[None, :]
    same = np.eye(len(sites), dtype=bool)
    cubes = np.empty(delta.shape[:-1] + (3, 3), complex)
    cubes[same] = pilot.cube_self(aperture, 9)
    cubes[~same] = pilot.average_green(delta[~same], aperture, aperture, 7)
    image = sites[:, None] - sites[None, :] * pilot.REFLECTION
    cubes += pilot.average_green(image, aperture, aperture, 7) * pilot.IMAGE
    return -cubes[station[:, None], station, pol[:, None], pol]


def _open_feed(geometry, frequency, holdout):
    args = (geometry.conductivity, geometry.sites, geometry.aperture_side, geometry.polarizations, holdout)
    rad = geometry.transformer_power * _open_radiation(frequency, *args)
    pivot = geometry.transformer_power * _open_radiation(1., *args)
    pivot2 = (geometry.transformer_power * _open_radiation(geometry.match_secondary, *args)
              if geometry.match_secondary else None)
    return _tuning(rad, pivot, frequency, geometry, pivot2)


@lru_cache(maxsize=2)
def _closed_engine(engine):
    sys.path.insert(0, str(PILOT))
    try:
        source = import_file("_highq_archived_cavity", PILOT / "pilot_vec_cavity.py")
    finally:
        sys.path.remove(str(PILOT))
    return source.SpectralBox if engine == "spectral" else source.YeeBox


def _closed_sources(geometry, box, holdout):
    sites, ids, axes = _port_layout(geometry, holdout)
    origin = CENTER - box.lengths / 2
    cells = tuple((np.arange(n) + .5) * h + o for n, h, o in zip(box.shape, box.spacing, origin))
    q, w = np.polynomial.legendre.leggauss(9)
    moment = np.empty((len(sites),) + box.shape)
    width = geometry.aperture_side / 2
    for index, position in enumerate(sites):
        weights = []
        for x, h, center in zip(cells, box.spacing, position):
            d = (x[:, None] + .5 * h * q - center) / width
            profile = np.where(abs(d) < 1, np.cos(np.pi * d / 2)**2, 0.) @ (.5 * w)
            weights.append(profile / (profile.sum() * h))
        moment[index] = np.einsum("i,j,k->ijk", *weights, optimize=True)
    return moment, ids, axes


def _closed_apertures(box, moment, ids, axes, material_index=None):
    nport = len(ids)
    area = np.prod(box.spacing)
    rad = np.empty((nport, nport), complex)
    b = None if material_index is None else np.empty((3 * len(material_index), nport), complex)
    for i in range(0, nport, 2):
        group = np.arange(i, min(i+2, nport))
        source = np.zeros(box.shape + (3, len(group)))
        for q, p in enumerate(group):
            source[..., axes[p], q] = moment[ids[p]]
        e = box.apply(source)
        for p in range(nport):
            rad[p, group] = -area * (moment[ids[p]].ravel() @ e[..., axes[p], :].reshape(-1, len(group)))
        if b is not None:
            b[:, group] = e[tuple(material_index.T)].reshape(3 * len(material_index), len(group))
    return rad, b


def _closed_box(geometry, n, frequency, engine):
    _, dims, _ = _dimensions(n, geometry)
    return _closed_engine(engine)(geometry.lengths, dims, 2 * np.pi * frequency,
                                  geometry.epsilon_real + 1j * geometry.conductivity / frequency)


@lru_cache(maxsize=4)
def _modal_aperture_profiles(sites_all, aperture_side, pols, lengths_all, density, holdout):
    """Exact projection of each smooth compact source into the PEC cavity modes."""
    lengths = np.asarray(lengths_all)
    origin = CENTER - lengths/2
    modes = np.stack(np.meshgrid(*(np.arange(int(np.ceil(density*d))+1) for d in lengths),
                                 indexing="ij"), axis=-1).reshape(-1, 3)
    modes = modes[np.count_nonzero(modes, axis=1) >= 2]
    k = np.pi * modes / lengths
    geometry = Geometry("modal", sites_all, aperture_side, 1., .05, polarizations=pols)
    sites, ids, pol = _port_layout(geometry, holdout)
    t = k * (.5*aperture_side) / np.pi
    cosine_taper = np.sinc(t) + .5*(np.sinc(t+1)+np.sinc(t-1))
    normalization = np.sqrt(np.prod(np.where(modes == 0, 1., 2.) / lengths, axis=1))
    common = np.prod(cosine_taper, axis=1) * normalization
    profiles = np.empty((len(k), len(pol)))
    for index, p in enumerate(pol):
        phase = k * (sites[ids[index]] - origin)
        factors = np.sin(phase)
        factors[:, p] = np.cos(phase[:, p])
        profiles[:, index] = common * factors.prod(axis=1)
    return k, np.einsum("ij,ij->i", k, k), profiles, pol


def closed_modal_radiation(geometry, frequency, holdout=False, *, density=None, omit=None):
    """Negative aperture electric work in the continuous PEC Maxwell mode basis."""
    density = geometry.modal_feed_density if density is None else density
    if density < 2:
        raise ValueError("At least two inverse wavelengths of modal density are required")
    profiles = (geometry.sites, geometry.aperture_side, geometry.polarizations, geometry.lengths,
                density, holdout)
    k, k_squared, q, pol = _modal_aperture_profiles(*profiles)
    omega = 2*np.pi*frequency
    kb2 = omega**2*(geometry.epsilon_real + 1j*geometry.conductivity/frequency)
    denominator = k_squared - kb2
    if omit is None:
        factor = -1j*omega/denominator
    else:
        exclude = np.all(np.isclose(k, np.pi*np.asarray(omit)/geometry.lengths, atol=1e-12), axis=1)
        factor = np.divide(-1j*omega, denominator, out=np.zeros_like(denominator), where=~exclude)
    z = np.empty((len(pol), len(pol)), complex)
    for p in range(3):
        i = np.flatnonzero(pol == p)
        for t in range(p, 3):
            j = np.flatnonzero(pol == t)
            weight = factor*(float(p == t) - k[:, p]*k[:, t]/kb2)
            block = q[:, i].T @ (weight[:, None]*q[:, j])
            z[np.ix_(i, j)] = block
            z[np.ix_(j, i)] = block.T
    return z


def _fold_index(mode, signed, period):
    unique = (mode * np.asarray(signed)) % period
    return np.ravel_multi_index(unique.T, period)


def _histogram(index, weights, size):
    return (np.bincount(index, weights=weights.real, minlength=size)
            + 1j*np.bincount(index, weights=weights.imag, minlength=size))


def _modal_galerkin(geometry, n, frequency, holdout, volume=True):
    """Return mutually consistent volume Green, aperture excitation, and feed.

    All three blocks are projections of the same finite continuum PEC modal
    resolvent. The periodic FFT sums aliases exactly for cubic pulse averages;
    it approximates neither an aperture's self term nor its work normalization.
    """
    h, shape, start = _dimensions(n, geometry)
    lengths = np.asarray(geometry.lengths)
    period = tuple(2*s for s in shape)
    total = int(np.prod(period))
    profiles = (geometry.sites, geometry.aperture_side, geometry.polarizations, geometry.lengths,
                geometry.modal_feed_density, holdout)
    k, k2, q, pol = _modal_aperture_profiles(*profiles)
    modes = np.rint(k*lengths/np.pi).astype(np.int32)
    omega = 2*np.pi*frequency
    kb2 = omega**2*(geometry.epsilon_real + 1j*geometry.conductivity/frequency)
    factor = 1j*omega/(k2 - kb2)
    cube = np.prod(np.sinc(k*h/(2*np.pi)), axis=1)
    basis_norm = np.sqrt(np.prod(np.where(modes == 0, 1., 2.) / lengths, axis=1))
    excite_factor = factor*cube*basis_norm
    volume_factor = factor*cube**2 * (.5**np.count_nonzero(modes == 0, axis=1))
    ports_by_component = tuple(np.flatnonzero(pol == axis) for axis in range(3))
    gpairs = {(i, j): np.zeros(total, complex) for i in range(3) for j in range(i, 3)}
    aperture_field = np.zeros((3, len(pol), total), complex)
    cross_weights = {(i, j): (float(i == j) - k[:, i]*k[:, j]/kb2)
                     for i in range(3) for j in range(i, 3)}
    # Group the PEC (sin, cos) factors by normal electric component. Negative
    # frequency modes contribute the appropriate signs to all mixed entries.
    for signed in product((1, -1), repeat=3):
        ids = _fold_index(modes, signed, period)
        phase = np.exp(1j*np.pi*((modes/np.asarray(period)) @ np.asarray(signed)))
        for (i,j), base in cross_weights.items():
            sign = signed[i]*signed[j]
            if volume:
                gpairs[(i,j)] += _histogram(ids, sign*base*volume_factor, total)
            q_indices = ports_by_component[j]
            parity = -.125*signed[(i+1)%3]*signed[(i+2)%3]
            for port in q_indices:
                aperture_field[i, port] += _histogram(ids, parity*base*excite_factor*q[:, port]*phase, total)
            if i != j:
                parity = -.125*signed[(j+1)%3]*signed[(j+2)%3]
                for port in ports_by_component[i]:
                    aperture_field[j, port] += _histogram(ids, parity*base*excite_factor*q[:, port]*phase, total)
    region = tuple(slice(a, a+n) for a in start)
    fields = (total*np.fft.ifftn(aperture_field.reshape((3, len(pol)) + period), axes=(-3,-2,-1)))[
        (slice(None), slice(None)) + region]
    b = fields.transpose(2, 3, 4, 0, 1).reshape(3*n**3, len(pol)).copy()
    feed = _modal_feed(geometry, frequency, holdout)
    if not volume:
        return feed, b, None
    box = _closed_box(geometry, n, frequency, "spectral")
    box._symbol = {pair: value.reshape(period) for pair, value in gpairs.items()}
    group = np.indices((n,)*3).reshape(3, -1).T + start
    return feed, b, box.restricted(group, group) if n <= 12 else (box, group)


@lru_cache(maxsize=16)
def _modal_feed(geometry, frequency, holdout):
    gain = geometry.transformer_power
    now = gain*closed_modal_radiation(geometry, frequency, holdout)
    fixed = geometry.tuner_modal_density
    pivot = (now if frequency == 1. and fixed == geometry.modal_feed_density else
             gain*closed_modal_radiation(geometry, 1., holdout, density=fixed))
    pivot2 = (gain*closed_modal_radiation(geometry, geometry.match_secondary, holdout, density=fixed)
              if geometry.match_secondary else None)
    return _tuning(now, pivot, frequency, geometry, pivot2)


@lru_cache(maxsize=12)
def _closed_pivot(geometry, n, holdout, engine):
    box = _closed_box(geometry, n, 1., engine)
    moment, ids, axes = _closed_sources(geometry, box, holdout)
    return _closed_apertures(box, moment, ids, axes)[0]


def _closed_components(geometry, n, frequency, holdout, engine, volume=True):
    if geometry.modal_feed_density:
        if engine != "spectral":
            raise ValueError("Consistent modal Galerkin fixture requires spectral engine; vary modal cutoff for audit")
        return _modal_galerkin(geometry, n, frequency, holdout, volume)
    _, _, start = _dimensions(n, geometry)
    group = np.indices((n,) * 3).reshape(3, -1).T + start
    box = _closed_box(geometry, n, frequency, engine)
    moment, ids, axes = _closed_sources(geometry, box, holdout)
    bare, b = _closed_apertures(box, moment, ids, axes, group if volume else None)
    # Freeze the original grid-tuned control at spectral n=6.
    pivot = bare if (n == 6 and frequency == 1. and engine == "spectral") else _closed_pivot(
        geometry, 6, holdout, "spectral")
    gain = geometry.transformer_power
    feed = _tuning(gain * bare, gain * pivot, frequency, geometry)
    return feed, b, box.restricted(group, group) if volume else None


@lru_cache(maxsize=2)
def _open_green(frequency, conductivity, n):
    return parent._vector_green(open_pilot(frequency, conductivity), n, WIDTH / n, 3 if n <= 6 else 5)


def empty_impedance(frequency=1., holdout=False, *, geometry=None, grid=6, engine="spectral"):
    """Empty passive Maxwell terminal impedance with fixed tuning components."""
    setting = active_geometry(geometry)
    if setting == "parent":
        return parent.build("3d", frequency, fine=grid, holdout=holdout)._feed
    _geometry_check(setting)
    if setting.boundary == "open":
        return _open_feed(setting, float(frequency), holdout)
    if setting.modal_feed_density:
        return _modal_feed(setting, float(frequency), holdout)
    return _closed_components(setting, grid, frequency, holdout, engine, volume=False)[0]


class StrongPecVolume(parent._Fixture):
    """Same material/port API as the 12/14-port parent PecVolume."""

    field_dimension = 3

    def __init__(self, n, frequency, holdout, geometry, engine):
        started = perf_counter()
        self.geometry = geometry
        self.clearances = _geometry_check(geometry)
        self.n, self.frequency, self.shape = n, frequency, (n,) * 3
        sites, station, pol = _port_layout(geometry, holdout)
        self.ports, self.port_sites, self.port_polarizations = len(pol), sites[station], pol
        h = WIDTH / n
        self.voxel = h**3
        offsets = (np.arange(n) - (n - 1) / 2) * h
        self.axes = tuple(offsets + center for center in CENTER)
        self.grid = np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1)
        self._beta = -2j * np.pi * frequency
        self.gain = geometry.transformer_power
        self._restricted_volume = None
        self.quadrature_order = 3 if n <= 6 else 5
        if geometry.boundary == "open":
            self.discretization = "3D cubical pulse Galerkin, open half-space over PEC"
            self._g = _open_green(frequency, geometry.conductivity, n)
            pilot = open_pilot(frequency, geometry.conductivity)
            # Finite apertures are disjoint from all material cells. Use
            # higher-order aperture integration nearest the object boundary.
            blocks = pilot.background_green(self.grid.reshape(-1, 3), sites, h,
                                             geometry.aperture_side, max(5, self.quadrature_order), True)
            self._b = np.ascontiguousarray(blocks[:, station, :, pol].transpose(1, 2, 0)
                                           .reshape(3 * n**3, self.ports))
            self._feed = _open_feed(geometry, frequency, holdout)
        else:
            mode = "continuum mode-summed cube Galerkin" if geometry.modal_feed_density else engine
            self.discretization = f"3D fully enclosed rectangular PEC, {mode} electric VIE"
            self._feed, self._b, self._g = _closed_components(geometry, n, frequency, holdout, engine)
            if isinstance(self._g, tuple):
                self._restricted_volume, self._volume_cells = self._g
                self._g = None
        self._c = -self.gain * self.voxel * self._b.T
        self.setup_seconds = perf_counter() - started

    def _solve(self, x, active, passive, loads, jac, audit):
        started = perf_counter()
        cells = np.flatnonzero(x.ravel())
        support = (3 * cells[:, None] + np.arange(3)).ravel()
        polarization = self._beta * np.repeat(x.ravel()[cells], 3)
        size = len(support)
        i_passive = np.zeros((0, len(active)), complex)
        if size:
            local_g = (self._g[np.ix_(support, support)] if self._g is not None else
                       self._restricted_volume.restricted(self._volume_cells[cells], self._volume_cells[cells]))
            operator = -local_g * polarization
            operator.flat[::size + 1] += 1
            rhs = self._b[np.ix_(support, active)]
        else:
            operator, rhs = np.zeros((0, 0), complex), np.zeros((0, len(active)), complex)
        if len(passive):
            operator = np.block([
                [operator, -self._b[np.ix_(support, passive)]],
                [self._c[np.ix_(passive, support)] * polarization, self._feed[np.ix_(passive, passive)] + loads],
            ])
            rhs = np.vstack((rhs, -self._feed[np.ix_(passive, active)]))
        if len(operator):
            states = solve(operator, rhs, check_finite=False)
            field, i_passive = states[:size], states[size:]
        else:
            states = field = np.zeros((0, len(active)), complex)
        current = polarization[:, None] * field
        z = self._feed[np.ix_(active, active)] + self._c[np.ix_(active, support)] @ current
        z += self._feed[np.ix_(active, passive)] @ i_passive
        if audit:
            self._record(z, parent._relative(operator @ states, rhs),
                         "coupled" if len(passive) else "current driven", started)
        if not jac:
            return z, None
        e = self._b[:, active] + self._b[:, passive] @ i_passive
        if size:
            propagation = (self._g[:, support] if self._g is not None else
                           self._restricted_volume.restricted(self._volume_cells, self._volume_cells[cells]))
            e += propagation @ current
        e = e.reshape(-1, 3, len(active))
        derivative = -self.gain * self.voxel * self._beta * np.einsum("mci,mcj->ijm", e, e)
        return z, derivative


def build(frequency=1.0, fine=False, holdout=False, *, geometry=None, engine="spectral"):
    """Construct a passive fixture. A positive integer specifies the mesh width."""
    setting = active_geometry(geometry)
    if setting == "parent":
        return parent.build("3d", frequency, fine=fine, holdout=holdout)
    if engine not in {"spectral", "yee"}:
        raise ValueError(f"Unknown enclosed PEC engine {engine!r}")
    if isinstance(fine, (bool, np.bool_)):
        n = (12 if setting.boundary == "closed" else 9) if fine else 6
    elif isinstance(fine, (int, np.integer)) and fine >= 2:
        n = int(fine)
    else:
        raise ValueError("fine must be a boolean or a mesh of two or more cells")
    frequency = float(frequency)
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("frequency must be finite and positive")
    return StrongPecVolume(n, frequency, bool(holdout), setting, engine)
