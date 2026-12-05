"""Closed PEC cavity experiment from independent Yee and spectral VIE meshes.

Phasors use exp(-i omega t), lambda0=1 and mu=1. The ports are reciprocal
finite current modes with positive series resistance. They do not model
metal antenna geometry. Acquisition and fitting have separate entry points.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from functools import cached_property
from itertools import product
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy import fft, linalg, optimize

from pilot_yee import YeeBox, verify


OMEGA = 2 * np.pi
EPS_BACKGROUND = 1 + 0.075j
LENGTHS = (1.50, 1.25, 1.75)
AXES = np.array([0, 1, 0, 1, 0, 1])
MIRROR = np.diag([1, -1, 1, -1, 1, -1])
CROSS = AXES[:, None] != AXES[None, :]
TRI = np.triu(np.ones((6, 6), dtype=bool))
FIT = TRI & (np.arange(6)[:, None] < 4) & (np.arange(6)[None, :] < 4)
HOLD = TRI & ~FIT
DOUBLE_HOLD = TRI & (np.arange(6)[:, None] >= 4) & (np.arange(6)[None, :] >= 4)
DIAGONAL_CONTRAST = np.array([2.2, 1.8, 1.3]) + 0.015j
TRANSVERSE_COUPLING = np.zeros((3, 3))
TRANSVERSE_COUPLING[0, 1] = TRANSVERSE_COUPLING[1, 0] = 1
NOISE_FRACTION = 0.02
DIFFERENTIAL_FLOOR = 1e-14


@dataclass(frozen=True)
class Specimen:
    name: str
    ellipsoids: tuple

    @property
    def top(self):
        return max(center[2] + axes[2] for center, axes in self.ellipsoids)


ELLIPSOID = Specimen("ellipsoid", (((0.750, 0.625, 0.455), (0.130, 0.100, 0.092)),))
SPLIT = Specimen("split", (
    ((0.670, 0.625, 0.456), (0.077, 0.085, 0.082)),
    ((0.825, 0.625, 0.444), (0.067, 0.067, 0.071)),
))
SHEET = Specimen("sheet", (((0.763, 0.625, 0.463), (0.157, 0.129, 0.054)),))
SPECIMENS = (ELLIPSOID, SPLIT, SHEET)


@dataclass(frozen=True)
class Layout:
    name: str
    specimen: Specimen
    gap: float
    tuning: float

    @property
    def antenna_z(self):
        # The outer face of the finite current support is 0.055 lambda from its center.
        return self.specimen.top + self.gap + 0.055


POLAR_LAYOUTS = tuple(Layout(f"parity_{obj.name}", obj, 0.25, 0.25) for obj in SPECIMENS)
FEEDBACK_LAYOUTS = (
    Layout("close_tuned", ELLIPSOID, 0.12, 0.05),
    Layout("close_damped", ELLIPSOID, 0.12, 2.50),
    Layout("mid_tuned", ELLIPSOID, 0.25, 0.05),
    Layout("far_tuned", ELLIPSOID, 0.75, 0.05),
)


class SpectralBox(YeeBox):
    """Continuous-frequency Maxwell multiplier truncated to the cell grid.

    This collocated engine shares the exact PEC image rule with YeeBox. It
    uses continuum wave numbers and band-limited cell averages. The Yee
    acquisition instead uses discrete staggered derivatives and edge averaging.
    """

    @cached_property
    def _symbol(self):
        wave, weights, mixed = [], [], []
        for axis, (n, h) in enumerate(zip(self.period, self.spacing)):
            frequency = fft.fftfreq(n)
            dims = [1, 1, 1]
            dims[axis] = n
            k = (2 * np.pi / h) * frequency
            odd = k.copy()
            odd[n // 2] = 0.0
            wave.append(k.reshape(dims))
            mixed.append(odd.reshape(dims))
            weights.append(np.sinc(frequency).reshape(dims) ** 2)
        mass_average = weights[0] * weights[1] * weights[2]
        wave_squared = sum(k**2 for k in wave)
        k_b_squared = self.omega**2 * self.epsilon_b
        common = 1j * self.omega * mass_average / (wave_squared - k_b_squared)
        return {
            (p, q): common * (
                (1 - wave[p]**2 / k_b_squared) if p == q
                else (-mixed[p] * mixed[q] / k_b_squared)
            )
            for p in range(3) for q in range(p, 3)
        }


def make_box(kind, ppw):
    shape = tuple(round(length * ppw) for length in LENGTHS)
    if tuple(np.asarray(shape) / ppw) != LENGTHS:
        raise ValueError("ppw must be a multiple of four")
    return kind(LENGTHS, shape, OMEGA, EPS_BACKGROUND)


def point_grid(box):
    return tuple((np.arange(n) + 0.5) * h for n, h in zip(box.shape, box.spacing))


def material_cells(box, specimen, subsamples):
    """Integrate continuous subcell occupancy with finite uniform symmetric quadrature."""
    grid = point_grid(box)
    widths = box.spacing
    minimum = np.min([np.asarray(c) - a for c, a in specimen.ellipsoids], axis=0)
    maximum = np.max([np.asarray(c) + a for c, a in specimen.ellipsoids], axis=0)
    interval = [np.flatnonzero((g >= low - h / 2) & (g <= high + h / 2))
                for g, low, high, h in zip(grid, minimum, maximum, widths)]
    indices = np.stack(np.meshgrid(*interval, indexing="ij"), axis=-1).reshape(-1, 3)
    centers = (indices + 0.5) * widths
    occupancy = np.zeros(len(indices))
    offsets = (np.arange(subsamples) + 0.5) / subsamples - 0.5
    for displacement in product(offsets, repeat=3):
        points = centers + widths * displacement
        inside = np.zeros(len(points), dtype=bool)
        for center, axes in specimen.ellipsoids:
            inside |= np.sum(((points - center) / axes) ** 2, axis=1) <= 1
        occupancy += inside
    occupancy /= subsamples**3
    active = occupancy > 0
    return indices[active], occupancy[active]


def source_moments(box, layout, finite):
    """Normalized finite raised-cosine port envelopes or trilinear point moments."""
    if layout.antenna_z + 0.055 >= LENGTHS[2]:
        raise ValueError("a modal aperture intersects a PEC wall")
    grid = point_grid(box)
    voxel = np.prod(box.spacing)
    x_positions = (0.450, 0.750, 1.050)
    sources = np.zeros(box.shape + (3, len(AXES)))
    nodes, qw = np.polynomial.legendre.leggauss(7 if finite else 1)
    for port, axis in enumerate(AXES):
        center = (x_positions[port // 2], 0.625, layout.antenna_z)
        widths = np.full(3, 0.055)
        widths[axis] = 0.210
        factors = []
        for coordinate, origin, half_width, spacing in zip(grid, center, widths, box.spacing):
            if finite:
                displacement = coordinate[:, None] + 0.5 * spacing * nodes - origin
                u = displacement / half_width
                profile = np.where(abs(u) < 1, np.cos(np.pi * u / 2)**2, 0)
                factors.append(profile @ (0.5 * qw))
            else:
                u = (coordinate - origin) / spacing
                factors.append(np.maximum(0.0, 1 - abs(u)))
        profile = np.einsum("i,j,k->ijk", *factors)
        # Same unit-integral moment on every port. The circuit carries its units.
        sources[..., axis, port] = profile / (np.sum(profile) * voxel)
    return sources


def relative(error, signal):
    return float(linalg.norm(error) / max(linalg.norm(signal), DIFFERENTIAL_FLOOR))


def reciprocal_error(matrix):
    return relative(matrix - matrix.T, matrix)


def empty_response(box, layout, indices, point_fit=False):
    sources = source_moments(box, layout, finite=True)
    electric = box.apply(sources)
    voxel = np.prod(box.spacing)
    z_radiation = -voxel * (sources.reshape(-1, 6).T @ electric.reshape(-1, 6))
    b_finite = electric[tuple(indices.T)].reshape(-1, 6)
    diagnostics = {
        "empty_reciprocity": reciprocal_error(z_radiation),
        "minimum_empty_radiation_resistance": float(np.linalg.eigvalsh(z_radiation.real).min()),
        "odd_empty_impedance_ratio": relative(z_radiation[CROSS], z_radiation),
    }
    if not point_fit:
        return z_radiation, b_finite, None, diagnostics
    points = source_moments(box, layout, finite=False)
    point_electric = box.apply(points)
    # Use a fixed, public set of empty chamber points, away from aperture and target.
    calibration_xyz = np.array(list(product(
        (0.275, 0.515, 0.750, 0.985, 1.225), (0.285, 0.625, 0.965), (0.245, 1.33),
    )))
    aperture_centers = np.array([(x, 0.625, layout.antenna_z) for x in (0.450, 0.750, 1.050)])
    filtered = np.linalg.norm(calibration_xyz[:, None] - aperture_centers, axis=-1)
    calibration_xyz = calibration_xyz[np.min(filtered, axis=1) > 0.245]
    ref = np.floor(calibration_xyz / box.spacing).astype(int)
    aperture_point = point_electric[tuple(ref.T)].reshape(-1, 6)
    aperture_true = electric[tuple(ref.T)].reshape(-1, 6)
    gain = np.einsum("ij,ij->j", aperture_point.conj(), aperture_true)
    gain /= np.sum(abs(aperture_point)**2, axis=0)
    b_point = point_electric[tuple(indices.T)].reshape(-1, 6) * gain
    diagnostics["point_fit_relative_empty_field_error"] = relative(
        aperture_true - aperture_point * gain, aperture_true,
    )
    return z_radiation, b_finite, b_point, diagnostics


def assemble(box, layout, point_fit=False):
    began = perf_counter()
    cell_count = 5 if isinstance(box, SpectralBox) else 7
    indices, occupancy = material_cells(box, layout.specimen, cell_count)
    z_radiation, finite, point, diagnostics = empty_response(box, layout, indices, point_fit)
    green = box.restricted(indices, indices)
    diagnostics.update(
        grid=list(box.shape), material_cells=len(indices), voxel=float(np.prod(box.spacing)),
        weighted_volume=float(np.sum(occupancy) * np.prod(box.spacing)),
        material_reciprocity=reciprocal_error(green),
        setup_seconds=perf_counter() - began,
    )
    return SimpleNamespace(
        indices=indices, occupancy=occupancy, finite=finite, point=point, green=green,
        z_radiation=z_radiation, voxel=np.prod(box.spacing), layout=layout,
        identity=np.eye(3 * len(indices)), diagnostics=diagnostics,
    )


def tune_empty(z_radiation, tuning):
    reference = float(np.median(z_radiation.diagonal().real))
    if reference <= 0:
        raise ArithmeticError("non-positive modal radiation resistance")
    local = np.diag(tuning * reference - 1j * z_radiation.diagonal().imag)
    return local, reference


def material_response(model, anisotropy, scale=1.0, point=False):
    drive = model.point if point else model.finite
    contrast = np.diag(DIAGONAL_CONTRAST) + anisotropy * TRANSVERSE_COUPLING
    tensor = -1j * OMEGA * scale * model.occupancy[:, None, None] * contrast[None]
    v_size = 3 * len(tensor)
    xg = np.einsum("pij,pjk->pik", tensor, model.green.reshape(-1, 3, v_size))
    xb = np.einsum("pij,pjk->pik", tensor, drive.reshape(-1, 3, 6))
    operator = model.identity - xg.reshape(v_size, v_size)
    rhs = xb.reshape(-1, 6)
    current = linalg.solve(operator, rhs, assume_a="gen", check_finite=False)
    d_z = -model.voxel * drive.T @ current
    error = relative(operator @ current - rhs, rhs)
    return d_z, current, error


def voltage_state_check(model, z_b, contrast, expected):
    u_b = linalg.inv(z_b)
    drive = model.finite
    green_v = model.green + model.voxel * drive @ u_b @ drive.T
    tensor = -1j * OMEGA * model.occupancy[:, None, None] * contrast[None]
    size = 3 * len(tensor)
    xg = np.einsum("pij,pjk->pik", tensor, green_v.reshape(-1, 3, size))
    drive_v = drive @ u_b
    xb = np.einsum("pij,pjk->pik", tensor, drive_v.reshape(-1, 3, 6))
    j_v = linalg.solve(model.identity - xg.reshape(size, size), xb.reshape(-1, 6),
                      assume_a="gen", check_finite=False)
    delta = model.voxel * drive_v.T @ j_v
    return relative(delta - expected, expected)


def raw_wave(u, reference):
    identity = np.eye(len(u))
    return linalg.solve((identity + reference * u).T, (identity - reference * u).T).T


def predictions(d_z, z_b, reference, arm="full"):
    u_b = linalg.inv(z_b)
    loop = u_b @ d_z
    u_full = linalg.inv(z_b + d_z)
    delta = -loop @ u_full
    if arm == "no_feedback":
        delta = -loop @ u_b
    if arm == "no_cross":
        delta[CROSS] = 0.0
    wave_b = raw_wave(u_b, reference)
    return delta, raw_wave(u_b + delta, reference) - wave_b


def simulate_on_grid(ppw, layout, anisotropies, scale_values, local=None, reference=None):
    began = perf_counter()
    box = make_box(YeeBox, ppw)
    model = assemble(box, layout)
    if local is None:
        local, reference = tune_empty(model.z_radiation, layout.tuning)
    z_b = model.z_radiation + local
    records = {}
    for anisotropy, scale in zip(anisotropies, scale_values):
        d_z, current, error = material_response(model, anisotropy, scale)
        delta, wave = predictions(d_z, z_b, reference)
        removed, wave_removed = predictions(d_z, z_b, reference, "no_feedback")
        loop = linalg.solve(z_b, d_z)
        u_b = linalg.inv(z_b)
        augmented = np.eye(6) + loop
        evals = np.linalg.eigvalsh(
            (z_b + d_z + (z_b + d_z).conj().T) / 2,
        )
        records[float(anisotropy), float(scale)] = {
            "d_z": d_z, "delta": delta, "wave": wave,
            "dropped_feedback": removed, "wave_dropped_feedback": wave_removed,
            "minimum_loaded_resistance": float(evals.min()),
            "residual": error, "delta_reciprocity": reciprocal_error(delta),
            "loop_spectral_norm": float(linalg.norm(loop, 2)),
            "smallest_sigma_i_plus_loop": float(linalg.svdvals(augmented)[-1]),
            "schur_identity_error": relative(delta - removed + loop @ delta, delta),
            "loop_operator_error": relative(delta - (linalg.inv(z_b + d_z) - u_b), delta),
        }
        record = records[float(anisotropy), float(scale)]
        contrast = scale * (np.diag(DIAGONAL_CONTRAST) + anisotropy * TRANSVERSE_COUPLING)
        if anisotropy == 0 or (anisotropy > 0 and scale == 1):
            record["voltage_state_error"] = voltage_state_check(model, z_b, contrast, delta)
        if anisotropy == 0:
            e = model.finite + model.green @ current
            dx = -1j * OMEGA * scale * model.occupancy[:, None, None] * TRANSVERSE_COUPLING[None]
            directional = np.einsum("pij,pjs->pis", dx, e.reshape(-1, 3, 6))
            dz_derivative = -model.voxel * e.T @ directional.reshape(-1, 6)
            u_t = linalg.inv(z_b + d_z)
            record["d_delta_dt"] = -u_t @ dz_derivative @ u_t
            record["d_delta_without_feedback_dt"] = -u_b @ dz_derivative @ u_b
    diagnostics = dict(model.diagnostics)
    diagnostics["wall_seconds"] = perf_counter() - began
    return SimpleNamespace(records=records, local=local, z_b=z_b, reference=reference,
                           diagnostics=diagnostics)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def noise_matrix(rng, sigma):
    val = (rng.normal(size=np.count_nonzero(TRI)) + 1j * rng.normal(size=np.count_nonzero(TRI)))
    upper = np.zeros((6, 6), dtype=complex)
    upper[TRI] = (sigma / np.sqrt(2)) * val
    return upper + np.triu(upper, 1).T


def capture(output, reference_ppw, check_ppw):
    rng = np.random.default_rng(53261206)
    open_records, seal_records, contracts, seal = [], [], [], []
    geometry_records = {}
    for variant, layouts in (("parity", POLAR_LAYOUTS), ("feedback", FEEDBACK_LAYOUTS)):
        for layout in layouts:
            if variant == "parity":
                anisotropies = np.array([-0.8, 0.0, 0.8])[rng.permutation(3)].tolist()
                scales = [1.0] * 3
            else:
                anisotropies = [0.8] * (2 if layout.name == "far_tuned" else 1)
                scales = [1.0, 0.10] if layout.name == "far_tuned" else [1.0]
            fine = simulate_on_grid(reference_ppw, layout, anisotropies, scales)
            audit = simulate_on_grid(check_ppw, layout, anisotropies, scales,
                                     fine.local, fine.reference)
            if not geometry_records or layout.name == "parity_ellipsoid":
                strength = linalg.norm(fine.records[0.8, 1.0]["wave"][TRI])
                sigma = NOISE_FRACTION * strength / np.sqrt(np.count_nonzero(TRI))
                global_sigma = sigma
            else:
                sigma = global_sigma
            known_background = {
                "reference_impedance": fine.reference, "sigma_complex": float(sigma),
                "antenna_center_z": layout.antenna_z, "gap_lambda": layout.gap,
                "series_resistance_over_empty_reference": layout.tuning,
                "specimen_family": layout.specimen.name, "variant": variant,
            }
            geometry_records[layout.name] = {
                "fine": fine.diagnostics, "reference_check": audit.diagnostics,
                **known_background,
            }
            if variant == "parity":
                plus = fine.records[0.8, 1.0]["delta"]
                minus = fine.records[-0.8, 1.0]["delta"]
                zero = fine.records[0.0, 1.0]
                deriv = zero["d_delta_dt"]
                deriv0 = zero["d_delta_without_feedback_dt"]
                geometry_records[layout.name].update(
                    parity_relative=relative(minus - MIRROR @ plus @ MIRROR, plus),
                    co_pair_relative=relative((plus - minus)[~CROSS], plus),
                    cross_pair_relative=relative((plus + minus)[CROSS], plus),
                    zero_material_cross_ratio=relative(zero["delta"][CROSS], plus),
                    finite_cross_fraction=relative(plus[CROSS], plus),
                    odd_material_derivative_frobenius=float(linalg.norm(deriv[CROSS])),
                    no_feedback_odd_material_derivative_frobenius=float(linalg.norm(deriv0[CROSS])),
                    odd_derivative_feedback_factor=relative(deriv[CROSS], deriv0[CROSS]),
                )
            for ordinal, (anisotropy, scale) in enumerate(zip(anisotropies, scales), start=1):
                key = (anisotropy, scale)
                obs_id = f"pmv26c__{layout.name}__obs{ordinal:02d}"
                truth = fine.records[key]
                gridcheck = audit.records[key]
                noise = noise_matrix(rng, sigma)
                contracts.append({"observation_id": obs_id, "layout": layout.name, **known_background})
                seal.append({"observation_id": obs_id, "anisotropy": anisotropy, "scale": scale})
                open_records.append((truth["wave"] + noise, fine.z_b, fine.local))
                seal_records.append((truth, gridcheck, noise))
            print(f"capture {layout.name}: {fine.diagnostics['wall_seconds'] + audit.diagnostics['wall_seconds']:.2f}s",
                  flush=True)
    ids = np.array([entry["observation_id"] for entry in contracts])
    np.savez_compressed(
        output / "cavity_inputs.npz", ids=ids, wave_observed=np.stack([r[0] for r in open_records]),
        empty_z=np.stack([r[1] for r in open_records]), series_z=np.stack([r[2] for r in open_records]),
        fit_mask=FIT, holdout_mask=HOLD, double_holdout_mask=DOUBLE_HOLD, cross_mask=CROSS,
    )
    scalar_key = (
        "minimum_loaded_resistance", "residual", "delta_reciprocity", "loop_spectral_norm",
        "smallest_sigma_i_plus_loop", "schur_identity_error", "loop_operator_error", "voltage_state_error",
    )
    arrays = {key: np.stack([r[0][key] for r in seal_records]) for key in (
        "d_z", "delta", "wave", "dropped_feedback", "wave_dropped_feedback",
    )}
    arrays.update(check_wave=np.stack([r[1]["wave"] for r in seal_records]))
    arrays["noise"] = np.stack([r[2] for r in seal_records])
    np.savez_compressed(output / "cavity_scoring.npz", ids=ids, **arrays)
    for data, (truth, _, _) in zip(seal, seal_records):
        data.update({key: truth[key] for key in scalar_key if key in truth})
    write_json(output / "cavity_contract.json", {
        "acquisition": "independent Yee staggered edge/cell-center reference",
        "dimensions_lambda": LENGTHS, "frequency_normalized": 1.0,
        "epsilon_b": [EPS_BACKGROUND.real, EPS_BACKGROUND.imag],
        "reference_ppw": reference_ppw, "audit_ppw": check_ppw, "records": contracts,
    })
    write_json(output / "cavity_offline.json", {"records": seal, "geometry": geometry_records})


def minimize_direction(model, arm, z_b, zref, y, sigma):
    if arm == "no_cross":
        fit = FIT & ~CROSS
        limits = (0.0, 1.15)
    else:
        fit = FIT
        limits = (-1.15, 1.15)
    evaluations = 0

    def prediction(value):
        nonlocal evaluations
        evaluations += 1
        d_z, _, _ = material_response(model, value, point=(arm == "point"))
        return predictions(d_z, z_b, zref, arm)[1]

    def objective(value):
        residual = prediction(value)[fit] - y[fit]
        return float(np.mean(abs(residual / sigma)**2))

    start = perf_counter()
    grid = np.linspace(*limits, 11)
    values = np.array([objective(x) for x in grid])
    best = int(np.argmin(values))
    lower, upper = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    solution = optimize.minimize_scalar(objective, bounds=(lower, upper), method="bounded",
                                       options={"xatol": 0.002, "maxiter": 30})
    value = float(solution.x)
    if values[best] < solution.fun:
        value = float(grid[best])
    wave = prediction(value)
    fit_error = float(np.sqrt(np.mean(abs((wave[fit] - y[fit]) / sigma)**2)))
    return value, wave, {
        "parameter": value, "identified_parameter_sign": arm != "no_cross",
        "fit_noise_rms_units": fit_error, "model_evaluations": evaluations,
        "optimizer_converged": bool(solution.success),
        "seconds": perf_counter() - start, "fit_complex_channels": int(np.sum(fit)),
    }


def fit(output, inversion_ppw):
    """Uses public observations and backgrounds only. It never reads the scoring sidecar."""
    contracts = json.loads((output / "cavity_contract.json").read_text())["records"]
    open_input = np.load(output / "cavity_inputs.npz")
    box = make_box(SpectralBox, inversion_ppw)
    results, waves, ids = {}, {}, []
    for layout in POLAR_LAYOUTS:
        model = assemble(box, layout, point_fit=True)
        for index, record in enumerate(contracts):
            if record["layout"] != layout.name:
                continue
            observation_id = record["observation_id"]
            ids.append(observation_id)
            fits = {}
            waves[observation_id] = []
            for arm in ("full", "point", "no_feedback", "no_cross"):
                _, wave, metadata = minimize_direction(
                    model, arm, open_input["empty_z"][index], record["reference_impedance"],
                    open_input["wave_observed"][index], record["sigma_complex"],
                )
                fits[arm] = metadata
                waves[observation_id].append(wave)
            results[observation_id] = {"fits": fits, "operator": model.diagnostics}
            print(f"fit {observation_id}: " + ", ".join(
                f"{arm}={value['parameter']:+.4f}" for arm, value in fits.items()), flush=True)
    np.savez_compressed(output / "cavity_predictions.npz", ids=np.array(ids),
                        waves=np.stack([waves[obs] for obs in ids]))
    write_json(output / "cavity_fits.json", {"inversion_ppw": inversion_ppw, "records": results})


def rms(values):
    return float(np.sqrt(np.mean(abs(values)**2)))


def holdout_metrics(predicted, reference, mask, sigma):
    error = predicted[mask] - reference[mask]
    return {
        "relative": relative(error, reference[mask]), "absolute_rms": rms(error),
        "noise_rms_units": rms(error) / sigma,
    }


def score(output):
    # Only called after the online fit sidecar has been written.
    fit_results = json.loads((output / "cavity_fits.json").read_text())
    contracts = json.loads((output / "cavity_contract.json").read_text())
    offline = json.loads((output / "cavity_offline.json").read_text())
    public = np.load(output / "cavity_inputs.npz")
    truth = np.load(output / "cavity_scoring.npz")
    predicted = np.load(output / "cavity_predictions.npz")
    assert np.array_equal(public["ids"], truth["ids"])
    pred_ids = predicted["ids"].tolist()
    layouts = {layout.name: layout for layout in (*POLAR_LAYOUTS, *FEEDBACK_LAYOUTS)}
    box = make_box(SpectralBox, fit_results["inversion_ppw"])
    all_results, offline_arrays = [], []
    arms = ("full", "point", "no_feedback", "no_cross")
    fit_rank = {}
    for layout_name, layout in layouts.items():
        model = assemble(box, layout, point_fit=True)
        for index, (contract, sealed) in enumerate(zip(contracts["records"], offline["records"])):
            if contract["layout"] != layout_name:
                continue
            obs_id = contract["observation_id"]
            assert obs_id == sealed["observation_id"] == public["ids"][index]
            sigma = contract["sigma_complex"]
            z_b, zref = public["empty_z"][index], contract["reference_impedance"]
            ideal = truth["wave"][index]
            removed = truth["wave_dropped_feedback"][index]
            mesh_check = truth["check_wave"][index]
            actual_rms = rms(truth["noise"][index][TRI])
            current = {
                **contract, **sealed, "actual_noise_rms": actual_rms,
                "reference_full_grid_change": holdout_metrics(mesh_check, ideal, TRI, sigma),
                "reference_double_holdout_grid_change": holdout_metrics(
                    mesh_check, ideal, DOUBLE_HOLD, sigma,
                ),
                "true_wave_feedback_omission": holdout_metrics(removed, ideal, TRI, sigma),
                "true_cross_wave_fraction": relative(ideal[CROSS], ideal),
                "true_relative_admittance_feedback_omission": relative(
                    truth["delta"][index] - truth["dropped_feedback"][index], truth["delta"][index],
                ),
                "operator": model.diagnostics,
            }
            t, scale = sealed["anisotropy"], sealed["scale"]
            d_full, _, full_res = material_response(model, t, scale)
            d_point, _, point_res = material_response(model, t, scale, point=True)
            raw_at_truth = np.stack([
                predictions(d_point if arm == "point" else d_full, z_b, zref, arm)[1]
                for arm in arms
            ])
            offline_arrays.append((obs_id, raw_at_truth))
            current.update(
                reference_precision_pass=current["reference_full_grid_change"]["noise_rms_units"] <= 0.25,
                stronger_than_three_noise_rms=current["true_wave_feedback_omission"]["noise_rms_units"] > 3,
                material_linear_system_max_relative_residual=max(full_res, point_res, sealed["residual"]),
                fixed_material={
                    arm: {"all": holdout_metrics(raw, ideal, TRI, sigma),
                          "holdout": holdout_metrics(raw, ideal, HOLD, sigma),
                          "cross": holdout_metrics(raw, ideal, TRI & CROSS, sigma)}
                    for arm, raw in zip(arms, raw_at_truth)
                },
                coarse_aperture_swap=holdout_metrics(raw_at_truth[1], raw_at_truth[0], TRI, sigma),
                coarse_feedback_swap=holdout_metrics(raw_at_truth[2], raw_at_truth[0], TRI, sigma),
            )
            if obs_id in pred_ids:
                estimates = fit_results["records"][obs_id]["fits"]
                waves = predicted["waves"][pred_ids.index(obs_id)]
                current["fits"] = {}
                for arm, wave in zip(arms, waves):
                    entry = estimates[arm]
                    value = entry["parameter"]
                    error = abs(abs(value) - abs(t)) if arm == "no_cross" else abs(value - t)
                    current["fits"][arm] = {
                        **entry, "absolute_material_parameter_error": error,
                        "positive_negative_correct": (
                            bool(value * t > 0) if t and arm != "no_cross" else None
                        ),
                        "held": holdout_metrics(wave, ideal, HOLD, sigma),
                        "double_held": holdout_metrics(wave, ideal, DOUBLE_HOLD, sigma),
                        "held_cross": holdout_metrics(wave, ideal, TRI & HOLD & CROSS, sigma),
                        "double_held_cross": holdout_metrics(wave, ideal, DOUBLE_HOLD & CROSS, sigma),
                    }
            all_results.append(current)

    max_schur = max(max(r["schur_identity_error"], r["loop_operator_error"],
                        r.get("voltage_state_error", 0.0)) for r in all_results)
    max_parity = max(offline["geometry"][layout.name]["parity_relative"] for layout in POLAR_LAYOUTS)
    assert max_schur < 2e-9
    assert max_parity < 2e-9
    assert min(row["minimum_loaded_resistance"] for row in all_results) > 0
    signs = [row for row in all_results if row["variant"] == "parity" and row["anisotropy"] != 0]
    for arm in arms:
        filtered = [row["fits"][arm] for row in signs]
        signs_correct = [r["positive_negative_correct"] for r in filtered
                         if r["positive_negative_correct"] is not None]
        fit_rank[arm] = {
            "paired_signed_readouts": len(filtered), "independent_specimens": len(SPECIMENS),
            "signs_decided": len(signs_correct), "signs_correct": sum(signs_correct),
            "median_signed_case_material_parameter_error": float(np.median([
                row["absolute_material_parameter_error"] for row in filtered
            ])),
            "median_held_cross_error_noise_rms_units": float(np.median([
                row["held_cross"]["noise_rms_units"] for row in filtered
            ])),
            "median_double_held_cross_error_noise_rms_units": float(np.median([
                row["double_held_cross"]["noise_rms_units"] for row in filtered
            ])),
        }
    np.savez_compressed(output / "cavity_fixed_material.npz",
                        ids=np.array([r[0] for r in offline_arrays]),
                        wave=np.stack([r[1] for r in offline_arrays]))
    summary = {
        "status": "synthetic full-wave pilot using finite current mode ports",
        "yee_reference_ppw": contracts["reference_ppw"], "yee_grid_check_ppw": contracts["audit_ppw"],
        "spectral_inversion_ppw": fit_results["inversion_ppw"], "yee_kernel_independent_tests": verify(),
        "independent_specimens": len(SPECIMENS), "observation_records": len(all_results),
        "max_schur_relative_error": max_schur, "max_mirror_relative_error": max_parity,
        "reference_precision_passes": sum(r["reference_precision_pass"] for r in all_results),
        "reference_precision_gate_in_noise_rms_units": 0.25,
        "held_channels": {"single_or_double": int(np.sum(HOLD)), "double": int(np.sum(DOUBLE_HOLD))},
        "aggregate_signed_parity_cases": fit_rank, "geometries": offline["geometry"],
        "records": all_results,
    }
    write_json(output / "cavity_summary.json", summary)
    print(json.dumps({
        "max_schur": max_schur, "max_parity": max_parity, "sign_metrics": fit_rank,
        "reference_pass": summary["reference_precision_passes"],
    }, ensure_ascii=False, indent=2), flush=True)


def refine(output, refinement_ppw):
    """Recheck both native empty-port and shared calibration discretization."""
    contracts = json.loads((output / "cavity_contract.json").read_text())
    labels = json.loads((output / "cavity_offline.json").read_text())["records"]
    public = np.load(output / "cavity_inputs.npz")
    original = np.load(output / "cavity_scoring.npz")
    rows, matrix_data = [], []
    for layout in (*POLAR_LAYOUTS, *FEEDBACK_LAYOUTS):
        members = [i for i, r in enumerate(contracts["records"]) if r["layout"] == layout.name]
        metadata = contracts["records"][members[0]]
        parameters = [labels[i]["anisotropy"] for i in members]
        scales = [labels[i]["scale"] for i in members]
        z_b = public["empty_z"][members[0]]
        resistance = public["series_z"][members[0]]
        ref = metadata["reference_impedance"]
        high = simulate_on_grid(refinement_ppw, layout, parameters, scales, resistance, ref)
        low = simulate_on_grid(contracts["audit_ppw"], layout, parameters, scales, resistance, ref)
        for index, t, scale in zip(members, parameters, scales):
            sigma = contracts["records"][index]["sigma_complex"]
            solution = high.records[t, scale]
            ideal = original["wave"][index]
            material_locked_high = predictions(solution["d_z"], z_b, ref)[1]
            material_locked_low = predictions(low.records[t, scale]["d_z"], z_b, ref)[1]
            matrix_data.append((labels[index]["observation_id"], solution["wave"],
                                material_locked_high, material_locked_low, high.z_b))
            cross = ideal[TRI & CROSS]
            cross_high = material_locked_high[TRI & CROSS]
            row = {
                **labels[index], "layout": layout.name,
                "empty_high_vs_original_relative": relative(high.z_b - z_b, z_b),
                "high_native_vs_original": holdout_metrics(solution["wave"], ideal, TRI, sigma),
                "high_shared_background_vs_original": holdout_metrics(
                    material_locked_high, ideal, TRI, sigma,
                ),
                "audit_shared_background_vs_original": holdout_metrics(
                    material_locked_low, ideal, TRI, sigma,
                ),
                "cross_signal_rms_over_noise": rms(cross) / sigma,
                "cross_phase_overlap_shared_background": (
                    float(np.vdot(cross, cross_high).real / (
                        linalg.norm(cross) * linalg.norm(cross_high)
                    )) if linalg.norm(cross) > 1e-9 else None
                ),
                "high_native_feedback_omission": holdout_metrics(
                    solution["wave_dropped_feedback"], solution["wave"], TRI, sigma,
                ),
            }
            rows.append(row)
        print(f"refine {layout.name}: {high.diagnostics['wall_seconds']:.2f}s", flush=True)
    np.savez_compressed(
        output / "cavity_refine_observables.npz", ids=np.array([r[0] for r in matrix_data]),
        high_native=np.stack([r[1] for r in matrix_data]),
        high_shared_background=np.stack([r[2] for r in matrix_data]),
        audit_shared_background=np.stack([r[3] for r in matrix_data]),
        high_empty_z=np.stack([r[4] for r in matrix_data]),
    )
    write_json(output / "cavity_refinement.json", {
        "reference_ppw": contracts["reference_ppw"], "audit_ppw": contracts["audit_ppw"],
        "added_ppw": refinement_ppw, "records": rows,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-ppw", type=int, default=40)
    parser.add_argument("--audit-ppw", type=int, default=32)
    parser.add_argument("--inverse-ppw", type=int, default=24)
    parser.add_argument("--refine-ppw", type=int, default=48)
    parser.add_argument("--stage", choices=("all", "acquire", "fit", "score", "refine"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reference_ppw <= args.audit_ppw:
        parser.error("the highest Yee reference grid must be finer than its check")
    if args.stage in ("all", "acquire"):
        capture(args.output, args.reference_ppw, args.audit_ppw)
    if args.stage in ("all", "fit"):
        fit(args.output, args.inverse_ppw)
    if args.stage in ("all", "score"):
        score(args.output)
    if args.stage in ("all", "refine"):
        refine(args.output, args.refine_ppw)


if __name__ == "__main__":
    main()
