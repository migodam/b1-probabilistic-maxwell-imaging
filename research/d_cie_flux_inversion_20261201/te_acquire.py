"""Freeze clean and noisy synthetic in-plane-E observations and separate labels."""
import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import __version__ as scipy_version

from te_analytic import cylinder_scattered
from te_fvm import TEFluxReference
from te_operator import TEOperator

N = 24
PITCH_FINE = 113
PITCH_CHECK = 89
SIDE = 2.0
K = 2 * np.pi
NOISE_LEVELS = (5, 10, 20)
SEED = 20261201

# Parameters are frozen before accessing any inversion results. Relative eps
# values at material points span [3, 8]; vacuum is 1.
SHELL = (
    (-.08, .03, .51, .44, .31, .23, .02, -.015, .16, 3.0),
    (.05, -.06, .53, .44, .28, .29, -.06, .018, -.35, 4.65),
    (.02, .04, .55, .49, .36, .30, .00, .05, .33, 6.3),
    (-.05, -.05, .54, .46, .32, .26, -.05, -.035, -.2, 8.0),
)
NESTED = (
    (.02, -.04, .63, .58, .45, .35, .29, .25, .116, .094, .08, 3.0, 4.15),
    (-.03, -.03, .62, .56, .43, .38, .29, .29, .120, .135, -.23, 4.65, 3.3),
    (.03, .06, .64, .55, .44, .36, .29, .26, .128, .104, .45, 6.3, 5.1),
    (-.04, .02, .64, .60, .46, .42, .31, .28, .116, .099, -.36, 8.0, 6.45),
)
AUSTRIA = (
    (0.0, -.20, .40, .37, .22, .20, -.275, .275, .31, .15, .14, -.08, 3.0, 3.5),
    (.035, -.21, .41, .40, .24, .245, -.31, .255, .34, .14, .15, .3, 4.65, 3.7),
    (-.05, -.20, .43, .38, .25, .21, -.285, .28, .335, .16, .13, -.4, 6.3, 4.4),
    (.035, -.22, .42, .41, .24, .285, -.28, .29, .33, .145, .16, .15, 8.0, 6.1),
)
IRREGULAR = (
    (.01, .02, .45, .34, .21, .145, .20, -.02, .55, .12, -.03, 3.0, 3.5),
    (-.03, .10, .45, .37, .22, .14, -.63, .12, .67, -.14, .04, 4.65, 3.4),
    (.025, -.07, .45, .34, .23, .16, .35, .11, .54, -.18, .03, 6.3, 4.1),
    (-.055, .02, .49, .32, .215, .15, -.34, -.03, .62, .23, .015, 8.0, 6.0),
)
FAMILIES = ("shell", "nested", "austria", "irregular")


def ellipse(x, y, a, b):
    return (x / a)**2 + (y / b)**2 < 1


def rotate(x, y, angle):
    c, s = np.cos(angle), np.sin(angle)
    return c * x + s * y, -s * x + c * y


def shape_masks(x, y, object_index):
    """Return physical material labels, the geometric void and family name."""
    family, index = divmod(object_index, 4)
    if family == 0:
        cx, cy, a, b, ai, bi, vx, vy, ang, eps = SHELL[index]
        x, y = rotate(x - cx, y - cy, ang)
        inner = ellipse(x - vx, y - vy, ai, bi)
        outer = ellipse(x, y, a, b)
        return np.where(outer & ~inner, eps, 1.0), inner, FAMILIES[family]
    if family == 1:
        cx, cy, a, b, ag, bg, ai, bi, ac, bc, ang, eps, eps_inner = NESTED[index]
        x, y = rotate(x - cx, y - cy, ang)
        outer = ellipse(x, y, a, b)
        gap = ellipse(x, y, ag, bg)
        inner = ellipse(x, y, ai, bi)
        core = ellipse(x - .015, y + .015, ac, bc)
        material = np.where(outer & ~gap, eps, np.where(inner & ~core, eps_inner, 1.0))
        return material, (gap & ~inner) | core, FAMILIES[family]
    if family == 2:
        cx, cy, a, b, ai, bi, dl, dr, dy, al, ar, ang, eps, eps_eyes = AUSTRIA[index]
        x, y = rotate(x, y, ang)
        inner = ellipse(x - cx, y - cy, ai, bi)
        ring = ellipse(x - cx, y - cy, a, b) & ~inner
        eyes = ellipse(x - dl, y - dy, al, al * .92) | ellipse(x - dr, y - dy, ar, ar * 1.08)
        return np.where(ring, eps, np.where(eyes, eps_eyes, 1.0)), inner, FAMILIES[family]
    cx, cy, a, b, ai, bi, ang, phase, offset, offset_y, cx_void, eps, eps_lobe = IRREGULAR[index]
    x, y = rotate(x - cx, y - cy, ang)
    phi = np.arctan2(y / b, x / a)
    deformed = (x / a)**2 + (y / b)**2 < (
        1 + .16 * np.sin(3 * phi + phase) + .09 * np.cos(5 * phi + 2 * phase)
    )**2
    void = ellipse(x - cx_void, y + .045, ai, bi)
    lobe = ellipse(x - offset, y - offset_y, .13 + .014 * index, .105 + .022 * index)
    secondary_lobe = ellipse(x + .36, y - .30, .115, .11) if index % 2 == 0 else np.zeros_like(lobe)
    return np.where(deformed & ~void, eps, np.where(lobe | secondary_lobe, eps_lobe, 1.0)), void, FAMILIES[family]


def sample_geometry(x, y, cell_width, shape_fn, samples):
    """Average each analytic indicator over a cell with subcell midpoint samples."""
    eps = np.zeros_like(x)
    material = np.zeros_like(x)
    cavities = np.zeros_like(x)
    for oy in (np.arange(samples) + .5) / samples - .5:
        for ox in (np.arange(samples) + .5) / samples - .5:
            point_eps, is_void, _ = shape_fn(x + ox * cell_width, y + oy * cell_width)
            eps += point_eps
            material += point_eps > 1
            cavities += is_void
    return eps / samples**2, material / samples**2, cavities / samples**2


def geometry():
    """Global source and receiver indices remain stable across both apertures."""
    source_angles = 2 * np.pi * (np.arange(18) + .17) / 18
    rx_angles = 2 * np.pi * (np.arange(36) + .41) / 36
    rx_xy = 2.3 * np.stack((np.cos(rx_angles), np.sin(rx_angles)), axis=1)
    rx_pol = np.stack((-np.sin(rx_angles), np.cos(rx_angles)), axis=1)
    tx_index = np.arange(18)
    rx_index = np.arange(36)
    held_tx = tx_index % 3 == 2
    held_rx = rx_index % 3 == 2
    fit = {
        "full": (tx_index[~held_tx], rx_index[~held_rx]),
        "half": (tx_index[~held_tx & (source_angles < np.pi)], rx_index[~held_rx & (rx_angles < np.pi)]),
    }
    assert {key: (len(tx), len(rx)) for key, (tx, rx) in fit.items()} == {
        "full": (12, 24), "half": (6, 12)
    }
    return source_angles, rx_xy, rx_pol, fit, tx_index[held_tx], rx_index[held_rx]


def save_npz(path, **payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp_path, **payload)
    temp_path.replace(path)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_operator(pitch):
    theta, rx_xy, rx_pol, _, _, _ = geometry()
    theta = theta[[0, 3, 8]]
    radial = rx_xy / np.linalg.norm(rx_xy, axis=1, keepdims=True)
    rx_xy = np.concatenate((rx_xy, rx_xy))
    rx_pol = np.concatenate((rx_pol, radial))
    checks = (
        ("dielectric_cylinder", [.34], [3.9]),
        ("dielectric_shell", [.275, .49], [1., 6.3]),
        ("high_contrast_cylinder", [.29], [8.]),
    )
    records = []
    coarse = TEOperator(N, SIDE, K)
    incident = coarse.incident(theta)
    receiver = coarse.receivers(rx_xy, rx_pol)
    geometry_set = [
        ("inverse_disk_dyadic", N, None),
        ("flux_fv_reduced", PITCH_CHECK, TEFluxReference(PITCH_CHECK)),
        ("flux_fv_production", pitch, TEFluxReference(pitch)),
        ("flux_fv_pml_sensitivity", pitch, TEFluxReference(pitch, pml_start=2.62, damping=4.8)),
    ]
    for name, radii, eps_layers in checks:
        def radial_shape(x, y):
            radius = np.hypot(x, y)
            layer = np.searchsorted(radii, radius, side="right")
            eps = np.array([*eps_layers, 1.])[layer]
            return eps, np.zeros_like(radius, dtype=bool), name

        analytic = cylinder_scattered(K, rx_xy, rx_pol, theta, radii, eps_layers)
        for method, resolution, op in geometry_set:
            if op is None:
                eps, _, _ = sample_geometry(coarse.x, coarse.y, coarse.h, radial_shape, 24)
                e, diagnostics = coarse.solve(eps, incident, rtol=2e-10)
                scattered = receiver @ ((eps - 1)[..., None, None] * e).reshape(-1, len(theta))
                gauss_flux_residual = None
            else:
                f, diagnostics = op.solve(radial_shape, theta, samples=12)
                scattered = op.receivers(f["scattered_h"], rx_xy, rx_pol)
                _, _, gauss_flux_residual = op.electric_components(f)
            errors = {}
            for key, channels in (("vector", slice(None)), ("tangent", slice(36)), ("radial", slice(36, None))):
                errors[key] = float(np.linalg.norm(scattered[channels] - analytic[channels]) / np.linalg.norm(analytic[channels]))
            records.append({
                "test": name, "method": method, "resolution": resolution,
                "relative_port_errors": errors, "source_diagnostics": diagnostics,
                "relative_discrete_gauss_flux_residual": gauss_flux_residual,
            })
            print(f"{name} {method}: tangential relative error {errors['tangent']:.3%}", flush=True)
    rng = np.random.default_rng(555)
    x = rng.standard_normal((N, N, 2, 3)) + 1j * rng.standard_normal((N, N, 2, 3))
    y = rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
    relative_adjoint_error = abs(np.vdot(coarse.apply(x), y) - np.vdot(x, coarse.adjoint(y))) / (
        np.linalg.norm(x) * np.linalg.norm(y)
    )
    return {"analytic_tests": records, "relative_euclidean_adjoint_error": float(relative_adjoint_error)}


def acquire_objects(output, pitch, object_indices, convergence=False):
    theta, rx_xy, rx_pol, fit, held_tx, held_rx = geometry()
    op_coarse = TEOperator(N, SIDE, K)
    started_wall, started_cpu = perf_counter(), process_time()
    op_fine = TEFluxReference(pitch, k=K)
    op_check = TEFluxReference(PITCH_CHECK, k=K)
    if np.any(np.isclose(op_coarse.axis[:, None], op_fine.axis, atol=1e-13, rtol=0)):
        raise ValueError("Fine H and inverse grid share spatial nodes")
    fine_nodes = np.flatnonzero(np.abs(op_fine.axis) < 1 - 1e-13)
    fine_slice = slice(fine_nodes[0], fine_nodes[-1] + 1)
    fine_edges = slice(fine_nodes[0], fine_nodes[-1])
    fine_axis = op_fine.axis[fine_slice]
    x_fine, y_fine = np.meshgrid(fine_axis, fine_axis)
    geometry_cost = {
        "fine_init_wall_seconds": perf_counter() - started_wall,
        "fine_init_process_seconds": process_time() - started_cpu,
        "numpy": np.__version__, "scipy": scipy_version, "platform": platform.platform(),
        "fine_nodes_per_wavelength_in_object_region": pitch, "n_inverse": N,
        "finite_volume_axis_nodes": op_fine.n, "side_wavelengths": SIDE, "wave_number": K,
        "coordinate_centers_intersection": [],
        "pml_start": op_fine.pml_start, "pml_width": op_fine.pml_width,
        "coordinate_stretch_damping": op_fine.damping,
        "blas_environment": {name: os.getenv(name) for name in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        )},
    }
    save_json(output / "forward_environment.json", geometry_cost)
    for object_index in object_indices:
        object_wall, object_cpu = perf_counter(), process_time()
        oid = f"dfi26-{object_index + 1:03d}"
        shape_fn = lambda x, y: shape_masks(x, y, object_index)
        _, _, family = shape_fn(0., 0.)
        eps_fine, _, _ = sample_geometry(x_fine, y_fine, 1 / pitch, shape_fn, 8)
        truth, fraction, void_fraction = sample_geometry(
            op_coarse.x, op_coarse.y, op_coarse.h, shape_fn, 24
        )
        f, diagnostics = op_fine.solve(shape_fn, theta, samples=12)
        if not np.all(np.isfinite(diagnostics["relative_residuals"])) or max(diagnostics["relative_residuals"]) > 1e-8:
            raise RuntimeError(f"Fine physical solve failed for {oid}")
        ports_clean = op_fine.receivers(f["scattered_h"], rx_xy, rx_pol)
        ex, ey, gauss_residual = op_fine.electric_components(f)
        del f
        save_npz(
            output / "field_reference" / f"{oid}.npz", object_id=oid,
            x_nodes=fine_axis, y_nodes=fine_axis,
            x_mid=op_fine.mid[fine_edges], y_mid=op_fine.mid[fine_edges],
            total_ex_staggered=ex[fine_edges, fine_slice].astype(np.complex64),
            total_ey_staggered=ey[fine_slice, fine_edges].astype(np.complex64),
            theta=theta, truth_fine=eps_fine.astype(np.float32),
        )
        del ex, ey
        rng = np.random.default_rng(np.random.SeedSequence([SEED, object_index]))
        standard_noise = (rng.standard_normal(ports_clean.shape) + 1j * rng.standard_normal(ports_clean.shape)) / np.sqrt(2)
        audits = []
        train_records = []
        noise_scales = {}
        for aperture, (tx, rx) in fit.items():
            view = np.ix_(rx, tx)
            noise_scales[aperture] = np.linalg.norm(ports_clean[view]) / np.linalg.norm(standard_noise[view])
            for requested in NOISE_LEVELS:
                case_id = f"{oid}__{aperture}__n{requested:02d}"
                observed = ports_clean[view] + (requested / 100) * noise_scales[aperture] * standard_noise[view]
                realized = np.linalg.norm(observed - ports_clean[view]) / np.linalg.norm(ports_clean[view])
                path = output / "train" / f"{case_id}.npz"
                save_npz(
                    path, case_id=case_id, object_id=oid, aperture=aperture, obs=observed,
                    theta=theta[tx], rx_xy=rx_xy[rx], rx_pol=rx_pol[rx],
                    tx_idx=tx, rx_idx=rx, rx_indices=rx, tx_indices=tx,
                    n=N, side=SIDE, k=K, eps_min=1.0, eps_max=8.0, noise_level=requested / 100,
                    nominal_noise_level=requested / 100,
                )
                train_records.append({
                    "case_id": case_id, "object_id": oid, "aperture": aperture,
                    "noise_level_nominal": requested / 100, "noise_level_realized": float(realized),
                    "source_count": len(tx), "receiver_count": len(rx),
                    "tx_idx": " ".join(map(str, tx)), "rx_idx": " ".join(map(str, rx)),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "path": str(path.relative_to(output)),
                })
        if convergence:
            check_theta = theta[[0, 7, 14]]
            f_check, check_diagnostics = op_check.solve(shape_fn, check_theta, samples=12)
            check_ports = op_check.receivers(f_check["scattered_h"], rx_xy, rx_pol)
            ref = ports_clean[:, [0, 7, 14]]
            audits.append({
                "reference_points_per_wavelength": pitch,
                "check_points_per_wavelength": PITCH_CHECK,
                "source_indices": [0, 7, 14],
                "relative_port_difference": float(np.linalg.norm(check_ports - ref) / np.linalg.norm(ref)),
                "check_diagnostics": check_diagnostics,
            })
        hold_view = np.ix_(held_rx, held_tx)
        # The optimizer can open data/train exclusively. All labels and
        # the clean/noisy observations outside the fit live here.
        save_npz(
            output / "offline" / f"{oid}.npz", object_id=oid, family=family,
            truth=truth, material_fraction=fraction, cavity_fraction=void_fraction,
            void_strict=(void_fraction >= 1 - 1e-10) & (fraction == 0),
            material_strict=fraction >= 1 - 1e-10, background_strict=fraction == 0,
            interface_fraction=(fraction > 0) & (fraction < 1),
            x=op_coarse.x, y=op_coarse.y,
            truth_fine=eps_fine.astype(np.float32), x_fine=x_fine, y_fine=y_fine,
            n=N, side=SIDE, k=K, n_fine=len(fine_axis),
            all_theta=theta, all_rx_xy=rx_xy, all_rx_pol=rx_pol,
            obs_clean=ports_clean, noise_draw=standard_noise,
            noise_unit_full=noise_scales["full"] * standard_noise,
            noise_unit_half=noise_scales["half"] * standard_noise,
            theta_hold=theta[held_tx], rx_xy_hold=rx_xy[held_rx], rx_pol_hold=rx_pol[held_rx],
            tx_idx_hold=held_tx, rx_idx_hold=held_rx, obs_hold_clean=ports_clean[hold_view],
            noise_unit_hold_full=noise_scales["full"] * standard_noise[hold_view],
            noise_unit_hold_half=noise_scales["half"] * standard_noise[hold_view],
        )
        object_record = {
            "object_id": oid, "family": family, "shape_provenance": "dfi26 analytic geometry 2026-12-01",
            "generator": "te_acquire.py; independent 2D H_z conservative finite volume/PML",
            "exposure": "newly generated, synthetic; no material or held fields exposed in data/train",
            "training_label_exposure": "none", "positive_material_mean_eps_r": float(
                (truth.sum() - truth.size + fraction.sum()) / fraction.sum()
            ),
            "fine_eps_r_max": float(eps_fine.max()),
            "fine_eligibility_relative_residual_max": max(diagnostics["relative_residuals"]),
            "fine_gauss_flux_residual": gauss_residual, "source_diagnostics": diagnostics,
            "convergence": audits, "observations": train_records,
            "process_seconds": process_time() - object_cpu, "wall_seconds": perf_counter() - object_wall,
            "offline_path": f"offline/{oid}.npz",
            "staggered_field_path": f"field_reference/{oid}.npz",
        }
        save_json(output / "metadata" / f"{oid}.json", object_record)
        convergence_text = f", grid difference {audits[0]['relative_port_difference']:.3%}" if audits else ""
        print(f"{oid} {family}: {object_record['wall_seconds']:.2f} s, "
              f"max solve residual {object_record['fine_eligibility_relative_residual_max']:.2e}"
              f"{convergence_text}", flush=True)
    objects = [json.loads(path.read_text()) for path in sorted((output / "metadata").glob("dfi26-*.json"))]
    rows = [obs for rec in objects for obs in rec["observations"]]
    with (output / "observations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--pitch", type=int, default=PITCH_FINE, help="fine points per wavelength in object ROI")
    parser.add_argument("--objects", default="all", help="all or comma-separated 1-based IDs")
    parser.add_argument("--mode", choices=("all", "validate", "acquire"), default="all")
    parser.add_argument("--convergence", action="store_true")
    args = parser.parse_args()
    if args.mode in ("all", "validate"):
        validation = validate_operator(args.pitch)
        save_json(args.output / "analytic_validation.json", validation)
    if args.mode in ("all", "acquire"):
        objects = range(16) if args.objects == "all" else [int(index) - 1 for index in args.objects.split(",")]
        acquire_objects(args.output, args.pitch, objects, args.convergence)


if __name__ == "__main__":
    main()
