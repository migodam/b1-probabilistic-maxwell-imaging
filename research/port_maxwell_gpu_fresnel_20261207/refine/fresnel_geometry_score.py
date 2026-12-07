"""Offline nominal geometry scoring. This module only consumes frozen material arrays."""

import argparse
import json
from pathlib import Path

import numpy as np


THRESHOLD_CHI = 0.5
SUBCELLS = 8
SOURCE = "https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/pdf"
COMPANION = "https://www.fresnel.fr/perso/chaumet/articlepdf/Chaumet_IP_09.pdf"
CATALOG = "https://www.fresnel.fr/3Ddatabase/parameters.php"
TARGETS = {"target-01": "TwoCubes", "target-02": "Cylinder", "target-03": "CubeSpheres"}
FRAMES = {
    "TwoCubes": {
        "figure": 5, "epsilon": 2.35, "slices_mm": (12.5, -12.5, 37.5),
        "variants": ("caption_xy_reversal", "catalog_epsilon_2p30"),
        "nominal_placement": "Axis-aligned cubes with centers (+12.5,-12.5,37.5) and "
                             "(-12.5,+12.5,62.5) mm and edges 25 mm.",
    },
    "Cylinder": {
        "figure": 6, "epsilon": 3.05, "slices_mm": (0., 0., 0.),
        "variants": ("chaumet_y_axis",),
        "nominal_placement": "Horizontal cylinder along x, centered at (0,0,0) by convention. "
                             "Radius 40 mm and length 80 mm.",
    },
    "CubeSpheres": {
        "figure": 7, "epsilon": 2.6, "slices_mm": (0., 0., 15.9),
        "variants": ("outer_envelope",),
        "nominal_placement": "27 balls of radius 7.95 mm. Lattice centers are "
                             "x,y in {-15.9,0,+15.9} mm and z in {0,15.9,31.8} mm.",
    },
}
CUBE_CENTERS_MM = ((12.5, -12.5, 37.5), (-12.5, 12.5, 62.5))


def _inside(target, x, y, z, variant):
    if target == "TwoCubes":
        sign = -1 if variant == "caption_xy_reversal" else 1
        contained = False
        for cx, cy, cz in CUBE_CENTERS_MM:
            contained = contained | (
                (abs(x - sign * cx) <= 12.5)
                & (abs(y - sign * cy) <= 12.5)
                & (abs(z - cz) <= 12.5)
            )
        return contained
    if target == "Cylinder":
        along, lateral = (y, x) if variant == "chaumet_y_axis" else (x, y)
        return (abs(along) <= 40.) & (lateral**2 + z**2 <= 40.**2)
    if variant == "outer_envelope":
        return (abs(x) <= 23.8) & (abs(y) <= 23.8) & (abs(z - 15.9) <= 23.8)
    pitch = 15.9
    # The nearest lattice center minimizes distance over the 27 disjoint sphere interiors.
    def distance_to_layer(coord):
        return coord - pitch * np.clip(np.rint(coord / pitch), -1, 1)

    return sum(c * c for c in (
        distance_to_layer(x), distance_to_layer(y), distance_to_layer(z - pitch)
    )) <= (pitch / 2)**2


def _total_volume_mm3(target, variant):
    if target == "TwoCubes":
        return 2 * 25.**3
    if target == "Cylinder":
        return 80. * np.pi * 40.**2
    if variant == "outer_envelope":
        return 47.6**3
    return 27 * (4 / 3) * np.pi * 7.95**3


def _box_fraction(edges, centers, half_side):
    """Exact overlapping volume fractions for axis-aligned disjoint boxes."""
    h = edges[1] - edges[0]
    result = np.zeros((len(edges) - 1,) * 3)
    for center in centers:
        parts = [
            np.maximum(0., np.minimum(edges[1:], c + half_side) - np.maximum(edges[:-1], c - half_side)) / h
            for c in center
        ]
        result += parts[0][:, None, None] * parts[1][None, :, None] * parts[2][None, None, :]
    return result


def nominal_fraction(target, n, width_mm, variant="figure"):
    """Volume fraction per Cartesian cell, with the scanner origin at the cube center."""
    if target not in FRAMES or variant not in ("figure", *FRAMES[target]["variants"]):
        raise ValueError("Unknown target or nominal geometry variant")
    if n < 1 or not np.isfinite(width_mm) or width_mm <= 0:
        raise ValueError("Expected a positive cube width in millimeters and at least one cell")
    edges = np.linspace(-width_mm / 2, width_mm / 2, n + 1)
    if target == "TwoCubes":
        sign = -1 if variant == "caption_xy_reversal" else 1
        centers = [(sign * x, sign * y, z) for x, y, z in CUBE_CENTERS_MM]
        return _box_fraction(edges, centers, 12.5)
    if variant == "outer_envelope":
        return _box_fraction(edges, [(0., 0., 15.9)], 23.8)

    # Fast deterministic tensor midpoint quadrature, one slab at a time.
    ns = n * SUBCELLS
    points = ((np.arange(ns) + 0.5) / ns - 0.5) * width_mm
    y, z = points[None, :, None], points[None, None, :]
    fraction = np.empty((n,) * 3)
    for row in range(n):
        x = points[row * SUBCELLS:(row + 1) * SUBCELLS, None, None]
        occupied = _inside(target, x, y, z, variant)
        fraction[row] = occupied.reshape(SUBCELLS, n, SUBCELLS, n, SUBCELLS).mean(axis=(0, 2, 4))
    return fraction


def _purity_rms(value, pure):
    return float(np.sqrt(np.mean(value[pure]**2))) if np.any(pure) else None


def _voxel_metrics(chi, nominal_chi, fraction, measure_per_cell):
    binary = chi >= THRESHOLD_CHI
    target = nominal_chi * fraction
    diff = chi - target
    denom = np.linalg.norm(target)
    intersection = np.sum(fraction[binary]) * measure_per_cell
    estimated = np.count_nonzero(binary) * measure_per_cell
    reference = np.sum(fraction) * measure_per_cell
    union = estimated + reference - intersection
    largest_first = np.sort(fraction.ravel())[::-1]
    best_intersections = np.cumsum(largest_first)
    best_unions = largest_first.sum() + np.arange(1, fraction.size + 1) - best_intersections
    return {
        "real_contrast_relative_l2": float(np.linalg.norm(diff) / denom) if denom else None,
        "real_permittivity_rmse": float(np.sqrt(np.mean(diff**2))),
        "inside_pure_real_permittivity_rmse": _purity_rms(diff, fraction >= 1 - 1e-12),
        "outside_pure_real_permittivity_rms_over_air": _purity_rms(chi, fraction <= 1e-12),
        "mean_real_permittivity_inside_pure": (
            float(1 + np.mean(chi[fraction >= 1 - 1e-12])) if np.any(fraction >= 1 - 1e-12) else None
        ),
        "iou_in_box": float(intersection / union) if union else None,
        "grid_iou_upper_bound_in_box": float(np.max(best_intersections / best_unions))
        if reference else None,
        "estimated_measure": float(estimated), "nominal_measure_in_box": float(reference),
        "intersection_measure": float(intersection),
    }


def _section(target, chi, width_mm, axis, coordinate):
    n = chi.shape[0]
    h = width_mm / n
    # The candidate is piecewise constant. At a face, take the cell on the positive side.
    section_id = int(np.floor((coordinate + width_mm / 2) / h))
    if not 0 <= section_id < n:
        raise ValueError("Fixed nominal slice outside the reconstruction box")
    estimated = np.take(chi, section_id, axis=axis)
    ns = n * SUBCELLS
    points = ((np.arange(ns) + 0.5) / ns - 0.5) * width_mm
    grid = [points[:, None], points[None, :]]
    grid.insert(axis, coordinate)
    inside = _inside(target, *grid, "figure")
    fraction = inside.reshape(n, SUBCELLS, n, SUBCELLS).mean(axis=(1, 3))
    return fraction, estimated, inside


def _render(path, arrays, target, width_mm, box_center_z_mm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(9.3, 6.6), constrained_layout=True)
    extent = [-width_mm / 2, width_mm / 2] * 2
    dimensions = ("x", "y", "$z-z_0$" if box_center_z_mm else "z")
    slices = FRAMES[target]["slices_mm"]
    for index, (reference, estimated, true_outline) in enumerate(arrays):
        axes_names = [name for k, name in enumerate(dimensions) if k != index]
        for row, values in enumerate((reference, estimated)):
            ax = axes[row, index]
            mesh = ax.imshow(values.T, origin="lower", extent=extent, vmin=1., vmax=4.,
                             cmap="viridis", interpolation="nearest")
            ax.set_xlabel(f"{axes_names[0]} (mm)")
            ax.set_ylabel(f"{axes_names[1]} (mm)")
            plane = f"{dimensions[index]} = {slices[index]:g} mm"
            ax.set_title(f"{'Nominal' if row == 0 else 'Reconstruction'}  ·  {plane}")
            if true_outline.any() and not true_outline.all():
                ax.contour(true_outline.T, [0.5], extent=extent, origin="lower",
                           colors="white", linewidths=0.5, alpha=0.6)
    fig.colorbar(mesh, ax=axes, label="Real relative permittivity", extend="both", shrink=0.80)
    title = f"{target}, box center $z_0$ = {box_center_z_mm:+g} mm" if box_center_z_mm else target
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_geometry(epsilon_real, target, width_mm, *, loss_at_6_ghz=None, plot=None, box_center_z_mm=0.0):
    """Score a material checkpoint against fixed figures in the same physical coordinates."""
    target = TARGETS.get(target, target)
    if target not in FRAMES:
        raise ValueError(f"Unknown nominal target {target}")
    real = np.asarray(epsilon_real)
    if (real.ndim != 3 or len(set(real.shape)) != 1 or not real.size
            or np.iscomplexobj(real) or np.any(~np.isfinite(real))):
        raise ValueError("Expected a finite real cubic array ordered x, y, z")
    n = real.shape[0]
    h = width_mm / n
    chi = real.astype(np.float64) - 1
    options = FRAMES[target]
    report = {
        "target": target, "reference_type": "published_nominal_geometry",
        "axis_order": "xyz", "box_width_mm": width_mm, "n": n, "cell_width_mm": h,
        "figure": options["figure"], "nominal_permittivity": options["epsilon"],
        "nominal_placement": options["nominal_placement"],
        "sources": [SOURCE, COMPANION, CATALOG], "support_threshold_chi": THRESHOLD_CHI,
        "subcells_per_axis": SUBCELLS, "permittivity_plot_range": [1., 4.],
        "geometry_variants": {},
    }

    for variant in ("figure", *options["variants"]):
        fraction = nominal_fraction(target, n, width_mm, variant)
        epsilon = 2.30 if variant == "catalog_epsilon_2p30" else options["epsilon"]
        metrics = _voxel_metrics(chi, epsilon - 1, fraction, h**3)
        whole = _total_volume_mm3(target, variant)
        inside = metrics["nominal_measure_in_box"]
        estimated, intersection = metrics["estimated_measure"], metrics["intersection_measure"]
        volume_union = max(whole, inside) + estimated - intersection
        metrics.update({
            "nominal_permittivity": epsilon, "volume_unit": "mm^3",
            "nominal_volume_total": float(whole),
            "nominal_volume_outside_box_fraction": float(max(0., 1 - inside / whole))
            if width_mm < (150. if target == "TwoCubes" else 80. if target == "Cylinder" else 79.5)
            else 0.,
            "iou_whole_nominal": float(intersection / volume_union),
            "sampled_in_box_vs_analytic_total_fraction": float(inside / whole),
        })
        report["geometry_variants"][variant] = metrics

    report["slices"] = []
    arrays = []
    for axis, coordinate in enumerate(options["slices_mm"]):
        fraction, estimated, true_outline = _section(target, chi, width_mm, axis, coordinate)
        eps = options["epsilon"]
        metrics = _voxel_metrics(estimated, eps - 1, fraction, h**2)
        metrics.update({"fixed_axis": "xyz"[axis], "coordinate_mm": coordinate, "area_unit": "mm^2"})
        report["slices"].append(metrics)
        arrays.append((1 + (eps - 1) * fraction, 1 + estimated, true_outline))
    if loss_at_6_ghz is not None:
        loss = np.asarray(loss_at_6_ghz)
        if loss.shape != real.shape or np.iscomplexobj(loss) or np.any(~np.isfinite(loss)):
            raise ValueError("Loss array must be real and share the reconstruction grid")
        report["fitted_imaginary_permittivity_summary"] = {
            "frequency_GHz": 6., "parameter": "Im(epsilon_r)",
            "mean": float(np.mean(loss)), "max": float(np.max(loss)),
        }
    if plot is not None:
        _render(plot, arrays, target, width_mm, box_center_z_mm)
    return report


def _load_material(path):
    with np.load(path, allow_pickle=False) as packet:
        if "material" in packet:
            material = packet["material"]
            if material.ndim != 4 or material.shape[0] != 2 or np.iscomplexobj(material):
                raise ValueError("material must be [real contrast, Im(eps) at 6 GHz] × [x,y,z]")
            return 1 + material[0], material[1]
        real = packet["epsilon_real"]
        return real, packet["loss_at_6_ghz"] if "loss_at_6_ghz" in packet else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*FRAMES, *TARGETS), required=True)
    parser.add_argument("--material", type=Path, required=True)
    parser.add_argument("--width-mm", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    real, loss = _load_material(args.material)
    report = score_geometry(real, args.target, args.width_mm, loss_at_6_ghz=loss, plot=args.plot)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
