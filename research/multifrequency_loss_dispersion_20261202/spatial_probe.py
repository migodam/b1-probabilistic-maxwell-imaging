"""Profile spatially distributed nuisance directions at the saved cavity tangents."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from design import FREQ, IMAGE_SHAPE, ROI, TAU, shape
from observe import C, write_json
from spectra import (IMAGE_NAMES, PRIMARY, complex_columns, conditional_metric,
                     orthogonal_residual, real_rows, real_rows_per_band,
                     spectral_law, target_metric)


def image_centers():
    ny, nx = IMAGE_SHAPE
    x = ROI[0, 0] + (np.arange(nx) + .5) * np.diff(ROI[0]).item()/nx
    y = ROI[1, 0] + (np.arange(ny) + .5) * np.diff(ROI[1]).item()/ny
    mesh_x, mesh_y = np.meshgrid(x, y)
    return np.column_stack((mesh_x.ravel(), mesh_y.ravel()))


def shared_profile(tangents, law, ids, target):
    combined = np.vstack([
        real_rows(np.hstack([scalar * matrix[:, ids] for scalar in row]))
        for matrix, row in zip(tangents, law, strict=True)
    ])
    return {"nuisance_columns": combined.shape[1], **conditional_metric(combined, target)}


def free_profile(tangents, ids, target_parts):
    projections = [
        orthogonal_residual(complex_columns(matrix[:, ids]), part)
        for matrix, part in zip(tangents, target_parts, strict=True)
    ]
    parts, ranks = zip(*projections, strict=True)
    return {"nuisance_columns": 2 * len(ids) * len(tangents),
            "rank_per_frequency": ranks,
            **target_metric(np.concatenate(parts), target_parts.ravel(), sum(ranks))}


def run(out):
    start_wall, start_cpu = perf_counter(), process_time()
    directory = out / "spectra"
    centers = image_centers()
    law = spectral_law(TAU)
    result = {
        "case": C,
        "frequency_ghz": FREQ.tolist(),
        "image_shape_yx": list(IMAGE_SHAPE),
        "coefficient_centers_xy_m": centers.tolist(),
        "contract": {
            "target": "Exact regional weak Δε perturbation of 2.4 at fixed ε∞ and conductivity, held unchanged for all projections.",
            "strong_pixels": "The analytic strong region contains the coefficient center. Arbitrary complex and shared Debye spaces use the same selected coefficients.",
            "nonweak_pixels": "The coefficient center lies outside the analytic weak mask. Bilinear basis support can extend into the weak mask.",
            "projection": "Unconstrained orthogonal residual in acquisition noise-whitened real ports. Numerical ranks use machine epsilon times the larger matrix dimension and leading singular value. Free per-frequency entries use separate thresholds per block.",
        },
        "cavities": {},
    }
    for name in IMAGE_NAMES:
        with np.load(directory / f"{name}_tangents.npz") as data:
            np.testing.assert_array_equal(data["frequency_ghz"], FREQ)
            image_tangents = data["C_image_basis_tangent_white"]
            weak_tangents = data[f"{PRIMARY}_regional_tangent_white"][:, :, 1]
        strong, weak = shape(name, *centers.T)
        strong_ids = np.flatnonzero(strong)
        nonweak_ids = np.flatnonzero(~weak)
        target_parts = real_rows_per_band(weak_tangents * law[:, 1, None])
        target = target_parts.ravel()
        original = target_metric(target, target)
        free = free_profile(image_tangents, strong_ids, target_parts)
        shared = shared_profile(image_tangents, law, strong_ids, target)
        nonweak = shared_profile(image_tangents, law, nonweak_ids, target)
        regional = json.loads((directory / f"{name}.json").read_text())
        previous = regional["cases"][PRIMARY]["standard"]["targets"]["delta_eps"]
        np.testing.assert_allclose(original["white_norm"], previous["unprojected"]["white_norm"])
        assert free["white_norm"] <= shared["white_norm"] + 1e-10
        assert nonweak["white_norm"] <= shared["white_norm"] + 1e-10
        result["cavities"][name] = {
            "observation_id": regional["image_primary_C"]["observation_id"],
            "strong_coefficient_ids": strong_ids.tolist(),
            "weak_coefficient_ids": np.flatnonzero(weak).tolist(),
            "unprojected": original,
            "free_strong_pixels": free,
            "shared_strong_pixels": shared,
            "shared_nonweak_pixels": nonweak,
        }
    result["cost_cpu_s"] = process_time() - start_cpu
    result["cost_wall_s"] = perf_counter() - start_wall
    write_json(directory / "cavity_spatial_probe.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
