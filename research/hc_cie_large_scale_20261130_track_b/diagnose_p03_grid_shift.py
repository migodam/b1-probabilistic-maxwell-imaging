"""Offline P03-only check of fine-grid registration versus coarse discretization."""
from __future__ import annotations

import json
from math import sqrt, pi
from time import perf_counter, process_time

from generate import (
    DATA, HERE, _atomic_json, _atomic_npz, grid, material_parameters, original_state,
    receive, sample_material, specs, threadpool_limits,
)
from inputs import load_public, public_path
import numpy as np


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    clock, cpu = perf_counter(), process_time()
    object_id = "B_P03"
    spec = next(spec for spec in specs() if spec["object_id"] == object_id)
    side = spec["fine"]
    original, meta = load_public(public_path(object_id, .05))
    selected = np.floor(np.arange(8) * len(original["tx_angles"]) / 8).astype(int)
    k = float(original["k0"])
    radius = 1 / (side * sqrt(pi))
    angles = original["tx_angles"][selected]
    with np.load(DATA / "truth" / f"{object_id}.npz", allow_pickle=False) as z:
        shifted = z["Y_clean"][:, selected]
        coarse = z["Y_coarse_truth"][:, selected]
    xy = grid(side)
    material = sample_material(xy, side, spec, material_parameters(spec), 3)
    with threadpool_limits(limits=1):
        currents, active, receipt = original_state(material, xy, k, radius, angles)
        if not receipt["qualified"]:
            _atomic_json(HERE / "P03_UNSHIFT_FAILURE.json", receipt)
            raise ValueError("Unshifted grid failed original state qualification")
        unshifted = receive(xy[active], k, radius, original["rx_points"]) @ currents
    common = np.linalg.norm(shifted)
    values = dict(
        unshifted_fine_vs_shifted_fine=relative(unshifted, shifted),
        coarse_vs_shifted_fine=relative(coarse, shifted),
        coarse_vs_unshifted_fine=relative(coarse, unshifted),
        coarse_vs_unshifted_fine_common_denominator=float(np.linalg.norm(coarse - unshifted) / common),
    )
    _atomic_npz(HERE / "P03_UNSHIFT_PORTS.npz", tx_indices=selected, tx_angles=angles,
                Y_shifted=shifted, Y_unshifted=unshifted, Y_coarse=coarse)
    output = dict(case=object_id, original_online_data_unchanged=True, physical_width_lambda=meta["electrical"],
                  coarse=spec["coarse"], fine=side, train_tx_indices=selected.tolist(),
                  original_shift_fine_cell_units=[1/3, -.25], diagnostic_shift_fine_cell_units=[0., 0.],
                  matching_fine_cell_quadrature=3, receiver_count=meta["rx"], relative_complex_L2=values,
                  unshifted_full_state=receipt, wall_s=perf_counter()-clock, cpu_s=process_time()-cpu)
    _atomic_json(HERE / "P03_UNSHIFT_DIAGNOSTIC.json", output)
    print(json.dumps(values))


if __name__ == "__main__":
    main()
