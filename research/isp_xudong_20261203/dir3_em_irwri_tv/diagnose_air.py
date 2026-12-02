"""Recompute air material-step signs and the relaxed/source residual split."""

import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from gate1_run import DATA, HERE, Ports, _Timer, load
from irwri_pixel import MaterialTerm, TV_FRACTION, Wavefield, material_step
from pde_open import OpenHelmholtz


CASES = (
    ("tm01__d2p5__a360__n10__dir3_lossless", "2p5"),
    ("austria_eps7_400MHz__half_fold", "400MHz"),
    ("closed_shell__full", "single"),
    ("closed_shell_null__full", "single"),
)


def investigate(case, band, calibration):
    start = perf_counter()
    arrays = load(DATA / "online" / f"{case}--{band}.npz")
    port = Ports(arrays)
    options = {"source_calibration": "frozen_air"} if calibration else {}
    model = OpenHelmholtz(arrays, mode="huygens", refinement=1, **options)
    wave = Wavefield(model, port.Y, port.mask)
    term = MaterialTerm(model)
    air = np.zeros_like(port.upper)
    dual = np.zeros_like(model.incident)
    timer = _Timer(90., start)
    first_four = []
    for step in range(1, 5):
        scattered, wave_info = wave.update(air, dual, timer)
        target = model.A0 @ scattered - dual
        weight = 1. / (wave.scale * wave.lambda_value)
        if step == 1:
            air_bound = term.bind(model.incident, target, weight)
            alpha = (TV_FRACTION * float(np.median(air_bound[port.upper > 0.]))
                     * float(port.upper.max()))
        bound = term.bind(model.incident + scattered, target, weight)
        gradient = term.gradient(air)
        available = port.upper > 0.
        candidate, _ = material_step(air, port.upper, port.shape, [term], bound, alpha, timer)
        q = model.A0 @ scattered
        restricted = np.linalg.norm(q[term.rows]) / max(np.linalg.norm(q), 1e-30)
        blocked = np.linalg.norm(np.maximum(gradient[available], 0.))
        projected_port = np.where(port.mask, model.P @ scattered, 0.0)
        row = dict(case=case, calibration=calibration, forced_air_step=step,
                   relative_relaxed_port=wave_info["relaxed_port_relative"],
                   source_defect_port_relative=float(np.linalg.norm(projected_port) / np.sqrt(wave.scale)),
                   descent_blocked_ratio=float(blocked / max(np.linalg.norm(gradient[available]), 1e-30)),
                   relaxed_source_defect_norm=float(np.linalg.norm(q)),
                   material_coupled_row_defect_fraction=float(restricted),
                   gradient_min=float(gradient[available].min()),
                   gradient_max=float(gradient[available].max()),
                   cone_descent_coordinates=int(np.count_nonzero(gradient[available] < 0.)),
                   allowed=int(np.count_nonzero(available)),
                   first_tv_opt_max=float(candidate.max()),
                   first_tv_opt_norm=float(np.linalg.norm(candidate)),
                   equal_to_air=bool(np.array_equal(candidate, air)))
        first_four.append(row)
        if not row["equal_to_air"]:
            break
        dual -= q
    return first_four


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        rows = [row for case, band in CASES for calibration in (False, True)
                for row in investigate(case, band, calibration)]
    output = HERE / "gate1_diagnostic"
    output.mkdir(exist_ok=True)
    (output / "air_cone.json").write_text(json.dumps(rows, indent=2) + "\n")
