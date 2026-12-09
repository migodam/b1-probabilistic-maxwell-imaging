"""Independent directional finite differences and lossless chart identities."""

from time import perf_counter

from imaging_model import (EVIDENCE, F_HZ, P, WORK, all_states, boards, pcb_wave, q_admittance,
                           relative_bank, write_json)

import numpy as np

from bench import get_ideal
from calibration import embedded
from circuit_twin import feed
from design import material
from fit import EmptyCalibratedModel
from forward import build
from imaging_fit import calibrate, forward_p, get_arrays
from network import z_to_s


def relative(error, reference):
    return float(np.linalg.norm(error) / max(np.linalg.norm(reference), 1e-30))


def main():
    start = perf_counter()
    legal = get_arrays(WORK / "imaging_legal.npz")
    f = np.array([F_HZ])
    board = boards(cap_ff=20)
    feeder = feed(f, P, 1)[0]
    model = build("3d")
    rng = np.random.default_rng(655231)
    x = .25 + material(model, -1).ravel()
    direction = rng.standard_normal(x.shape)
    direction /= np.linalg.norm(direction)
    field = EmptyCalibratedModel(model, legal["z_offset"])
    active, gamma = legal["active"], legal["gamma"]
    bg = legal["u_bg"]
    anchor = np.stack([pcb_wave(feeder, member, bg) for member in board], axis=1)
    standards = relative_bank(all_states(board, bg))
    chart, receipts = calibrate(standards, get_ideal(standards), anchor, 1e-6)
    background = embedded(board[0], bg)
    s, ds = z_to_s(*field.forward(x, jac=True))
    predicted, q, derivative = forward_p(s, ds, active, gamma, board[0], chart, background)
    analytic = derivative @ direction

    def trial(point):
        candidate = z_to_s(field.forward(point)[0])[0]
        return (forward_p(candidate, None, active, gamma, board[0], chart, background)[0],
                pcb_wave(feeder, board[0], q_admittance(candidate, active, gamma)))

    steps = (1e-3, 1e-4, 1e-5)
    finite_differences = []
    for h in steps:
        plus, direct_plus = trial(x + h * direction)
        minus, direct_minus = trial(x - h * direction)
        difference = (plus - minus) / (2 * h)
        physical = (direct_plus - direct_minus) / (2 * h)
        finite_differences.append({"h": h, "chart_rel": relative(analytic - difference, difference),
                                   "direct_physical_rel": relative(analytic - physical, physical),
                                   "jac_fd_chart_vs_physical_rel": relative(difference - physical, physical)})
    direct = pcb_wave(feeder, board[0], q)
    parity = relative(predicted - direct, direct)
    assert parity < 1e-9, parity
    assert min(item["direct_physical_rel"] for item in finite_differences) < 1e-5, finite_differences
    with np.load(WORK / "imaging_sealed.npz", allow_pickle=False) as sealed:
        passive_max = {key: float(np.linalg.svd(sealed[key], compute_uv=False)[..., 0].max())
                       for key in ("q_clean", "target_clean", "blank_clean", "external_clean")}
        y = sealed["u_target"]
        min_q_conductance = float(np.linalg.eigvalsh((y + y.conj().swapaxes(-1, -2)) / 2)[..., 0].min())
    assert max(passive_max.values()) <= 1 + 1e-12 and min_q_conductance > 0
    result = {"case": "20 fF known workpoint calibration, independent development profile", "patterns": len(gamma),
              "direction_seed": 655231, "direction_unit_l2": float(np.linalg.norm(direction)),
              "relative_complex_wave_chart_vs_independent_physical_cascade": parity,
              "max_blank_raw_fit_rms": max(r["raw_wave_rms"] for r in receipts),
              "max_absolute_reciprocity_error": float(np.max(np.abs(predicted - predicted.swapaxes(-1, -2)))),
              "all_clean_acquisitions_max_wave_singular_value": passive_max,
              "all_loaded_q_minimum_normalized_conductance": min_q_conductance,
              "fd": finite_differences, "seconds": perf_counter() - start}
    write_json(EVIDENCE / "imaging_operator_audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
