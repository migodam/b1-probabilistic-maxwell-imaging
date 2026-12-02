"""Arb certificate for the same frozen TM box vertex under zero and archived loss.

Read only the public binary certification inputs from the information-boundary
study. Each represented binary float is an exact input to the finite-dimensional
certificate. This file neither accepts treatment candidates nor loads new data.
"""

import argparse
from functools import reduce
import json
from math import ceil, floor
from pathlib import Path
from time import perf_counter, process_time

import flint
from flint import acb, acb_mat, arb, ctx
import numpy as np

HERE = Path(__file__).resolve().parent


def public_input():
    for parent in HERE.parents:
        candidate = parent / "research/tm_information_boundary_20261202/astra_vertex_inputs.npz"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Supply the original public astra_vertex_inputs.npz with --input.")


def exact_complex(values):
    return acb_mat([[acb(float(z.real), float(z.imag)) for z in row] for row in values])


def diagonal(entries):
    n = len(entries)
    return acb_mat([[entries[i] if j == i else 0 for j in range(n)] for i in range(n)])


def norm2(matrix):
    return sum((z.real**2 + z.imag**2 for row in matrix.tolist() for z in row), arb(0))


def bracket(value, denominator=10**12):
    """Provide an independently comparable rational outer bracket for an Arb interval."""
    low = floor(float(value) * denominator) - 1
    high = ceil(float(value) * denominator) + 1
    if not (arb(low) / denominator < value < arb(high) / denominator):
        raise ArithmeticError("The independently rounded bracket does not enclose the Arb value.")
    return {"ball": value.str(45), "strict_lower_numerator": low,
            "strict_upper_numerator": high, "denominator": denominator}


def certify(data, tangent_loss):
    wall, cpu = perf_counter(), process_time()
    m, active = data["material"], data["active"]
    e, s, y = data["incident"], data["receiver"], data["Y"]
    other, other_values = data["feasible_index"], data["feasible_values"]
    if (m.shape != (1024,) or not np.all((m == 0) | (m == 3)) or len(active) != 4
            or not np.array_equal(active, np.flatnonzero(m))
            or len(np.unique(other)) != len(other) or not np.all((0 <= other_values) & (other_values <= 3))):
        raise ValueError("Unexpected vertex or comparator contents in the public archive.")
    derivative_chi = acb(1, float(tangent_loss))
    d = diagonal([derivative_chi * int(m[j]) for j in active])
    ga = exact_complex(data["ga"])
    g_aa = exact_complex(data["ga"][active])
    inverse = (diagonal([1] * len(active)) - g_aa * d).inv()
    if any(not z.is_finite() for row in inverse.tolist() for z in row):
        raise ArithmeticError("The four-active-cell inverse is not certified.")
    response = d * inverse
    ea, sa = exact_complex(e[active]), exact_complex(s[:, active])
    scatter = sa * response * ea
    y_ball = exact_complex(y)
    residual = scatter.transpose() - y_ball
    norm_y = norm2(y_ball)
    phi_vertex = norm2(residual) / (2 * norm_y)

    # Reciprocal Green on the uniform archived grid gives G[A,:] = G[:,A]^T.
    total = exact_complex(e) + ga * response * ea
    effective = exact_complex(s) + sa * response * ga.transpose()
    source_contraction = total * residual.conjugate()
    inward = []
    for j, contrast in enumerate(m):
        sensitivity = sum((source_contraction[j, r] * effective[r, j]
                           for r in range(s.shape[0])), acb(0))
        value = (derivative_chi * sensitivity).real / norm_y
        inward.append(value if contrast == 0 else -value)
    if not all(v.is_finite() for v in inward):
        raise ArithmeticError("At least one gradient enclosure is unbounded.")
    min_in, max_in = reduce(arb.min, inward), reduce(arb.max, inward)
    neg_ids = [i for i, v in enumerate(inward) if v < 0]
    pos = sum(v > 0 for v in inward)

    # This comparator is independently archived. Neither its support nor its
    # values are optimized for either readout here.
    z = [derivative_chi * arb(float(v)) for v in other_values]
    old = exact_complex(data["feasible_green"])
    matrix = acb_mat([[int(i == j) - old[i, j] * z[j]
                       for j in range(len(other))] for i in range(len(other))])
    sol = matrix.solve(exact_complex(e[other]))
    currents = acb_mat([[z[i] * sol[i, j] for j in range(e.shape[1])]
                        for i in range(len(other))])
    competitor = (exact_complex(s[:, other]) * currents).transpose() - y_ball
    phi_competitor = norm2(competitor) / (2 * norm_y)
    if not phi_competitor.is_finite():
        raise ArithmeticError("The archived comparator did not produce a bounded objective.")
    gap = phi_vertex - phi_competitor
    if min_in > 0:
        status = "strict_nonglobal_box_minimum" if gap > 0 else "strict_box_local_minimum_only"
    elif neg_ids:
        status = "not_box_stationary_has_strict_feasible_descent"
    else:
        status = "first_order_interval_test_inconclusive"
    closest_min = min(range(len(inward)), key=lambda j: float(inward[j]))
    closest_max = max(range(len(inward)), key=lambda j: float(inward[j]))
    return {
        "classification": status,
        "loss_coefficient_as_binary_float": float(tangent_loss),
        "vertex_objective": bracket(phi_vertex),
        "same_feasible_comparator_objective": bracket(phi_competitor),
        "vertex_minus_comparator": bracket(gap),
        "competitor_strictly_better": bool(gap > 0),
        "inward_minimum": bracket(min_in), "inward_maximum": bracket(max_in),
        "positive_directions": pos, "negative_directions": len(neg_ids),
        "intervals_containing_zero": len(inward) - pos - len(neg_ids),
        "decisive_inward_direction": {"pixel_flat_zero_based": closest_min,
                                      "direction": "+e_i" if m[closest_min] == 0 else "-e_i",
                                      "slope": inward[closest_min].str(45),
                                      "unique_certified_minimizer": all(
                                          inward[closest_min] < v for j, v in enumerate(inward) if j != closest_min)},
        "largest_inward_direction": {"pixel_flat_zero_based": closest_max,
                                     "direction": "+e_i" if m[closest_max] == 0 else "-e_i",
                                     "slope": inward[closest_max].str(45)},
        "negative_flat_indices": neg_ids,
        "all_1024_inward_slopes_in_grid_order": [v.str(42) for v in inward],
        "elapsed_cpu_s": process_time() - cpu, "elapsed_wall_s": perf_counter() - wall,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output", type=Path, default=HERE / "closed_shell_vertex_audit.json")
    args = ap.parse_args()
    inputs = args.input or public_input()
    ctx.prec = 160
    ctx.threads = 1
    with np.load(inputs, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    fixed = float(data["loss"])
    if fixed != 0.05:
        raise ValueError(f"Unexpected archived loss {fixed}.")
    receipt = {
        "public_input": "research/tm_information_boundary_20261202/astra_vertex_inputs.npz",
        "observation": "tm01__d2p5__a360__n10", "domain": [0, 3], "grid": [32, 32],
        "zero_cells": int(np.count_nonzero(data["material"] == 0)),
        "upper_cells": int(np.count_nonzero(data["material"] == 3)),
        "comparator_active_cells": len(data["feasible_values"]),
        "objective": "0.5*||F(m)-Y||_F^2/||Y||_F^2",
        "inputs_convention": "Frozen binary Green matrices, incident fields, port rows and observation taken as exact. New research treatment predictions and scoring arrays are never opened.",
        "arithmetic": "Arb/Acb outward interval arithmetic", "python_flint": flint.__version__,
        "precision_bits": ctx.prec, "threads": ctx.threads, "cases": {},
    }
    for label, loss in (("lossless", 0.), ("archive_5pct", fixed)):
        case = certify(data, loss)
        receipt["cases"][label] = case
        print(label, case["classification"], case["negative_directions"], case["inward_minimum"]["ball"],
              case["inward_maximum"]["ball"], case["vertex_objective"]["ball"],
              case["same_feasible_comparator_objective"]["ball"], flush=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
