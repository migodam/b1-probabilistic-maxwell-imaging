"""Exact finite-dimensional counterexamples and numerical values for the theory note.

These examples contain no measurements, benchmark materials, or fitted parameters.
Run with Python's standard library. The output is deterministic.
"""

import json
from math import hypot, sqrt
from pathlib import Path


def resonant_amplitude():
    propagator = 1 + 0.2j

    def field(amplitude):
        return amplitude / (1 - amplitude * propagator)

    y = field(2)
    born = max(0, y.real)
    objective = lambda t: abs(field(t) - y) ** 2 / (2 * abs(y) ** 2)
    result = {
        "data": [y.real, y.imag],
        "born_positive_fit": born,
        "air_directional_derivative": -y.real / abs(y) ** 2,
        "air_phi": objective(0),
        "fixed_half_box_proposal": 1.5,
        "proposal_phi": objective(1.5),
        "truth_phi": objective(2),
    }
    assert born == 0 and objective(1.5) < objective(0)
    return result


def equal_channel_topologies():
    # In a rank-one current model G=gamma*11^T, E=1 and S=1^T.
    # Its exact nonlinear scattered field depends only on total contrast.
    gamma = 0.04 + 0.02j
    ring_mass, filled_mass = 8, 9 * (8 / 9)
    field = lambda mass: mass / (1 - gamma * mass)
    y = field(ring_mass)
    assert ring_mass == filled_mass and field(filled_mass) == y
    return {
        "ring_3_by_3_center_zero": [1, 1, 1, 1, 0, 1, 1, 1, 1],
        "filled_cell_contrast": 8 / 9,
        "ring_cavities": 1,
        "filled_cavities": 0,
        "ring_and_filled_common_port": [y.real, y.imag],
        "port_gap": abs(y - field(filled_mass)),
    }


def legal_rejection():
    # S=[1,-1], E=[1,1], G=0. Swapping a feature to the other cell reverses
    # its observed phase. Both candidates have the same nonzero amplitude.
    y = 1.0
    phi = lambda prediction: 0.5 * abs(prediction - y) ** 2 / abs(y) ** 2
    return {"air_phi": phi(0), "correct_phi": phi(1), "shifted_wrong_phi": phi(-1)}


def propagation_return():
    # S=e1^T, reciprocal real G_12=G_21=coupling and G_33=hidden_gain.
    coupling, hidden_gain, material = 0.1, 2, 0.25
    omitted_return = material * coupling / (1 - (material * coupling) ** 2)
    return {
        "global_gram_threshold": 0.01 * hidden_gain ** 2,
        "selected_e3_propagation_gram": hidden_gain ** 2,
        "selected_e3_all_orders_return": 0.0,
        "omitted_e2_propagation_gram": coupling ** 2,
        "omitted_e2_one_hop_return": material * coupling,
        "omitted_e2_all_orders_return": omitted_return,
    }


def masked_receivers():
    # One source sees e2, the other 200 see e1. The averaged split labels
    # e2 as weak even though it is the only response for the first source.
    return {
        "sources": 201,
        "average_gram_e1": 200 / 201,
        "average_gram_e2": 1 / 201,
        "threshold_of_average": 0.01 * 200 / 201,
        "source_1_direct_response_e2": 1,
    }


def material_switch():
    # Projection to {(x,q): x=m q, 0<=m<=1}. At x=1 and q=1-sqrt(2),
    # both endpoint lines are minimizers. Near that value they switch.
    eps = 0.001
    qlo, qhi = 1 - sqrt(2) - eps, 1 - sqrt(2) + eps
    # qlo projects to m=0, qhi to m=1. The interior stationary line
    # perpendicular to the input gives the largest distance here.
    lo, hi = (0.0, qlo), ((1 + qhi) / 2, (1 + qhi) / 2)
    distance = hypot(hi[0] - lo[0], hi[1] - lo[1])
    return {
        "input_separation": qhi - qlo,
        "projected_separation": distance,
        "expansion_ratio": distance / (qhi - qlo),
        "fixed_coordinate_routed_update_ratio": hypot(0.5, 1.0),
    }


def main():
    result = {
        "resonant_amplitude": resonant_amplitude(),
        "equal_channel_topologies": equal_channel_topologies(),
        "strict_rejection": legal_rejection(),
        "propagation_return": propagation_return(),
        "masked_receivers": masked_receivers(),
        "material_switch": material_switch(),
    }
    assert result["strict_rejection"]["shifted_wrong_phi"] > 0.5
    assert result["masked_receivers"]["average_gram_e2"] < result["masked_receivers"]["threshold_of_average"]
    assert result["propagation_return"]["omitted_e2_propagation_gram"] < result["propagation_return"]["global_gram_threshold"]
    assert result["material_switch"]["expansion_ratio"] > 300
    output = Path(__file__).with_name("astra_math_witnesses.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
