"""Verify the archived comparison, model derivatives and exact continuous ambiguity."""

import csv
from fractions import Fraction
import json

from branch_history import HERE, np
from branch_model import Chart, Local, chart_tangent, matrix_basis, series_board

from calibration import _board_blocks, _embed, _pack, _unpack


def directional_derivatives():
    rng = np.random.default_rng(2)
    checks = {}
    for n in (2, 4):
        board = series_board(n, .5)
        plates = np.stack([board[k][135] for k in ("off", "series", "series_witness")])
        u = (.8 + .9j) * np.eye(n)
        chart = Chart(.1 * np.eye(n), .5 * np.eye(n), 1.1 * np.eye(n))
        local = Local(chart, plates, np.zeros((2, n, n)))
        direction = rng.normal(size=local.size)
        h = 4e-6
        material = local.unpack(direction)
        tangent = local.rj(u)[1] @ direction
        numerical = (local.rj(u + h*material)[0] - local.rj(u - h*material)[0]) / (2*h)
        material_error = np.linalg.norm(tangent - numerical) / np.linalg.norm(numerical)

        effective = _embed(_board_blocks(plates, n), u)
        delta = effective[1:] - effective[0]
        basis, upper = matrix_basis(n)
        params = rng.normal(size=2*(2*len(basis) + n*n))
        da, dk, dq = np.split(_unpack(params), [len(basis), len(basis) + n*n])
        da = np.einsum("m,mij->ij", da, basis)
        dq = np.einsum("m,mij->ij", dq, basis)
        dk = dk.reshape(n, n)
        response = lambda x: _pack(Chart(chart.a + x*da, chart.k + x*dk, chart.q + x*dq).apply(delta)[..., *upper])
        numerical = (response(h) - response(-h)) / (2*h)
        chart_error = np.linalg.norm(chart_tangent(chart, delta) @ params - numerical) / np.linalg.norm(numerical)
        assert material_error < 1e-8 and chart_error < 1e-8
        checks[n] = {"material_direction_relative_error": float(material_error),
                     "five_anchor_chart_direction_relative_error": float(chart_error)}
    return checks


def exact_counterexample():
    target = (Fraction(1, 5), Fraction(86, 103))
    values = [(q+1)/(1+Fraction(1, 10)*(q+1)) - q/(1+Fraction(3, 10)*q) for q in target]
    assert values[0] == values[1] == Fraction(655, 742)
    return {"positive_q": [str(x) for x in target], "identical_ab_delta": str(values[0])}


def main():
    evidence = HERE / "evidence"
    expected = {
        "branch_study_objects.csv": 240, "branch_paths_objects.csv": 48,
        "branch_common_gls_objects.csv": 48, "branch_noise_objects.csv": 48,
        "branch_robustness_objects.csv": 96, "branch_witness_flags.csv": 102,
    }
    for name, count in expected.items():
        with (evidence / name).open() as stream:
            assert sum(1 for _ in csv.DictReader(stream)) == count
    history = json.loads((evidence / "branch_history.json").read_text())
    assert len(history["rows"]) == 48 and set(history["maximum_absolute_parent_delta"].values()) == {0}
    results = {
        "parent_archive_exact_matches": history["parent_archive_rows"],
        "verified_csv_rows": expected,
        "directional_difference": directional_derivatives(),
        "continuous_counterexample": exact_counterexample(),
    }
    (evidence / "branch_verification.json").write_text(json.dumps(results, indent=2) + "\n")
    print("verified the historical comparison, branch tables and both Jacobians")


if __name__ == "__main__":
    main()
