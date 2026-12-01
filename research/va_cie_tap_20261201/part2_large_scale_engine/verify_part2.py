"""Audit the full requested Part 2 matrix using the frozen files and selected outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import assets
from cie_band import METHODS
from large_data import _atomic_json
from multiband_data import SCHEDULES, VIEWS, cases
from summarize_solver import guarded_rows, validate_matrix


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_qualification(event):
    if "solve" not in event:
        return
    result = event["solve"]
    valid = result["source_converged"]
    residual = result["relative_residuals"]
    assert len(valid) == len(residual)
    assert result["cost"]["rtol"] == 1e-8
    assert all(not passed or rel is not None and 0 <= rel <= 1e-8 for passed, rel in zip(valid, residual))
    assert bool(result["converged"]) == all(valid)


def audit_solver_row(row):
    observation = row["observation"]
    square = observation["side"]**2
    support = row["method"] == "helmholtz9_support"
    small = observation["support_cells"]
    rows = small if support else square
    initial = row.get("cold")
    measured = [(observation["tx_count"], pair) for pair in ([initial] if initial else []) + row.get("warm", [])]
    measured.extend((pair["tx_count"], pair) for pair in row.get("scaling", []))
    if not measured:
        return
    setup = row["setup"]
    if row["method"].startswith("helmholtz"):
        assert setup["counts"]["LU"] == 1
        assert setup["backend"] == "cuda_cudss_gpu_factor_solve"
    if support:
        assert setup["support_reduction"] and setup["support_cells"] == small < square
        assert setup["full_to_krylov_rows"] == square/small
    for count, pair in measured:
        for orientation in ("forward", "adjoint"):
            arm = pair[orientation]
            assert len(arm["relative_residuals"]) == len(arm["iterations"]) == count
            cost = arm["cost"]
            assert cost["krylov_grid_rows"] == rows
            assert cost["counts"]["final_original_residual_RHS"] == count
            assert cost["counts"].get("LU", 0) == 0
            test_qualification({"solve":arm})


def verify_route(record, arrays, expected_case, side, schedule, method, settings):
    frequencies = SCHEDULES[expected_case.scale][schedule]
    time = settings["seconds_by_view"][f"{expected_case.scale}:{side}"]
    assert (record["observation"], record["scale"], record["side"], record["schedule"],
            record["method"], record["frequencies"]) == (expected_case.id, expected_case.scale, side,
                                                       schedule, method, list(frequencies))
    assert record["device"] == "cuda"
    assert record["budget_seconds"] == time
    assert all(record["settings"][k] == value for k, value in settings["settings"].items())
    assert [stage["frequency"] for stage in record["stages"]] == list(frequencies)
    assert record["stages"][0]["status"] == "shared_1lambda"
    assert not record.get("competing_gpu_clients")
    paid = 0
    zero_proposals = []
    for stage in record["stages"][1:]:
        f = stage["frequency"]
        events = stage.get("events", [])
        for event in events:
            test_qualification(event)
            if event.get("kind") == "alternating":
                assert event["current_beta"] == (event["material_beta"] if method == "nie" else 6.)
                if method.startswith("vl_"):
                    assert event["optical_depth"] == settings["settings"]["vl_depths"][event["stage"]]
                else:
                    assert event["optical_depth"] == 0
        if stage["status"] != "selected":
            continue
        pool = [event for event in events if "array_index" in event]
        assert pool
        for event in pool:
            assert event["qualified"] and event["selected_in_time"]
        selected = min(pool, key=lambda r: r["phi"])
        assert stage["selected_index"] == selected["array_index"]
        assert stage["selected_phi"] == selected["phi"]
        assert np.array_equal(arrays[f"f{f}_material"],
                              arrays[f"f{f}_candidate_materials"][stage["selected_index"]])
        assert np.array_equal(arrays[f"f{f}_prediction"],
                              arrays[f"f{f}_candidate_prediction"][stage["selected_index"]])
        if not any(event["kind"] == "alternating" and event["auxiliary_updates"] > 0
                   or event["kind"] == "dbim_tangent" for event in events):
            zero_proposals.append(f)
        paid += len(pool)
    return paid, zero_proposals


def audit(root, revision):
    settings = read(root/"FROZEN_INVERSE.json")
    receipt = read(root/"dataset_multiband"/"ACQUISITION_AUDIT.json")
    assert receipt["qualified"] == receipt["expected"] == 26
    assert receipt["qualified_bands"] == 143 and receipt["qualified_source_rhs"] == 6552
    assert receipt["worst_original_relative_residual"] <= 1e-8
    runs = root/"results"/f"inverse_{revision}"
    sources = root/"results"/f"solver_{revision}"
    solver_receipts = [read(p) for p in sources.rglob("*.json") if "contended" not in p.parts]
    actual, planned, missed = validate_matrix(solver_receipts)
    assert (actual, planned, missed) == (750, 750, [])
    assert all(row["hardware"]["device"] == "cuda" and "RTX 4060" in row["hardware"]["gpu"]
               and row["contract"]["exclusive_gpu"] and
               not row.get("competing_gpu_clients") for row in solver_receipts)
    for row in solver_receipts:
        audit_solver_row(row)
    bench, widths = guarded_rows(solver_receipts)
    assert len(bench) == 720 and len(widths) == 180
    infer = Counter()
    phase_poor = []
    qualify_counts = Counter()
    for item in cases("main"):
        shared_base = runs/"shared_1lambda"/"prefix"/item.id
        shared = read(shared_base.with_suffix(".json"))
        assert shared["side"] == 24 and shared["device"] == "cuda"
        assert shared["settings"]["prefix_seconds"] == settings["settings"]["prefix_seconds"]
        with np.load(shared_base.with_suffix(".npz"), allow_pickle=False) as archive:
            low_seed, low_field = archive["material"], archive["prediction"]
        for side in VIEWS[item.scale]:
            view = f"{item.scale}_{side}"
            score_root = root/"results"/f"score_{revision}_{view}"
            for schedule in SCHEDULES[item.scale]:
                for method in METHODS:
                    relative = Path(item.id)/f"{side}sq"/schedule/method
                    stem = runs/view/relative
                    record = read(stem.with_suffix(".json"))
                    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as result:
                        assert np.array_equal(low_seed, result["f1_material"])
                        assert np.array_equal(low_field, result["f1_prediction"])
                        paid, no_proposals = verify_route(record, result, item, side, schedule, method, settings)
                    infer["routes"] += 1
                    infer["stage_receipts"] += len(record["stages"])
                    infer["paid_original_candidates_after_1lambda"] += paid
                    if no_proposals:
                        phase_poor.append(dict(id=item.id, side=side, schedule=schedule,
                                               method=method, frequencies=no_proposals))
                    score_path = score_root/relative
                    score = read(score_path.with_suffix(".json"))
                    assert score["case_id"] == item.id and score["scale"] == item.scale and score["side"] == side
                    infer["scores"] += 1
                    if score["heldout_qualified"]:
                        assert 0 <= score["heldout_max_original_residual"] <= 1e-8
                        with np.load(score_path.with_suffix(".npz"), allow_pickle=False) as proof:
                            assert proof[f"f{item.scale}_heldout_tx_index"].size == 16
                            expected = (64 if item.scale == 6 else 72, 16)
                            assert proof[f"f{item.scale}_holdout_prediction"].shape == expected
                        qualify_counts["blind_fields_original_qualification"] += 1
                    if score["success"]:
                        assert not score["air"]
                        assert score["rel_l2"] <= .5 and score["int_l2"] <= .5 and score["iou"] >= .7
                        qualify_counts[f"{item.scale}:{side} {schedule} {method} pass"] += 1
    assert infer["routes"] == infer["scores"] == 432 and infer["stage_receipts"] == 1584
    return dict(revision=revision, status="complete_matrix_verified", dataset_bands=receipt["qualified_bands"],
                dataset_original_rhs=receipt["qualified_source_rhs"], solver_qualified=sum(r["cold_qualified"] for r in bench),
                solver_fixed_material_rows=len(bench), registered_scaling_widths=len(widths),
                executed_scaling_widths=sum("pair_wall_seconds" in r for r in widths), **infer,
                outcome_counts=dict(qualify_counts), no_auxiliary_or_tangent_updates=phase_poor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.revision)
    _atomic_json(args.output, result)
    print({k: v for k, v in result.items() if k != "no_auxiliary_or_tangent_updates"})
