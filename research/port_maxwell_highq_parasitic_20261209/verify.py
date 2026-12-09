"""Recompute the scored gates from the sealed arrays and verify charged observations."""

import argparse
import csv
import json
from pathlib import Path

from window import (ACTIVE, fit_schedule, hardware_loads, read_json, read_npz, write_json)

import numpy as np
from threadpoolctl import threadpool_limits

from acquire import rms
from design import HOLDOUT_SIGMA, REFERENCE_DWELL, time_budget
from evaluate import holdout_metrics, material_metrics
from network import load, upper, z_to_s


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify_one(directory):
    scores = directory / "scores"
    contract = read_json(directory / "contract.json")
    legal = read_npz(directory / "legal.npz")
    sealed = read_npz(directory / "sealed.npz")
    pred = read_npz(scores / "predictions.npz")
    rows = table(scores / "objects.csv")
    pairs = table(scores / "pairs.csv")
    observed = {(r["condition"], r["method"], int(r["index"])): r for r in rows}
    expected = set(fit_schedule(contract))
    if len(rows) != len(observed) or set(observed) != expected:
        raise ValueError(f"{directory.name}: expected {len(expected)} distinct fits, found {len(rows)}")
    expected_switch = {k: v for k, v in contract["conditions"].items() if v["method"] == "switch"}
    if (len(legal["objects"]) != 6 or len(pairs) != 6 * len(expected_switch)
            or len({row["observation_id"] for row in rows}) != len(contract["conditions"]) * 6):
        raise ValueError("cohort or condition count differs")
    if any(k.startswith(("truth", "h1_", "h2_", "z_train", "s_train")) or "tolerance" in k for k in legal):
        raise ValueError("illegal fitting input")
    np.testing.assert_array_equal(pred["truth"], sealed["truth"])
    np.testing.assert_array_equal(pred["axes"], legal["axes"])
    volume = float(np.prod(np.diff(legal["axes"], axis=1)[:, 0]))
    conditions = contract["conditions"]
    wave_comparisons, max_metric_error = 0, 0.
    checking = ("h1_clean_rms", "h2_clean_rms", "h1_noisy_rms", "h2_noisy_rms")
    for (condition, method, index), row in observed.items():
        key = f"{condition}__{method}__{index:02}"
        x = pred[f"{key}_x"].ravel()
        result = material_metrics(x, sealed["truth"][index].ravel(), volume)
        result.update(holdout_metrics("h1", pred[f"{key}_h1"], sealed, index),
                      **holdout_metrics("h2", pred[f"{key}_h2"], sealed, index, triangle=True))
        for field in ("rel_l2", "iou", "inside_rel_l2", "bg_rms", "pred_volume", "truth_volume", *checking):
            max_metric_error = max(max_metric_error, abs(float(row[field]) - result[field]))
        for field in checking:
            stored = float(row[f"{field}_over_sigma"])
            np.testing.assert_allclose(stored, result[field] / (np.sqrt(2)*HOLDOUT_SIGMA), rtol=1e-13)
            wave_comparisons += 1
    for label, setting in conditions.items():
        recomputed = time_budget(setting["na"], setting["k"], setting["snr"],
                                 {"switch": "internal", "full": "full", "static": "static"}[setting["method"]])
        billed = sum(setting[item] for item in ("blank_s", "switch_s", "source_s", "target_integration_s"))
        np.testing.assert_allclose(billed, 12., rtol=0, atol=1e-13)
        sigma = 10**(-setting["snr"] / 20) * np.sqrt(REFERENCE_DWELL / (2 * setting["dwell_s"]))
        for value in (setting["thermal_sigma"], recomputed["thermal_sigma"]):
            np.testing.assert_allclose(sigma, value, rtol=1e-13)
        if setting["method"] != "switch":
            continue
        na, k = setting["na"], setting["k"]
        options = {"ron": setting["ron"], "loss": setting["loss"]}
        gamma = legal[f"{label}_gamma"]
        nominal = hardware_loads(legal[f"p{na}_code"][:k], **options)
        np.testing.assert_array_equal(gamma, nominal)
        for i, tolerance in enumerate(sealed[f"p{na}_tolerance"]):
            actual = hardware_loads(legal[f"p{na}_code"][:k], tolerance=tolerance, **options)
            np.testing.assert_array_equal(actual, sealed[f"{label}_gamma"][i])
            waves, _ = load(sealed["s_train_clean"][i], ACTIVE[na], actual)
            np.testing.assert_allclose(waves, sealed[f"{label}_wave_clean"][i], rtol=1e-12, atol=1e-14)
    if max_metric_error > 1e-12:
        raise ArithmeticError(f"{directory.name}: score discrepancy {max_metric_error:g}")
    gates = {"material_near": 0, "joint": 0}
    for pair in pairs:
        label, i = pair["condition"], int(pair["index"])
        setting = expected_switch[label]
        native, virtual = (observed[label, m, i] for m in ("native", "virtual"))
        static, full = (observed[setting[m], m, i] for m in ("static", "full"))
        fit_ok = native["compute_in_budget"] == full["compute_in_budget"] == "True"
        material = (float(native["rel_l2"]) <= float(full["rel_l2"]) + .08
                    and float(full["iou"]) <= float(native["iou"]) + .08 and fit_ok)
        waves = all(float(native[k]) < min(float(static[k]), float(virtual[k])) for k in checking)
        passivity = all(float(x["physical_S_max_sv"]) < 1 + 1e-10 for x in (native, virtual, static, full))
        joint = material and waves and passivity and static["compute_in_budget"] == virtual["compute_in_budget"] == "True"
        for column, decision in (("material_near", material), ("joint", joint)):
            if pair[column] != str(decision):
                raise ArithmeticError(f"{directory.name}: gate mismatch {label}/{i}/{column}")
            gates[column] += decision
    physical = read_json(directory / "acquisition.json")
    passive_min = min(a["minimum_wave_passivity"] for group in physical["audits"].values() for a in group)
    return dict(fixture=directory.name, records=len(rows), switch_cells=len(expected_switch),
                gate_pairs=len(pairs), held_metrics_recomputed=wave_comparisons, maximum_score_error=max_metric_error,
                minimum_full_wave_power_defect=passive_min, candidate_counts=gates,
                no_out_of_budget_ranking=all(row["compute_in_budget"] == "True" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        results = [verify_one(directory) for directory in args.directories]
    write_json(args.output, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
