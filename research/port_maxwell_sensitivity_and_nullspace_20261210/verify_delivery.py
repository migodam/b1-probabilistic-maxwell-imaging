"""Recompute material, instrument, and both held-wave scores from the saved arrays."""

import csv
from itertools import product
import json

from phase_sweep import AMPS, EVIDENCE, METHODS, OLD, OUT, PHASES, ROOT, WINDOWS, _job_path, bridge

import numpy as np


def records(name):
    with (EVIDENCE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def rel_l2(x, y):
    return np.linalg.norm(x-y) / np.linalg.norm(y)


def rms(x):
    return np.sqrt(np.mean(np.abs(x)**2))


def phase_scores(rows):
    largest = 0.
    cached = {}
    for row in rows:
        window = row["window"]
        if window not in cached:
            # The three capture sources and full IDs are recorded by the frozen preparation.
            entry = json.loads((OUT / "freeze.json").read_text())["coverage"][window]
            source = ROOT / entry["capture"]
            geometry = WINDOWS[window][0]
            cached[window] = (entry, bridge._read_npz(source / "bridge_sealed.npz"),
                              bridge._read_npz(OLD / geometry / "sealed.npz"))
        entry, source, independent = cached[window]
        phase = float(row["phase_bound_deg"])
        amp = float(row["amplitude_bound_frac"])
        method = row["method"]
        index = int(row["index"])
        assert row["compound_observation_id"] == entry["observation_ids"][index]
        assert row["object_id"] == entry["object_ids"][index]
        fitfile = _job_path(OUT, (window, phase, amp, method, index))
        assert fitfile == ROOT / row["endpoint_artifact"]
        fit = bridge._read_npz(fitfile)
        receipt = json.loads(fit["receipt"].item())
        clock = receipt["prefix_time"] if receipt["prefix_fallback"] else receipt["seconds"]
        assert receipt["in_budget"] and clock <= 12. and receipt["nfev"] <= 45
        assert row["score_status"] == "scored"
        assert np.all(np.isfinite(fit["x"])) and np.min(fit["x"]) >= -1e-9 and np.max(fit["x"]) <= 4.+1e-9
        truth, estimate = independent["truth"][index], fit["x"].reshape(6, 6, 6)
        pred = bridge._read_npz(OUT / "holdout_predictions" / window / fitfile.name)
        measured = {
            "rel_l2": rel_l2(estimate, truth),
            "instrument_mismatch_at_fine_truth_over_sigma_complex":
                rms(bridge.upper(pred["fine_truth_instrument"]-source["target_clean"][index]))
                / float(row["target_sigma_complex"]),
        }
        for label in ("h1", "h2"):
            for kind, source_key in (("clean", "clean"), ("noisy", "raw")):
                difference = pred[label.upper()] - independent[f"{label}_{source_key}"][index]
                if label == "h2":
                    a, b = np.triu_indices(difference.shape[-1])
                    difference = difference[..., a, b]
                measured[f"{label}_{kind}_over_sigma_complex"] = rms(difference) / 2e-4
        largest = max(largest, *(abs(value-float(row[key])) for key, value in measured.items()))
    return largest


def main():
    coarse = records("phase_q_sensitivity_objects.csv")
    fine = records("phase_refined_endpoints.csv")
    summary = records("phase_q_sensitivity.csv")
    crossing = records("phase_boundaries_measured.csv")
    replay = records("phase_q_sensitivity_archive_replay.csv")
    rank = records("jacobian_nullspace_decomp.csv")
    certificate = json.loads((EVIDENCE / "astra_dyadic_minors.json").read_text())
    keys = ("window", "phase_bound_deg", "amplitude_bound_frac", "method")
    groups = {}
    for row in coarse:
        key = tuple(row[col] for col in keys)
        groups.setdefault(key, []).append(row)
    expected = set(product(WINDOWS, PHASES, AMPS, METHODS, range(6)))
    actual = {(r["window"], float(r["phase_bound_deg"]), float(r["amplitude_bound_frac"]),
               r["method"], int(r["index"])) for r in coarse}
    assert len(coarse) == len(actual) == 504 and actual == expected
    assert len(groups) == len(summary) == 84
    max_summary = 0.
    for row in summary:
        group = groups[tuple(row[col] for col in keys)]
        assert len(group) == int(row["n_scored"]) == 6
        for label in ("rel_l2", "iou", "h1_clean_over_sigma_complex", "h2_clean_over_sigma_complex",
                      "h1_noisy_over_sigma_complex", "h2_noisy_over_sigma_complex",
                      "instrument_mismatch_at_fine_truth_over_sigma_complex"):
            quantiles = np.quantile([float(item[label]) for item in group], [.25, .5, .75])
            values = [float(row[f"{label}_{suffix}"]) for suffix in ("q1", "median", "q3")]
            max_summary = max(max_summary, float(np.max(np.abs(quantiles-values))))
    assert len(replay) == 24 and all(float(value) == 0. for row in replay for key, value in row.items()
                                    if key.endswith("_ours_minus_archive"))
    assert len(records("phase_redlines_measured.csv")) == 24
    material_medians = {}
    for row in coarse + fine:
        key = (row["window"], float(row["phase_bound_deg"]), float(row["amplitude_bound_frac"]), row["method"])
        material_medians.setdefault(key, []).append(float(row["rel_l2"]))
    assert all(len(values) == 6 for values in material_medians.values())
    for bracket in crossing:
        amp = float(bracket["amplitude_bound_frac"])
        method, window = bracket["method"], bracket["window"]
        low, high = (float(bracket[f"bracket_{end}_deg"]) for end in ("lo", "hi"))
        assert 0. < high - low <= .03125
        margins = []
        for phase in (low, high):
            result = np.median(material_medians[window, phase, amp, method])
            if bracket["test"] == "Rel_L2_gate":
                margin = result-float(bracket["threshold_rell2"])
            else:
                margin = np.median(material_medians["closed75", phase, amp, method])-result
            margins.append(margin)
        assert (margins[0] <= 0.) != (margins[1] <= 0.)
        assert max(abs(a-float(bracket[f"margin_{end}"])) for a, end in zip(margins, ("lo","hi"))) < 1e-12
    assert len(rank) == certificate["conditions"] == 72
    assert len({(row["geometry"], row["object_id"], row["anchor"], row["mode"]) for row in rank}) == 72
    max_rank_error = 0.
    for row in rank:
        cap = 20 if row["mode"] == "static" else 156
        real_rows = 400 if row["mode"] == "switch" else cap
        with np.load(ROOT / row["raw_array_path"], allow_pickle=False) as archive:
            assert archive["J_real"].shape == (real_rows, 216)
            assert archive["right_singular_vectors"].shape == (216, 216)
            assert tuple(archive["dimension_cutoffs"]) == (int(row["rank_effective"]), cap, 216)
            directions = archive["right_singular_vectors"]
            for material in ("truth", "estimate", "error"):
                x = archive[f"raw_material_{material}"]
                projection = directions.T @ x
                max_rank_error = max(max_rank_error, abs(np.dot(projection, projection)/np.dot(x, x)-1))
        assert int(row["nullity_exact_lower_bound"]) == 216-cap
    max_endpoints = phase_scores(coarse+fine)
    assert max(max_endpoints, max_summary, max_rank_error) < 1e-10
    audit = dict(independent_objects=6, core_fits=len(coarse), core_groups=len(summary),
                 refined_fits=len(fine), measured_crossings=len(crossing), exact_historical_replays=len(replay),
                 jacobian_and_rank_certificates=len(rank),
                 max_endpoint_score_difference=max_endpoints,
                 max_summary_quantile_difference=max_summary,
                 max_projection_energy_relative_closure=max_rank_error)
    (EVIDENCE / "delivery_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
