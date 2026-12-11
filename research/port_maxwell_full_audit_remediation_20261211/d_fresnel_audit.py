"""Rebuild Fresnel 3D material and complex-wave scores from source arrays."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / ".artifacts/port_maxwell_gpu_fresnel_20261207"
CACHE = ROOT / ".artifacts" / HERE.name / "d_fresnel_forward"
EVIDENCE = HERE / "evidence"
SOURCE = HERE.parent / "port_maxwell_gpu_fresnel_20261207/refine"
sys.path.insert(0, str(SOURCE))

from fresnel_geometry_score import FRAMES, _inside, nominal_fraction

TARGETS = {"target-01": "TwoCubes", "target-02": "Cylinder", "target-03": "CubeSpheres"}
VIEWS = ("iop_processed", "raw_difference")
FIT = tuple(f for f in range(4000, 7251, 250) if f != 5250)
OUT = (7500, 7750, 8000)
ARMS = ("dbim", "cie", "chaumet")
POSE = ("pose_air", "pose_radial_grid", "pose_resolved_bootstrap")
GROUPS = ("fit_pp", "cross_only", "in_pp", "in_tp", "out_pp", "out_tp", "unused", "saturated")


def read_json(path):
    return json.loads(path.read_text())


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def json_dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    if rows:
        columns = tuple(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


@lru_cache(maxsize=4)
def raw_target(root, label):
    tables = []
    for pol_index, pol in enumerate(("PP", "TP")):
        rows = np.loadtxt(root / "raw" / f"{label}_{pol}.exp")
        if rows.shape != (45927, 10) or not np.isfinite(rows).all():
            raise ValueError(f"Unexpected .exp schema for {label}/{pol}")
        indices = rows[:, [3, 0, 1, 2]].copy()
        indices[:, 0] *= 1000
        rounded = np.rint(indices).astype(int)
        if not np.allclose(rounded, indices, rtol=0, atol=1e-5):
            raise ValueError(f"Frequency or angle off grid for {label}/{pol}")
        rounded[:, [1, 3]] %= 360
        keys = np.column_stack((rounded, np.full(len(rows), pol_index)))
        if len(np.unique(keys, axis=0)) != len(keys):
            raise ValueError(f"Duplicate physical channel for {label}/{pol}")
        incident = rows[:, 4] + 1j * rows[:, 5]
        recorded_total = rows[:, 6] + 1j * rows[:, 7]
        official = rows[:, 8] + 1j * rows[:, 9]
        fitting_frequencies = np.isin(keys[:, 0], FIT)
        groups = np.full(len(keys), "unused", dtype="U14")
        groups[fitting_frequencies] = ("fit_pp", "cross_only")[pol_index]
        groups[keys[:, 0] == 5250] = ("in_pp", "in_tp")[pol_index]
        groups[np.isin(keys[:, 0], OUT)] = ("out_pp", "out_tp")[pol_index]
        if pol_index == 0:
            groups[official == 0] = "saturated"
        tables.append({"keys": keys, "iop_processed": official, "raw_difference": recorded_total - incident,
                       "group": groups})
    return {name: np.concatenate([table[name] for table in tables]) for name in tables[0]}


def expected_design(raw):
    f, _, _, _, pol = raw["keys"].T
    return raw["keys"][(f == 5250) | np.isin(f, OUT) | ((pol == 1) & np.isin(f, FIT))]


def verify_packets(root):
    online = root / "online_verified"
    policy = {}
    with ZipFile(root / "colab_t4/fresnel_verified_online.zip") as archive:
        expected = {f"blind_online/{view}/{leaf}"
                    for view in VIEWS for leaf in ("calibration.json", "fit_observation.txt",
                    *(f"{target}_{role}.npz" for target in TARGETS for role in ("fit", "predict_keys")))}
        if set(archive.namelist()) != expected:
            raise ValueError("Historical online archive includes unexpected entries")
        for view in VIEWS:
            for name in ("calibration.json", "fit_observation.txt"):
                if archive.read(f"blind_online/{view}/{name}") != (online / view / name).read_bytes():
                    raise ValueError("Deployed calibration or observation selector differs")
            for target, label in TARGETS.items():
                raw = raw_target(root, label)
                train, design = raw["group"] == "fit_pp", expected_design(raw)
                vault = read_npz(root / "scorer_raw" / f"{target}_held.npz")
                hold = np.isin(raw["group"], GROUPS[1:6])
                assert np.array_equal(vault["keys"], raw["keys"][hold])
                assert np.array_equal(vault["iop_scatter"], raw["iop_processed"][hold])
                assert np.array_equal(vault["raw_difference"], raw["raw_difference"][hold])
                assert np.array_equal(vault["group"], raw["group"][hold])
                for role, fields in (("fit", {"keys": raw["keys"][train], "waveform": raw[view][train]}),
                                     ("predict_keys", {"keys": design})):
                    name = f"{target}_{role}.npz"
                    zipped = read_npz(BytesIO(archive.read(f"blind_online/{view}/{name}")))
                    local = read_npz(online / view / name)
                    assert set(zipped) == set(local) == set(fields)
                    for field in fields:
                        assert np.array_equal(zipped[field], local[field])
                        assert np.array_equal(local[field], fields[field])
                policy[f"{view}/{label}"] = {"observation_id": f"fresnel3d_{label}_{view}",
                                              "raw_rows": len(raw["keys"]), "requested_rows": len(design),
                                              "fit_rows": int(train.sum()), "scored_held_rows": int(hold.sum())}
    return policy


def save_keyed_masks(root):
    """Publish the acquisition roles and saturation flags without any complex targets."""
    fields = {"key_columns": np.array(["f_MHz", "tx_az_deg", "tx_polar_deg", "rx_az_deg", "0_PP_1_TP"]),
              "role_names": np.array(GROUPS)}
    for label in TARGETS.values():
        raw = raw_target(root, label)
        index = {name: code for code, name in enumerate(GROUPS)}
        fields[f"{label}_keys"] = raw["keys"].astype(np.uint16)
        fields[f"{label}_role"] = np.array([index[group] for group in raw["group"]], dtype=np.uint8)
    np.savez_compressed(EVIDENCE / "d_fresnel_keyed_masks.npz", **fields)


def wave_scores(prediction, measured):
    n = len(measured)
    signal = float(np.vdot(measured, measured).real)
    difference = np.asarray(prediction, dtype=np.complex128) - measured
    error = float(np.vdot(difference, difference).real)
    if not n or signal <= 0 or not np.isfinite(error):
        raise ValueError("Wave score needs finite nonempty measured and predicted channels")
    return {"n": n, "relative_l2": np.sqrt(error / signal), "complex_rms": np.sqrt(error / n),
            "zero_rms": np.sqrt(signal / n), "zero_error_energy_reduction": 1 - error / signal}


def align_wave(array, keys):
    all_keys = list(map(tuple, array["keys"]))
    lookup = dict(zip(all_keys, array["waveform"], strict=True))
    if len(lookup) != len(all_keys):
        raise ValueError("Duplicate prediction keys")
    return np.array([lookup.get(tuple(key), np.nan + 1j * np.nan) for key in keys])


def scores_by_group(array, raw, view, groups):
    selection = np.isin(raw["group"], groups)
    experiment = raw["keys"][selection]
    waveform = align_wave(array, experiment)
    if not np.isfinite(waveform).all():
        raise ValueError("A scored channel is missing from the prediction seal")
    measured, group = raw[view][selection], raw["group"][selection]
    out = []
    for condition in groups:
        mask = group == condition
        out.append({"group": condition, "frequency_MHz": "pooled", **wave_scores(waveform[mask], measured[mask])})
        for f in np.unique(experiment[mask, 0]):
            use = mask & (experiment[:, 0] == f)
            out.append({"group": condition, "frequency_MHz": int(f),
                        **wave_scores(waveform[use], measured[use])})
    return out


def volume_scores(contrast, fractions, epsilon, cell_measure, threshold=.5):
    inside = fractions >= 1 - 1e-12
    outside = fractions <= 1e-12
    target = (epsilon - 1) * fractions
    delta = contrast - target
    support = contrast >= threshold
    intersection = fractions[support].sum() * cell_measure
    estimated = np.count_nonzero(support) * cell_measure
    reference = fractions.sum() * cell_measure
    sorted_fractions = np.sort(fractions.ravel())[::-1]
    best_intersection = np.cumsum(sorted_fractions)
    best_union = sorted_fractions.sum() + np.arange(1, fractions.size + 1) - best_intersection
    return {"contrast_rel_l2": float(np.linalg.norm(delta.ravel()) / np.linalg.norm(target.ravel())),
            "epsilon_rmse": float(np.sqrt(np.mean(delta**2))),
            "inside_epsilon_rmse": float(np.sqrt(np.mean(delta[inside]**2))) if inside.any() else None,
            "inside_epsilon_mean": float(1 + contrast[inside].mean()) if inside.any() else None,
            "outside_epsilon_rms_over_air": float(np.sqrt(np.mean(contrast[outside]**2))) if outside.any() else None,
            "iou": float(intersection / (estimated + reference - intersection)),
            "iou_ceiling": float(np.max(best_intersection / best_union)),
            "nominal_measure": float(reference), "predicted_measure": float(estimated)}


@lru_cache(maxsize=24)
def cached_fractions(target, n, width, variant):
    return nominal_fraction(target, n, width, variant)


def geometry_scores(contrast, target, width):
    n = len(contrast)
    frame = FRAMES[target]
    scores = []
    for variant in ("figure", *frame["variants"]):
        fractions = cached_fractions(target, n, width, variant)
        epsilon = 2.30 if variant == "catalog_epsilon_2p30" else frame["epsilon"]
        for threshold in (.25, .5, 1.) if variant == "figure" else (.5,):
            scores.append({"variant": variant, "threshold_chi": threshold, "grid": n, "axis": "volume",
                           **volume_scores(contrast, fractions, epsilon, (width / n)**3, threshold)})
    for axis, coordinate in enumerate(frame["slices_mm"]):
        h = width / n
        section = min(n - 1, int(np.floor((coordinate + width / 2) / h + 1e-10)))
        local_points = ((np.arange(n * 8) + .5) / (8 * n) - .5) * width
        positions = [local_points[:, None], local_points[None, :]]
        positions.insert(axis, coordinate)
        fraction = _inside(target, *positions, "figure").reshape(n, 8, n, 8).mean((1, 3))
        scores.append({"variant": "figure", "threshold_chi": .5, "grid": n, "axis": "xyz"[axis],
                       "coordinate_relative_to_box_mm": coordinate,
                       **volume_scores(np.take(contrast, section, axis=axis), fraction, frame["epsilon"], h**2)})
    return scores


def expand_material(contrast):
    enlarged = contrast
    for axis in range(3):
        enlarged = np.repeat(enlarged, 2, axis=axis)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                assert np.array_equal(contrast, enlarged[i::2, j::2, k::2])
    return enlarged


def read_material(folder):
    raw = read_npz(folder / "material.npz")
    material = raw["material"]
    assert material.shape == (2, 24, 24, 24) and np.isfinite(material).all()
    assert np.array_equal(raw["epsilon_real"], 1 + material[0])
    assert np.array_equal(raw["loss_at_6_ghz"], material[1])
    assert material[0].min() >= 0 and material[0].max() <= 7 and not np.any(material[1])
    if (folder / "checkpoint_material.npz").is_file():
        checkpoint = read_npz(folder / "checkpoint_material.npz")
        assert np.array_equal(material, checkpoint["material"])
    return material[0].astype(np.float64)


def cost(ledger):
    def count(name):
        return sum(row.get(name, 0) for row in ledger.values())

    return {"mvp_original_fp32": count("active_rhs_mvp") - count("bulk_rhs_mvp"),
            "mvp_preconditioner_fp32": count("bulk_rhs_mvp"), "mvp_audit_fp64": count("fp64_rhs_mvp"),
            "mvp_fp32_padded": count("padded_rhs_mvp"), "mvp_fp64_padded": count("fp64_padded_rhs_mvp"),
            "mvp_total_active": count("active_rhs_mvp") + count("fp64_rhs_mvp"),
            "explicit_adjoint_rhs": count("explicit_adjoint_rhs"),
            "recycle_refresh_rhs_saved": count("recycle_refresh_rhs_saved"),
            "warm_start_rhs": count("warm_start_rhs"), "exact_port_reuse_rhs": count("exact_port_reuse_rhs")}


def stopping(receipt, *, arm):
    fit = receipt["fit_receipt"]
    history = fit.get("history", [])
    audit = fit.get("audit", [])
    accepted = [row for row in history if row["event"] == "accepted"]
    accepted.extend(row for row in audit if row["status"] == "accepted")
    stage = fit.get("cie_stages", [])
    return {"stop": fit["stop_reason"], "optimiser_accepted": len(accepted), "CIE_I_stage_steps": [s["steps"] for s in stage],
            "CIE_I_stage_stops": [s["reason"] for s in stage],
            "CIE_I_latest_accepted_step": accepted[-1]["step"] if accepted and arm == "cie" else None,
            "latest_accepted_s": max((row["elapsed_s"] for row in accepted if "elapsed_s" in row), default=None),
            "continuation_prefix": fit.get("coarse_frequency_prefix"),
            "history_event_counts": {label: sum(row.get("event") == label for row in history)
                                     for label in sorted(set(row["event"] for row in history))},
            "CIE_I_audit_status_counts": {label: sum(row["status"] == label for row in audit)
                                          for label in sorted(set(row["status"] for row in audit))}}


def main_entries(root):
    seals = root / "colab_t4/fresnel_verified_sealed"
    for view in VIEWS:
        for target in TARGETS:
            arms = ARMS
            if view == "iop_processed":
                arms += ("dbim_continuation",)
                if target == "target-02":
                    arms += ("dbim_plain",)
            for arm in arms:
                yield view, target, arm, seals / view / target / arm
    for arm in POSE:
        yield "iop_processed", "target-02", arm, root / "colab_t4" / f"cylinder_{arm}" / "iop_processed/target-02/dbim_continuation"


def read_fit_cache(cache, raw, view, target, arm):
    fit = raw["group"] == "fit_pp"
    signals, predictions = [], []
    rows = []
    for f in FIT:
        leaf = cache / view / target / arm / f"{f}.npz"
        if not leaf.exists():
            continue
        use = fit & (raw["keys"][:, 0] == f)
        saved = read_npz(leaf)
        if not np.array_equal(saved["keys"], raw["keys"][use]) or float(saved["original_residual"]) > 1e-5:
            raise ValueError(f"CPU replay fails key/residual check at {leaf}")
        measured, predicted = raw[view][use], saved["waveform"]
        signals.append(measured)
        predictions.append(predicted)
        rows.append({"group": "fit_pp", "frequency_MHz": f, **wave_scores(predicted, measured),
                     "replay_residual": float(saved["original_residual"]),
                     "replay_seconds": float(saved["wall_seconds"]),
                     "replay_dense_support_order": int(saved.get("dense_support_order", 0))})
    pooled = wave_scores(np.concatenate(predictions), np.concatenate(signals)) if len(rows) == len(FIT) else None
    if pooled is not None:
        rows.insert(0, {"group": "fit_pp", "frequency_MHz": "pooled", **pooled})
    return pooled, rows


def mirror_height(raw, view, calibration):
    selected = raw["group"] == "fit_pp"
    keys, observations = raw["keys"][selected], raw[view][selected]
    heights_mm = np.arange(-60., 60.125, .25)
    wave = dict(zip(map(tuple, keys), observations, strict=True))
    bands = {}
    phase_sign = 1 if calibration["conjugate_model"] else -1
    for f in FIT:
        chosen = keys[(keys[:, 0] == f) & (keys[:, 2] < 90)]
        pair_source = [(key, (f, a, 180 - p, r, pol)) for key in map(tuple, chosen)
                       for _, a, p, r, pol in (key,) if (f, a, 180 - p, r, pol) in wave]
        upper = np.array([wave[key] for key, _ in pair_source])
        lower = np.array([wave[key] for _, key in pair_source])
        angle = np.array([key[2] for key, _ in pair_source])
        coefficient = phase_sign * 4 * np.pi * f * 1000 / 299792458. * np.cos(np.deg2rad(angle))
        energies = np.sum(abs(upper - lower * np.exp(1j * np.outer(heights_mm, coefficient))) ** 2, axis=1)
        bands[f] = (energies, float(np.sum(abs(upper)**2 + abs(lower)**2)), len(angle))
    center = np.flatnonzero(heights_mm == 0).item()
    low = [v for f, v in bands.items() if f <= 5000]
    pooled = sum(v[0] for v in low)
    optimum = int(np.argmin(pooled))
    low_energy = sum(v[1] for v in low)
    per_f = [{"f_MHz": f, "pairs": n, "pair_rel_zero": np.sqrt(energy[center] / denominator),
              "pair_rel_shifted": np.sqrt(energy[optimum] / denominator),
              "best_z_mm": float(heights_mm[np.argmin(energy)])}
             for f, (energy, denominator, n) in bands.items()]
    leave_one_out = [float(heights_mm[np.argmin(pooled - v[0])]) for v in low]
    return {"height_mm": float(heights_mm[optimum]), "fit_rows": len(keys), "pairs": sum(v[2] for v in bands.values()),
            "floor_selected_model_class": np.sqrt(sum(v[0][center] for v in bands.values())
                                                   / (2 * np.sum(abs(observations)**2))),
            "low_pair_rel_zero": np.sqrt(pooled[center] / low_energy),
            "low_pair_rel_shifted": np.sqrt(pooled[optimum] / low_energy),
            "low_height_leave_one_frequency_out_mm": leave_one_out,
            "sweep_height_mm": heights_mm.tolist(), "sweep_pair_rel": (pooled / low_energy)**.5,
            "by_frequency": per_f}


def standard_audit(root, calibrations):
    raw = raw_target(root, "TwoSpheres")
    outputs = []
    model_selection = defaultdict(list)
    path = root / "refine/twospheres_full/standard_predictions.npz"
    with np.load(path, allow_pickle=False) as arrays:
        for f in range(3000, 8001, 250):
            keys = arrays[f"keys_{f}"]
            model = arrays[f"physical_{f}"]
            test_sources = np.isin(keys[:, 0], (80, 240))
            test_receivers = np.isin(keys[:, 2], (30, 70, 110, 150, 190, 230, 270, 310, 350))
            dev_sources = keys[:, 0] == 160
            dev_receivers = np.isin(keys[:, 2], (0, 80, 160, 240, 320))
            dual_angle = test_sources & test_receivers
            development = dev_sources & dev_receivers
            training = ~(test_sources | test_receivers | dev_sources | dev_receivers)
            assert np.array_equal(dual_angle, arrays[f"held_{f}"])
            assert np.array_equal(development, arrays[f"dev_{f}"])
            assert np.array_equal(training, arrays[f"train_{f}"])
            for view in VIEWS:
                instrument = calibrations[view]
                gains = instrument["by_frequency"][str(f)]
                physical = model.conj() if instrument["conjugate_model"] else model
                pp = physical[:, 0] * complex(*gains["gain_pp"])
                leak = physical[:, 0] * complex(*gains["leak_tp_from_pp"])
                tp = physical[:, 1] * complex(*gains["gain_tp"]) + leak
                assert np.allclose(np.column_stack((pp, tp)), arrays[f"{view}_{f}_prediction"], rtol=1e-12, atol=1e-13)
                for pol, prediction in enumerate((pp, tp)):
                    use = (raw["keys"][:, 0] == f) & (raw["keys"][:, 4] == pol)
                    assert np.array_equal(raw["keys"][use, 1:4], keys)
                    legal = dual_angle & (raw["group"][use] != "saturated")
                    legal_fit = training & (raw["group"][use] != "saturated")
                    measured = raw[view][use]
                    columns = [0] if pol == 0 else [1, 0]
                    fitted = np.linalg.lstsq(physical[legal_fit][:, columns], measured[legal_fit], rcond=None)[0]
                    deployed = [complex(*gains[k]) for k in (("gain_pp",) if pol == 0 else
                                                              ("gain_tp", "leak_tp_from_pp"))]
                    assert np.allclose(fitted, deployed, rtol=1e-12, atol=1e-12)
                    calculated = {**wave_scores(prediction[legal], measured[legal]),
                                  "calibration_fit_rows": int(legal_fit.sum()),
                                  "max_calibration_coeff_diff": float(np.max(abs(fitted - deployed)))}
                    if pol:
                        null = legal & (keys[:, 1] == 90)
                        corrected = (measured - leak)[null]
                        calculated.update(null_n=int(null.sum()), null_corrected_complex_rms=np.sqrt(np.mean(abs(corrected)**2)))
                        calculated["null_model_tp_over_pp_rms"] = float(
                            np.linalg.norm(physical[null, 1]) / np.linalg.norm(physical[null, 0]))
                        g_simple = np.linalg.lstsq(physical[legal_fit, 1:2], measured[legal_fit], rcond=None)[0][0]
                        dev_plain = np.linalg.norm((physical[:, 1] * g_simple - measured)[development])
                        dev_leakage = np.linalg.norm((prediction - measured)[development])
                        calculated["TP_dev_leakage_to_simple_error"] = float(dev_leakage / dev_plain)
                        model_selection[view].append(calculated["TP_dev_leakage_to_simple_error"])
                    outputs.append({"view": view, "frequency_MHz": f, "pol": ("PP", "TP")[pol], **calculated})
    for view, ratios in model_selection.items():
        assert np.mean(ratios) < .98 and np.count_nonzero(np.array(ratios) < 1) > len(ratios) / 2, view
    return outputs


def write_english_tables(summary, nominal):
    path = HERE / "d_fresnel_tables_en.md"
    methods = {"cie": "3D FFT-CIE-I", "chaumet": "Chaumet–Belkebir CG", "dbim": "DBIM–LM",
               "dbim_plain": "DBIM–LM, direct", "dbim_continuation": "DBIM–LM with continuation",
               "pose_air": "Shifted, air init.", "pose_radial_grid": "Shifted, radial init.",
               "pose_resolved_bootstrap": "Shifted, 4 GHz bootstrap and defect repair"}
    lines = ["# Fresnel 3D measured-data comparison tables", "",
             "PP denotes co-polarized acquisition and TP denotes cross-polarized acquisition. Complex-wave and material "
             "scores below use acquisition masks and published nominal geometry, respectively. "
             "Every material estimate uses a 24³ grid. The 48³ forward readout uses the same material "
             "subdivided into smaller cells. The fit deadline is 210 seconds on a Tesla T4. Elapsed fit time "
             "includes work that crossed the deadline. Total elapsed time includes held-out readout."]

    def pct(number):
        return "—" if number is None else f"{number * 100:.2f}%"

    def table(headings, cells):
        lines.append("| " + " | ".join(headings) + " |")
        lines.append("| " + " | ".join("---" for _ in headings) + " |")
        for row in cells:
            lines.append("| " + " | ".join(row) + " |")

    for source, title in (("iop_processed", "Publisher-processed measurements"),
                          ("raw_difference", "Raw total field minus empty field"),
                          ("iop_processed", "Cylinder post-exposure pose replays")):
        pose_section = title.startswith("Cylinder")
        lines.extend(("", f"## {title}", ""))
        rows = [r for r in summary if r["view"] == source and r["arm"].startswith("pose_") == pose_section]
        table(("Target", "Method", "Fit PP†", "Same-band TP", "5.25 GHz PP", "5.25 GHz TP", "Out-of-band PP",
               "Out-of-band TP", "48³ out-of-band TP", "Contrast relative error", "Nominal volume IoU"),
              ([r["target"], methods[r["arm"]], pct(r["independent_training_rel_l2"]),
                *(pct(r[key + "_rel_l2"]) for key in GROUPS[1:6]), pct(r.get("fine_out_tp_rel_l2")),
                pct(r["contrast_rel_l2"]), f"{r['iou_volume']:.3f}"] for r in rows))
    lines.extend(("", "† Fit PP is independently re-solved from the sealed material. The CSV retains both the "
                  "historical receipt and the independent fit, their difference, and any incomplete tone counts.",
                  "", "## GPU stopping and timing", ""))
    table(("View", "Target", "Method", "Fit s", "Total s", "Active MVP", "Max readout residual", "Stop"),
          ([r["view"], r["target"], methods[r["arm"]], f"{r['fit_elapsed_s']:.2f}", f"{r['total_elapsed_s']:.2f}",
            f"{r['mvp_total_active']:,}", f"{r['max_original_VIE_residual']:.2e}", r["stop"]] for r in summary))
    lines.extend(("", "## Known-cylinder forward check", "",
                  "These are post-exposure runs using the published geometry and lossless relative permittivity 3.05. "
                  "The independent CPU solve uses the same cell spacing as the equivalent grid and the original "
                  "finite-distance receive geometry.", ""))
    table(("Equivalent grid", "Body axis", "Pose", "GHz", "PP relative error", "Absolute complex RMS", "Residual"),
          ([f"{r['forward_grid_equivalent']}³", r["axis"], r["pose"], f"{r['frequency_MHz']/1000:.2f}",
            pct(r["relative_l2"]), f"{r['complex_rms']:.6f}", f"{r['original_residual']:.2e}"] for r in nominal))
    lines.extend(("", "[Wave and per-frequency scores](evidence/d_fresnel_waves.csv) · "
                  "[Material accuracy and sensitivity](evidence/d_fresnel_material.csv) · "
                  "[All numerical and cost fields](evidence/d_fresnel_summary.csv)", ""))
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=Path, default=OLD)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--require-complete-replays", action="store_true")
    args = parser.parse_args()
    root, cache = args.origin, args.cache
    EVIDENCE.mkdir(exist_ok=True)
    cases = list(main_entries(root))
    for view, target, arm, folder in cases:
        needed = ("sealed_receipt.json", "prediction.npz", "material.npz")
        if any(not (folder / leaf).is_file() for leaf in needed):
            raise FileNotFoundError(f"Incomplete sealed case {view}/{target}/{arm}: {folder}")
    policy = verify_packets(root)
    calibration = {view: read_json(root / "online_verified" / view / "calibration.json") for view in VIEWS}

    masks, scores, geometries, summary, notes = [], [], [], [], {}
    cross_backend = []
    for target, label in TARGETS.items():
        raw = raw_target(root, label)
        for f in np.unique(raw["keys"][:, 0]):
            for pol in (0, 1):
                selected = (raw["keys"][:, 0] == f) & (raw["keys"][:, 4] == pol)
                masks.append({"target": label, "f_MHz": int(f), "pol": ("PP", "TP")[pol],
                              **{g: int(np.sum(raw["group"][selected] == g)) for g in GROUPS}})
    for view, target, arm, folder in cases:
        label = TARGETS[target]
        keys = {"view": view, "target": label, "arm": arm}
        raw = raw_target(root, label)
        receipt = read_json(folder / "sealed_receipt.json")
        assert (view, target, "dbim_continuation" if arm.startswith("pose_") else arm) == (
            receipt["view"], receipt["target"], receipt["arm"])
        assert receipt["calibration_id"] == calibration[view]["calibration_id"]
        assert receipt["n"] == 24 and receipt["width_mm"] == 160 and receipt["budget_s"] == 210
        assert receipt["fit_channels"] == policy[f"{view}/{label}"]["fit_rows"]
        original_residual = max(row["original_vie_residual_max"] for row in receipt["prediction_metadata"])
        assert original_residual <= 1e-5
        arrays = read_npz(folder / "prediction.npz")
        assert np.array_equal(arrays["keys"], expected_design(raw))
        for path in sorted((cache / view / target / arm).glob("held_TP_*.npz")):
            check = read_npz(path)
            tone = int(path.stem.rsplit("_", 1)[-1])
            selection = arrays["keys"][(arrays["keys"][:, 0] == tone) & (arrays["keys"][:, 4] == 1)]
            assert np.array_equal(check["keys"], selection)
            seal = align_wave(arrays, selection).astype(np.complex128)
            delta = wave_scores(check["waveform"], seal)
            legal = (raw["keys"][:, 0] == tone) & (raw["keys"][:, 4] == 1)
            assert np.array_equal(selection, raw["keys"][legal])
            cross_backend.append({**keys, "frequency_MHz": tone, "channels": len(selection),
                                  "CPU_vs_T4_relative_l2": delta["relative_l2"],
                                  "CPU_vs_T4_absolute_rms": delta["complex_rms"],
                                  "CPU_original_VIE_max": float(check["original_residual"]),
                                  "CPU_measured_relative_l2": wave_scores(check["waveform"], raw[view][legal])["relative_l2"],
                                  "T4_measured_relative_l2": wave_scores(seal, raw[view][legal])["relative_l2"]})
        by_group = scores_by_group(arrays, raw, view, GROUPS[1:6])
        scores.extend({**keys, "forward_grid": 24, "waveform_origin": "sealed", **row} for row in by_group)
        material = read_material(folder)
        material_scores = geometry_scores(material, label, 160.)
        geometries.extend({**keys, **row} for row in material_scores)
        note = stopping(receipt, arm=arm)
        notes[f"{view}/{label}/{arm}"] = {"original_receipt": str((folder / "sealed_receipt.json").relative_to(root)),
                                         **note}
        training, training_rows = read_fit_cache(cache, raw, view, target, arm)
        scores.extend({**keys, "forward_grid": 24, "waveform_origin": "independent_CPU", **row} for row in training_rows)
        trained_rel = receipt["fit_receipt"]["final_training_rel_l2"]
        by_group_lookup = {row["group"]: row for row in by_group if row["frequency_MHz"] == "pooled"}
        volume = next(row for row in material_scores if row["axis"] == "volume" and
                      row["variant"] == "figure" and row["threshold_chi"] == .5)
        row = {**keys, "z_mm": receipt.get("center_z_mm", 0.), "nominal_fit_budget_s": receipt["budget_s"],
               "archived_training_rel_l2": trained_rel, "independent_training_rel_l2": None if training is None else training["relative_l2"],
               "train_tones_replayed": sum(r["frequency_MHz"] != "pooled" for r in training_rows),
               **{f"{g}_rel_l2": by_group_lookup[g]["relative_l2"] for g in GROUPS[1:6]},
               **{f"{g}_rms": by_group_lookup[g]["complex_rms"] for g in GROUPS[1:6]},
               "iou_volume": volume["iou"], "iou_grid_ceiling": volume["iou_ceiling"],
               "contrast_rel_l2": volume["contrast_rel_l2"], "inside_epsilon_rmse": volume["inside_epsilon_rmse"],
               "outside_epsilon_rms_over_air": volume["outside_epsilon_rms_over_air"], "epsilon_max": 1 + float(material.max()),
               "fit_elapsed_s": receipt["fit_s"], "total_elapsed_s": receipt["total_s"],
               "fit_mvp": cost(receipt["fit_mvp_ledger"])["mvp_total_active"], **cost(receipt["overall_mvp_ledger"]),
               "max_original_VIE_residual": original_residual, "stop": note["stop"],
               "optimiser_accepted": note["optimiser_accepted"],
               "CIE_I_stage_steps": "|".join(str(s) for s in note["CIE_I_stage_steps"]),
               "solver": receipt["state_solver"]}
        if not arm.startswith("pose_"):
            first_t4 = view == "iop_processed" and target == "target-01" and arm in ("dbim", "cie")
            row["historical_T4_session"] = "original" if first_t4 else "recovered"
        if training is not None:
            row["training_replay_delta"] = row["independent_training_rel_l2"] - trained_rel
        if view == "iop_processed" and arm in (*ARMS, "dbim_continuation"):
            fine_folder = root / "colab_t4/fresnel_verified_readout" / target / arm
            fine_receipt = read_json(fine_folder / "sealed_receipt.json")
            assert (fine_receipt["original_grid"], fine_receipt["forward_grid"], fine_receipt["calibration_id"]) == (
                24, 48, receipt["calibration_id"])
            fine = read_npz(fine_folder / "prediction.npz")
            fine_design = expected_design(raw)
            assert np.array_equal(fine["keys"], fine_design[np.isin(fine_design[:, 0], OUT) & (fine_design[:, 4] == 1)])
            fine_scores = scores_by_group(fine, raw, view, ("out_tp",))
            scores.extend({**keys, "forward_grid": 48, "waveform_origin": "sealed", **score} for score in fine_scores)
            coarse_on_fine_keys = align_wave(arrays, fine["keys"]).astype(np.complex128)
            grid_change = np.linalg.norm(fine["waveform"] - coarse_on_fine_keys)
            measured = raw[view][raw["group"] == "out_tp"]
            geometry48 = geometry_scores(expand_material(material), label, 160.)
            geometries.extend({**keys, **record} for record in geometry48)
            fine_residual = max(s["original_vie_residual_max"] for s in fine_receipt["prediction_metadata"])
            assert fine_residual <= 1e-5
            row.update(fine_out_tp_rel_l2=fine_scores[0]["relative_l2"], fine_out_tp_rms=fine_scores[0]["complex_rms"],
                       fine_seconds=fine_receipt["wall_seconds"], fine_max_original_VIE_residual=fine_residual,
                       fine_mvp=cost(fine_receipt["ledger"])["mvp_total_active"],
                       fine_change_relative_to_measured=float(grid_change / np.linalg.norm(measured)),
                       fine_change_relative_to_24_wave=float(grid_change / np.linalg.norm(coarse_on_fine_keys)))
        summary.append(row)

    heights = {}
    for label in ("Cylinder", "TwoSpheres", "TwoCubes", "CubeSpheres"):
        for view in VIEWS:
            height = mirror_height(raw_target(root, label), view, calibration[view])
            height["sweep_pair_rel"] = height["sweep_pair_rel"].tolist()
            heights[f"{label}/{view}"] = height
    nominal = []
    raw = raw_target(root, "Cylinder")
    for directory in sorted((cache / "iop_processed/target-02").glob("nominal_*")):
        for packet in sorted(directory.glob("*.npz")):
            record = read_npz(packet)
            f = int(packet.stem)
            assert float(record["original_residual"]) <= 1e-5
            truth = raw["iop_processed"][(raw["keys"][:, 0] == f) & (raw["group"] == "fit_pp")]
            assert np.array_equal(record["keys"], raw["keys"][(raw["keys"][:, 0] == f) & (raw["group"] == "fit_pp")])
            _, n, axis, pose = directory.name.split("_")
            nominal.append({"forward_grid_equivalent": int(n), "axis": axis, "pose": pose, "frequency_MHz": f,
                            "original_residual": float(record["original_residual"]), "wall_seconds": float(record["wall_seconds"]),
                            "mvp32": int(record["mvp32"]), "mvp64": int(record["mvp64"]),
                            "preconditioner_mvp64": int(record.get("preconditioner_mvp64", 0)),
                            **wave_scores(record["waveform"], truth)})
    complete = sum(row["independent_training_rel_l2"] is not None for row in summary)
    if args.require_complete_replays and (complete, len(nominal), len(cross_backend)) != (len(cases), 32, 2):
        raise RuntimeError(f"Expected {len(cases)} complete PP fits, 32 known-cylinder forward panels, and 2 held cross-backend checks. "
                           f"Found {complete}, {len(nominal)}, and {len(cross_backend)}.")
    write_csv(EVIDENCE / "d_fresnel_summary.csv", summary)
    write_csv(EVIDENCE / "d_fresnel_waves.csv", scores)
    write_csv(EVIDENCE / "d_fresnel_material.csv", geometries)
    write_csv(EVIDENCE / "d_fresnel_masks.csv", masks)
    save_keyed_masks(root)
    write_csv(EVIDENCE / "d_fresnel_nominal_forward.csv", nominal)
    write_csv(EVIDENCE / "d_fresnel_cpu_t4_holdout.csv", cross_backend)
    write_csv(EVIDENCE / "d_fresnel_standard.csv", standard_audit(root, calibration))
    json_dump(EVIDENCE / "d_fresnel_cylinder_height.json", heights)
    json_dump(EVIDENCE / "d_fresnel_provenance.json", {"cohort": "fresnel3d_iop2009_pp13_tp5_20261208",
              "original_archive": ".artifacts/port_maxwell_gpu_fresnel_20261207",
              "verified_packets": policy, "run_receipts": notes})
    write_english_tables(summary, nominal)
    if args.plots:
        from d_fresnel_figures import render
        render(root, summary, heights, nominal)
    print(f"{len(cases)} sealed 24³ runs, {sum('fine_seconds' in row for row in summary)} forward-only 48³ runs, "
          f"{complete} independently replayed 13-tone PP fits, "
          f"{len(nominal)} independent known-cylinder forward panels.")


if __name__ == "__main__":
    main()
