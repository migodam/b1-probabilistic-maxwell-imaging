"""Score sealed Fresnel materials and TP predictions against the official .exp rows."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT_AUDIT = HERE.parent / "port_maxwell_full_audit_remediation_20261211"
sys.path.insert(0, str(PARENT_AUDIT))

from d_fresnel_audit import (
    CACHE, FIT, OUT, TARGETS, align_wave, cached_fractions, json_dump, raw_target,
    read_fit_cache, read_json, read_material, read_npz, scores_by_group, volume_scores, write_csv,
)
from fresnel_geometry_score import FRAMES, THRESHOLD_CHI

ARCHIVE = ROOT / ".artifacts/port_maxwell_gpu_fresnel_20261207"
VIEW = "iop_processed"
RERUN_TARGETS = ("target-01", "target-03")
RERUN_METHODS = ("cie", "tsom", "cg")
ENDPOINTS = ("budget210", "terminal")
TIMING_METHODS = ("dbim_direct", "dbim_continuation")
HISTORIC_METHODS = {
    "cie": "cie", "chaumet": "cg", "dbim": "dbim_direct",
    "dbim_continuation": "dbim_continuation",
}
ORIGINAL_TOL = 1e-5
WIDTH_MM = 160
INVERSION_GRID = 24
BUDGET_S = 210


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evidence_path(path):
    path = path.resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def material_score(contrast, target):
    fractions = cached_fractions(target, INVERSION_GRID, WIDTH_MM, "figure")
    return volume_scores(contrast, fractions, FRAMES[target]["epsilon"],
                         (WIDTH_MM / INVERSION_GRID)**3, THRESHOLD_CHI)


def load_contrast(folder):
    material = read_npz(folder / "material.npz")["material"]
    require(material.shape == (2,) + (INVERSION_GRID,) * 3,
            f"Wrong material dimensions in {folder}")
    # The inverse polarizability map can round a bound outward by a few ulps.
    bound_roundoff = 8 * np.spacing(np.float32(7.))
    require(np.isrealobj(material) and np.isfinite(material).all()
            and 0 <= material[0].min() <= material[0].max() <= 7 + bound_roundoff
            and not np.any(material[1]), f"Unqualified real bounded material in {folder}")
    return material[0].astype(np.float64)


def official_scores(path, raw, group, *, exact_keys=True):
    pred = read_npz(path)
    require(set(pred) == {"keys", "waveform"}, f"Unexpected prediction packet fields in {path}")
    keys, values = pred["keys"], pred["waveform"]
    require(keys.ndim == 2 and keys.shape[1] == 5 and values.shape == (len(keys),)
            and np.iscomplexobj(values) and np.isfinite(values).all(), f"Invalid array in {path}")
    selected = raw["group"] == group
    if exact_keys:
        require(len(keys) == int(selected.sum()), f"Incorrect number of {group} rows in {path}")
    scores = scores_by_group(pred, raw, VIEW, (group,))
    used_keys = raw["keys"][selected]
    aligned = align_wave(pred, used_keys).astype(np.complex128)
    measured = raw[VIEW][selected].astype(np.complex128)
    for entry in scores:
        frequency = entry["frequency_MHz"]
        use = slice(None) if frequency == "pooled" else used_keys[:, 0] == frequency
        fit, wave = aligned[use], measured[use]
        norms = float(np.linalg.norm(fit)), float(np.linalg.norm(wave))
        entry["prediction_norm_over_measured"] = norms[0] / norms[1]
        entry["real_direction_cosine"] = (float(np.vdot(wave, fit).real) / (norms[0] * norms[1])
                                          if norms[0] else None)
    return scores, aligned


def residuals(metadata, expected_counts, context, *, allow_unscored=False):
    by_frequency = {}
    for detail in metadata:
        freq = int(detail["frequency_MHz"])
        require(freq in expected_counts and freq not in by_frequency, f"Unexpected tone at {context}: {freq}")
        count = int(detail["rows"])
        expected = expected_counts[freq]
        # Old 24³ archive receipts include additional legal unscored channels per tone.
        require(count == expected or (allow_unscored and count >= expected),
                f"Wrong number of certified rows at {context}/{freq}")
        value = float(detail["original_vie_residual_max"])
        require(0 <= value <= ORIGINAL_TOL, f"Original VIE residual exceeds {ORIGINAL_TOL:g} at {context}/{freq}")
        by_frequency[freq] = value
    require(by_frequency.keys() == expected_counts.keys(), f"Original-state receipts omit a tone at {context}")
    return by_frequency


def channel_counts(raw, group):
    f, counts = np.unique(raw["keys"][raw["group"] == group, 0], return_counts=True)
    return dict(zip(map(int, f), map(int, counts), strict=True))


def archive_score(root, cal_id, target, raw, old_method):
    label = TARGETS[target]
    colab = root / "colab_t4"
    folder = colab / "fresnel_verified_sealed" / VIEW / target / old_method
    fine = colab / "fresnel_verified_readout" / target / old_method
    receipt = read_json(folder / "sealed_receipt.json")
    fine_receipt = read_json(fine / "sealed_receipt.json")
    require((receipt["view"], receipt["target"], receipt["arm"], receipt["n"],
             receipt["width_mm"], receipt.get("center_z_mm", 0), receipt["calibration_id"],
             receipt["budget_s"]) == (VIEW, target, old_method, INVERSION_GRID, WIDTH_MM, 0, cal_id, BUDGET_S)
            and (fine_receipt["original_grid"], fine_receipt["forward_grid"], fine_receipt["calibration_id"])
            == (INVERSION_GRID, 48, cal_id), f"Archive contract differs for {label}/{old_method}")
    coarse_scores, coarse = official_scores(folder / "prediction.npz", raw, "out_tp", exact_keys=False)
    fine_scores, fine_wave = official_scores(fine / "prediction.npz", raw, "out_tp")
    required = channel_counts(raw, "out_tp")
    old_held = [row for row in receipt["prediction_metadata"] if row["frequency_MHz"] in OUT]
    coarse_residual = residuals(old_held, required, folder, allow_unscored=True)
    fine_residual = residuals(fine_receipt["prediction_metadata"], required, fine)
    fit = receipt["fit_receipt"]
    accepted = [row for row in fit.get("history", []) if row["event"] == "accepted"]
    coarse_fit = fit.get("coarse_frequency_prefix", {})
    coarse_steps = sum(item["event"] == "accepted" for item in coarse_fit.get("history", []))
    aux_snapshot = [row for row in fit.get("audit", []) if row["status"] == "accepted"]
    train_residual = accepted[-1]["original_vie_residual_max"] if accepted else None
    if train_residual is not None:
        require(0 <= train_residual <= ORIGINAL_TOL, f"Archive fit state failed at {folder}")
    replayed_fit, fit_waves = read_fit_cache(CACHE, raw, VIEW, target, old_method)
    if replayed_fit is not None:
        replayed_state = {row["frequency_MHz"]: row["replay_residual"] for row in fit_waves[1:]}
    else:
        replayed_state = {}
    # Fit times in the fine-stage history are relative to that stage. They omit
    # the outer setup, so keep them separate from both end-to-end fit clocks.
    source = "archive"
    method = HISTORIC_METHODS[old_method]
    endpoint = "archive210"
    identity = dict(source=source, target=label, target_id=target, method=method, endpoint=endpoint)
    shape = material_score(read_material(folder), label)
    metrics = np.linalg.norm(raw[VIEW][raw["group"] == "out_tp"])
    row = {**identity,
           "device": receipt["device"], "fit_wall_seconds": receipt["fit_s"],
           "fit_and_archive24_prediction_s": receipt["total_s"],
           "fine_prediction_s": fine_receipt["wall_seconds"],
           "budget_s": receipt["budget_s"], "step": aux_snapshot[-1]["step"] if aux_snapshot else len(accepted),
           "stage1_steps": coarse_steps if coarse_fit else None,
           "coarse_fit_s": coarse_fit.get("wall_seconds"),
           "last_accept_fine_stage_s": accepted[-1]["elapsed_s"] if accepted else None,
           "stop": fit["stop_reason"], "qualified": True,
           "training_pp24_rel_l2": fit["final_training_rel_l2"],
           "independent_training_pp24_rel_l2": None if replayed_fit is None else replayed_fit["relative_l2"],
           "tp24_rel_l2": coarse_scores[0]["relative_l2"],
           "tp48_rel_l2": fine_scores[0]["relative_l2"],
           "contrast_rel_l2": shape["contrast_rel_l2"], "volume_iou": shape["iou"],
           "iou_grid_ceiling": shape["iou_ceiling"],
           "training24_residual_max": train_residual,
           "independent_training_pp24_residual_max": max(replayed_state.values(), default=None),
           "tp24_residual_max": max(coarse_residual.values()),
           "tp48_residual_max": max(fine_residual.values()),
           "original_vie_max": max(train_residual or 0, *replayed_state.values(),
                                   *coarse_residual.values(), *fine_residual.values()),
           "grid_tp_change_rel_to_measured": float(np.linalg.norm(fine_wave - coarse) / metrics),
           "material_path": evidence_path(folder / "material.npz"),
           "seal_path": evidence_path(folder / "sealed_receipt.json")}
    waves = [{**identity, "grid": grid, **score}
             for grid, scores in ((24, coarse_scores), (48, fine_scores)) for score in scores]
    waves.extend({**identity, "grid": 24, **score} for score in fit_waves)
    state = [{**identity, "group": "out_tp", "grid": grid, "frequency_MHz": f,
              "original_vie_residual_max": value}
             for grid, table in ((24, coarse_residual), (48, fine_residual)) for f, value in table.items()]
    state.extend({**identity, "group": "fit_pp", "grid": 24, "frequency_MHz": f,
                  "original_vie_residual_max": value} for f, value in replayed_state.items())
    return row, waves, state


def check_replay_seal(folder, cal_id, target, method, endpoint):
    checkpoint = read_json(folder / "checkpoint.json")
    require((checkpoint["calibration_id"], checkpoint["n"], checkpoint["width_mm"],
             checkpoint["center_z_mm"], checkpoint["budget_s"], checkpoint["target"],
             checkpoint["method"], checkpoint["endpoint"])
            == (cal_id, INVERSION_GRID, WIDTH_MM, 0, BUDGET_S, target, method, endpoint),
            f"Replay does not match the frozen observation and geometry: {folder}")
    elapsed = checkpoint["elapsed_s"]
    require(math.isfinite(elapsed) and elapsed >= 0 and checkpoint["step"] >= 0,
            f"Invalid sealed timestamp or step in {folder}")
    if endpoint == "budget210":
        require(elapsed <= BUDGET_S, f"Candidate at {elapsed:.3f} s missed its 210 s budget: {folder}")
    audit = read_json(folder / "audit.json")
    require(audit["qualified"] and 0 <= audit["original_vie_max"] <= ORIGINAL_TOL,
            f"Cannot score unqualified state in {folder}: {audit.get('failure', audit)}")
    return checkpoint, audit


def replay_score(folder, cal_id, target, raw, method, endpoint):
    label = TARGETS[target]
    checkpoint, audit = check_replay_seal(folder, cal_id, target, method, endpoint)
    identity = dict(source="replay", target=label, target_id=target, method=method, endpoint=endpoint)
    groups = (("training24", 24, "fit_pp"), ("tp24", 24, "out_tp"), ("tp48", 48, "out_tp"))
    pools, predictions, all_state, all_waves = {}, {}, [], []
    state_maxima = {}
    for leaf, grid, group in groups:
        pair = (grid, group)
        required = channel_counts(raw, group)
        state = residuals(audit[leaf], required, f"{folder}/{leaf}")
        maximum = max(state.values())
        require(math.isclose(maximum, audit[f"{leaf}_residual_max"], rel_tol=1e-12, abs_tol=1e-15),
                f"State summary differs from per-tone residuals at {folder}/{leaf}")
        scores, predictions[pair] = official_scores(folder / f"{leaf}.npz", raw, group)
        pools[pair] = scores[0]
        state_maxima[f"{leaf}_residual_max"] = maximum
        all_waves.extend({**identity, "grid": grid, **score} for score in scores)
        all_state.extend({**identity, "group": group, "grid": grid, "frequency_MHz": f,
                          "original_vie_residual_max": value} for f, value in state.items())
    require(math.isclose(max(state_maxima.values()), audit["original_vie_max"], rel_tol=1e-12, abs_tol=1e-15),
            f"Combined state summary differs from per-tone residuals at {folder}")
    row = {**identity,
           "device": checkpoint["device"], "fit_wall_seconds": checkpoint["fit_wall_seconds"],
           "candidate_elapsed_s": checkpoint["elapsed_s"], "budget_s": BUDGET_S,
           "clock_point": checkpoint["clock_point"],
           "run_completed_by_210": checkpoint["fit_wall_seconds"] <= BUDGET_S,
           "selection": {"budget210": "latest_completed_by_budget", "stage1": "end_of_stage_one",
                         "terminal": "last_method_checkpoint"}[endpoint],
           "step": checkpoint["step"], "stage": checkpoint["stage"], "stage_step": checkpoint["stage_step"],
           "stop": checkpoint["run_stop"], "qualified": True,
           "audit_elapsed_s": audit["elapsed_s"], "original_vie_max": audit["original_vie_max"],
           **state_maxima, "training_pp24_rel_l2": pools[24, "fit_pp"]["relative_l2"],
           "material_path": evidence_path(folder / "material.npz"),
           "seal_path": evidence_path(folder / "checkpoint.json")}
    contrast = load_contrast(folder)
    shape = material_score(contrast, label)
    grid_delta = predictions[48, "out_tp"] - predictions[24, "out_tp"]
    row.update(tp24_rel_l2=pools[24, "out_tp"]["relative_l2"],
               tp48_rel_l2=pools[48, "out_tp"]["relative_l2"],
               contrast_rel_l2=shape["contrast_rel_l2"], volume_iou=shape["iou"],
               iou_grid_ceiling=shape["iou_ceiling"],
               peak_chi=float(contrast.max()), n_voxels_chi_ge_6p9=int(np.count_nonzero(contrast >= 6.9)),
               grid_tp_change_rel_to_measured=float(
                   np.linalg.norm(grid_delta) / np.linalg.norm(raw[VIEW][raw["group"] == "out_tp"])))
    return row, all_waves, all_state


def replay_entries(run_dir):
    cases = [(run_dir / target / method / end, target, method, end) for target in RERUN_TARGETS
             for method in RERUN_METHODS for end in ENDPOINTS]
    cases.extend((run_dir / target / method / "stage1", target, method, "stage1")
                 for target in RERUN_TARGETS for method in ("cie", "tsom"))
    required = ("material.npz", "checkpoint.json", "audit.json", "training24.npz", "tp24.npz", "tp48.npz")
    missing = [(folder, leaf) for folder, *_ in cases for leaf in required if not (folder / leaf).is_file()]
    if missing:
        folder, leaf = missing[0]
        raise FileNotFoundError(f"{len(missing)} files absent from the sealed benchmark. First missing: {folder / leaf}")
    return cases


def timing_replay(run_dir, cal_id, raw):
    target = "target-01"
    timing = []
    waves, state = [], []
    for method in TIMING_METHODS:
        run = run_dir / target / method
        folder = run / "budget210"
        fit = read_json(run / "fit.json")
        details = fit["fit"].get("continuation_prefix") or {}
        record, field, original = replay_score(folder, cal_id, target, raw[target], method, "budget210")
        require(float(fit["fit_wall_seconds"]) == record["fit_wall_seconds"] and fit["device"] == record["device"],
                f"DBIM replay fit and checkpoint clocks disagree at {run}")
        timing.append({
            **record, "source": "timing_check", "cpu": fit["cpu"], "runtime_init_s": fit["runtime_init_s"],
            "coarse_fit_s": details.get("wall_seconds"),
            "coarse_steps": (sum(item["event"] == "accepted" for item in details.get("history", []))
                             if details else None),
        })
        waves.extend({**row, "source": "timing_check"} for row in field)
        state.extend({**row, "source": "timing_check"} for row in original)
    return timing, waves, state


def historical_audit_clocks(root):
    rows = []
    for target in RERUN_TARGETS:
        path = root / "colab_t4/fresnel_verified_sealed" / VIEW / target / "cie/sealed_receipt.json"
        receipt = read_json(path)
        for event in receipt["fit_receipt"]["audit"]:
            rows.append(dict(target=TARGETS[target], device=receipt["device"], budget_s=receipt["budget_s"],
                             fit_wall_seconds=receipt["fit_s"], **event))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--runs", type=Path, default=HERE / "evidence/runs")
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--archive-only", action="store_true", help="Replay archived seals without reading new results.")
    args = parser.parse_args()
    cases = [] if args.archive_only else replay_entries(args.runs)
    root = args.archive.resolve()
    cal = read_json(root / "online_verified" / VIEW / "calibration.json")
    cal_id = cal["calibration_id"]
    raw = {key: raw_target(root, label) for key, label in TARGETS.items()}
    for key, packet in raw.items():
        fitting = read_npz(root / "online_verified" / VIEW / f"{key}_fit.npz")
        fit_mask = packet["group"] == "fit_pp"
        require(np.array_equal(fitting["keys"], packet["keys"][fit_mask])
                and np.array_equal(fitting["waveform"], packet[VIEW][fit_mask]),
                f"Frozen legal training differs from official PP for {key}")
        require(tuple(channel_counts(packet, "fit_pp")) == FIT
                and channel_counts(packet, "out_tp") == dict.fromkeys(OUT, 2187),
                f"Unexpected official Fresnel split for {key}")
    rows, waves, state, stage_rows = [], [], [], []
    for key in TARGETS:
        for arm in HISTORIC_METHODS:
            record, field, original = archive_score(root, cal_id, key, raw[key], arm)
            rows.append(record)
            waves.extend(field)
            state.extend(original)
    for folder, key, method, end in cases:
        record, field, original = replay_score(folder, cal_id, key, raw[key], method, end)
        if end == "stage1":
            stage_rows.append(record)
        else:
            rows.append(record)
        waves.extend(field)
        state.extend(original)
    timings = []
    if not args.archive_only:
        timings, timing_waves, timing_state = timing_replay(args.runs, cal_id, raw)
        waves.extend(timing_waves)
        state.extend(timing_state)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "scores.csv", rows)
    write_csv(args.out / "wave_scores.csv", waves)
    write_csv(args.out / "state_audits.csv", state)
    write_csv(args.out / "stage_audits.csv", stage_rows)
    write_csv(args.out / "dbim_timing.csv", timings)
    old_clocks = historical_audit_clocks(root)
    write_csv(args.out / "historical_cie_audit_clock.csv", old_clocks)
    json_dump(args.out / "scorecard.json",
              {"calibration_id": cal_id, "view": VIEW, "fit_MHz": list(FIT), "held_tp_MHz": list(OUT),
               "inversion_grid": INVERSION_GRID, "fine_forward_grid": 48,
               "width_mm": WIDTH_MM, "support_threshold_chi": THRESHOLD_CHI,
               "original_vie_tolerance": ORIGINAL_TOL, "scores": rows, "stage_audits": stage_rows,
               "dbim_timing": timings, "historical_cie_audit_clock": old_clocks,
               "archive_only": args.archive_only})
    print(f"Wrote {len(rows)} comparison rows, {len(waves)} wave scores, {len(state)} state checks "
          f"and {len(stage_rows)} stage snapshots in {args.out}")


if __name__ == "__main__":
    main()
