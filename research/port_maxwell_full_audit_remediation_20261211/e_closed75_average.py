"""Paired five-anchor averaging on immutable 75 dB cavity captures."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STORE = ROOT / ".artifacts" / HERE.name
OUT = STORE / "closed75"
ARCHIVE = ROOT / ".artifacts/port_maxwell_highq_parasitic_20261209/bridge_closed_modal_p4_k20_s75_r2_l1"
PARENT_ARCHIVE = ARCHIVE
CANONICAL = False
PREFIX = "e_closed75"
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

sys.path[:0] = [str(ROOT / "research/port_maxwell_highq_parasitic_20261209"),
                str(ARCHIVE.parent / "bridge_deps")]
import bridge
from design import BLANK_DWELL
from window import make_model


@dataclass(frozen=True)
class Case:
    name: str
    averaging: float = 1
    nfev: int = 45
    exact_switch: bool = True
    fixed_time: bool = False
    shared_seed: int | None = None
    oracle: bool = False


def cases():
    yield Case("known_feed")
    yield Case("known_feed_200", nfev=200)
    for count in (1, 4, 16, np.inf):
        yield Case(f"paired_{count}", count)
        if not CANONICAL or count in (1, 16):
            yield Case(f"paired_{count}_200", count, 200)
    yield Case("fixed12_4", 4, fixed_time=True)
    if not CANONICAL:
        yield Case("fixed12_4_200", 4, nfev=200, fixed_time=True)
    yield Case("known_feed_switch_error", exact_switch=False, oracle=True)
    for count in (1, 4, 16, np.inf):
        yield Case(f"switch_error_{count}", count, exact_switch=False)
    seed_count = 2 if CANONICAL else 4
    for seed in range(261211410, 261211410 + seed_count):
        for count in (1, 4, 16):
            yield Case(f"shared_{seed}_{count}", count, shared_seed=seed)


def timing(contract, averaging, fixed_time):
    reference = contract["timing"]
    added = (averaging - 1) * 5 * contract["n_active"] * BLANK_DWELL
    integration = reference["target_integration_s"] - (added if fixed_time else 0)
    attainable = integration > 0 and np.isfinite(averaging)
    return dict(
        averaging=averaging if np.isfinite(averaging) else "noise_free_limit",
        feasible=bool(attainable),
        blank_seconds=reference["blank_s"] + added if np.isfinite(averaging) else None,
        target_integration_seconds=integration,
        acquisition_seconds=(reference["time_s"] + (0 if fixed_time else added)) if attainable else None,
        target_sigma_real=(reference["thermal_sigma"] * np.sqrt(reference["target_integration_s"] / integration)
                           if integration > 0 else None),
        calibration_sigma_real=reference["blank_sigma"] / np.sqrt(averaging),
        additional_blank_seconds=added if np.isfinite(averaging) else None,
    )


def packet_path(case):
    return OUT / "fit_packets" / f"{case.name}.npz"


def fit_path(case, index):
    return OUT / "protected_endpoints" / f"{case.name}_{index:02d}.npz"


def read_contract():
    contract = json.loads((ARCHIVE / "bridge_contract.json").read_text())
    expected = ("closed_modal", 75, 4, 20, 2.0, 1.0, False)
    observed = tuple(contract[key] for key in ("geometry", "snr_db", "n_active", "k", "ron_ohm", "loss_db", "model_matched"))
    if expected != observed or len(contract["observation_ids"]) != 6:
        raise ValueError(f"Unexpected parent design: {observed}")
    return contract


def configure_canonical(enabled):
    global ARCHIVE, OUT, PREFIX, CANONICAL
    CANONICAL = enabled
    if enabled:
        OUT = STORE / "closed75_phasor"
        ARCHIVE = OUT / "canonical_instrument"
        PREFIX = "e_closed75_phasor"


def canonical_capture():
    """Use e^{-iwt} for the Maxwell solution, hidden loads and RF board."""
    parent = json.loads((PARENT_ARCHIVE / "bridge_contract.json").read_text())
    original = bridge._hardware

    def consistent_hardware(*args):
        return tuple(array.conj() for array in original(*args))

    bridge._hardware = consistent_hardware
    try:
        bridge.prepare_window(bridge._source_path(parent), parent["source_condition"], ARCHIVE, seed=parent["seed"])
    finally:
        bridge._hardware = original
    path = ARCHIVE / "bridge_contract.json"
    current = json.loads(path.read_text())
    current["observation_ids"] = [name + "__canonical_minus_phasor" for name in parent["observation_ids"]]
    current["phasors"] = "e^-iwt; board and upstream S conjugated prior to composition"
    current["paired_parent_observation_ids"] = parent["observation_ids"]
    bridge._write_json(path, current)
    original_legal = bridge._read_npz(PARENT_ARCHIVE / "bridge_legal.npz")
    corrected_legal = bridge._read_npz(ARCHIVE / "bridge_legal.npz")
    np.testing.assert_array_equal(original_legal["off_board_y"].conj(), corrected_legal["off_board_y"])
    np.testing.assert_array_equal(original_legal["gamma_characterized"], corrected_legal["gamma_characterized"])
    mismatched_capture_difference = bridge.rms(bridge.upper(original_legal["target_raw"] - corrected_legal["target_raw"]))
    bridge._write_json(OUT / "phasor_change.json", {"raw_wave_rms_change": mismatched_capture_difference,
                       "sigma_complex": float(np.sqrt(2) * corrected_legal["target_sigma_real"]),
                       "same_nominal_switch_errors": True, "same_noise_directions": True})


def prepare():
    if CANONICAL and not (ARCHIVE / "bridge_contract.json").exists():
        canonical_capture()
    contract = read_contract()
    legal = bridge._read_npz(ARCHIVE / "bridge_legal.npz")
    with np.load(ARCHIVE / "bridge_sealed.npz", allow_pickle=False) as parent:
        capture = {key: parent[key] for key in (
            "empty_standard_clean", "standard_thermal_direction", "target_clean", "target_thermal_direction",
            "gamma_true", "feed_live",
        )}
    for measurement, coefficient, nominal, direction in (
        ("target_raw", "target_sigma_real", "target_clean", "target_thermal_direction"),
        ("empty_standard_raw", "calibration_sigma_real", "empty_standard_clean", "standard_thermal_direction"),
    ):
        np.testing.assert_array_equal(legal[measurement], capture[nominal] + legal[coefficient] * capture[direction])
    # All six original empty observations use the same physical standards.
    expected_standard_shape = legal["empty_standard_raw"].shape[1:]
    if capture["empty_standard_clean"].shape != expected_standard_shape:
        raise ValueError("The archived cold standards must be a single array shared by the six targets")
    (OUT / "fit_packets").mkdir(parents=True, exist_ok=True)
    bridge.save_npz(OUT / "known_feed.npz", {"feed_live": capture["feed_live"]})
    for case in cases():
        clock = timing(contract, case.averaging, case.fixed_time)
        direction = capture["standard_thermal_direction"]
        if case.shared_seed is not None:
            draw = bridge.wave_noise(np.random.default_rng(case.shared_seed), len(bridge.STATES), contract["n_active"])
            direction = np.broadcast_to(draw, direction.shape)
        # A Gaussian average with independent equal dwell sub-shots has this exact distribution.
        sigma = clock["calibration_sigma_real"]
        standards = capture["empty_standard_clean"] + sigma * direction
        # The covariance of the noiseless limit uses a common positive reference scale for GLS.
        # It rescales all residuals equally without singular covariance.
        if sigma == 0:
            sigma = float(legal["calibration_sigma_real"]) / 16.0
        waves = capture["target_clean"] + clock["target_sigma_real"] * capture["target_thermal_direction"]
        if not case.fixed_time:
            np.testing.assert_array_equal(waves, legal["target_raw"])
        packet = dict(legal, empty_standard_raw=standards, calibration_sigma_real=np.asarray(sigma),
                      target_raw=waves, target_sigma_real=np.asarray(clock["target_sigma_real"]))
        if case.exact_switch:
            packet["gamma_characterized"] = capture["gamma_true"]
        bridge.save_npz(packet_path(case), packet)
    bridge._write_json(OUT / "contract.json", contract)
    print(f"Prepared {len(list(cases()))} fit packets", flush=True)


STATE = {}


def initialize(canonical=False):
    configure_canonical(canonical)
    STATE["threads"] = threadpool_limits(limits=1)
    contract = read_contract()
    model = make_model(contract["geometry"], geometry_config=contract["geometry_config"])
    packet = bridge._read_npz(packet_path(Case("paired_1")))
    STATE["model"] = bridge.EmptyCalibratedModel(model, packet["z_empty_fine"] - packet["z_empty_coarse"])


def fit_one(case, index):
    packet = bridge._read_npz(packet_path(case))
    known = case.oracle or case.name.startswith("known_feed")
    arm = "oracle_characterized_gamma" if known else "native_5plus1"
    hardware = bridge._read_npz(OUT / "known_feed.npz") if known else None
    result = bridge.fit_arm(STATE["model"], packet, index, arm, sealed=hardware, max_nfev=case.nfev)
    arrays = {key: result.pop(key) for key in ("x", "S", "prediction", "log_d")}
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ArithmeticError(f"Nonfinite solve endpoint: {case}, object {index}")
    arrays["receipt"] = json.dumps(bridge._py_value(result), allow_nan=False)
    bridge.save_npz(fit_path(case, index), arrays)
    return case.name, index, result["seconds"], result["nfev"], result["in_budget"]


def fit(workers):
    (OUT / "protected_endpoints").mkdir(parents=True, exist_ok=True)
    jobs = [(case, index) for case in cases() for index in range(6) if not fit_path(case, index).exists()]
    rng = np.random.default_rng(6121105)
    print(f"{len(jobs)} endpoints pending", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(CANONICAL,)) as pool:
        running = [pool.submit(fit_one, *jobs[i]) for i in rng.permutation(len(jobs))]
        for completed, future in enumerate(as_completed(running), 1):
            print(completed, *future.result(), flush=True)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def score():
    contract = read_contract()
    initialize(CANONICAL)
    parent = bridge._read_npz(ARCHIVE / "bridge_sealed.npz")
    independent = bridge._read_npz(bridge._source_path(contract) / "sealed.npz")
    scorer = bridge._HoldoutScorer(contract, independent)
    rows, bills = [], []
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    for case in cases():
        packet = bridge._read_npz(packet_path(case))
        clock = timing(contract, case.averaging, case.fixed_time)
        known = case.oracle or case.name.startswith("known_feed")
        arm = "oracle_characterized_gamma" if known else "native_5plus1"
        for index, observation in enumerate(contract["observation_ids"]):
            endpoint = bridge._read_npz(fit_path(case, index))
            receipt = json.loads(endpoint["receipt"].item())
            timings = {key: receipt[key] for key in (
                "seconds", "process_cpu_seconds", "calibration_seconds", "nfev", "in_budget", "stop",
                "budget_overrun", "prefix_fallback", "full_wave_material_tangent_calls",
            )}
            obj = dict(case=case.name, parent_observation_id=observation, object_id=str(packet["objects"][index]),
                       exact_switch=case.exact_switch, shared_seed=case.shared_seed, max_nfev=case.nfev,
                       known_feed=known, fixed_time=case.fixed_time, **clock, **timings)
            obj["fit_sigma_real"] = float(receipt["fit_sigma_real"])
            obj["holdout_sigma_complex"] = np.sqrt(2) * bridge.HOLDOUT_SIGMA
            # Retain timeouts as outcomes. Do not take a score from an inadmissible endpoint.
            if not receipt["in_budget"]:
                rows.append(dict(obj, score_status="no_in_budget_endpoint"))
                continue
            truth = independent["truth"][index]
            estimate = endpoint["x"].reshape(truth.shape)
            h1, h2 = scorer.predict(estimate)
            holdout = {**bridge.holdout_metrics("h1", h1, independent, index),
                       **bridge.holdout_metrics("h2", h2, independent, index, triangle=True)}
            for channel in ("h1", "h2"):
                for kind in ("noisy", "clean"):
                    metric = f"{channel}_{kind}_rms"
                    holdout[f"{metric}_over_sigma"] = holdout[metric] / obj["holdout_sigma_complex"]
            row = dict(obj, score_status="scored", **bridge.material_metrics(estimate, truth, bridge._cell_volume(packet)),
                       **holdout, **bridge._receipt_metrics(packet, parent, index, arm, endpoint))
            bridge.save_npz(OUT / "scores" / fit_path(case, index).name, {"h1": h1, "h2": h2})
            rows.append(row)
    for count in (1, 4, 16):
        for targets in (1, 6, 20):
            clock = timing(contract, count, False)
            total = clock["blank_seconds"] + targets * (contract["timing"]["time_s"] - contract["timing"]["blank_s"])
            bills.append(dict(averaging=count, targets_in_unchanged_rf_block=targets, **{
                key: value for key, value in clock.items() if key != "averaging"
            }, block_total_seconds=total, amortized_seconds_per_target=total / targets))
        bills.append(dict(averaging=count, targets_in_unchanged_rf_block=1, fixed_budget_s=12,
                          **{key: value for key, value in timing(contract, count, True).items() if key != "averaging"}))
    write_csv(HERE / f"evidence/{PREFIX}_endpoints.csv", rows)
    if not CANONICAL:
        write_csv(HERE / "evidence/e_closed75_time_budget.csv", bills)
    # As much precision as the underlying computations retains convenient independent replay.
    summaries = []
    reference = [row for row in rows if row["case"] == "paired_1"]
    for case in cases():
        all_rows = [row for row in rows if row["case"] == case.name]
        group = [row for row in all_rows if row["score_status"] == "scored"]
        differences = [row["rel_l2"] - next(old["rel_l2"] for old in reference if old["object_id"] == row["object_id"])
                       for row in group if all(old["score_status"] == "scored" for old in reference if old["object_id"] == row["object_id"])]
        summary = dict(case=case.name, intended=len(all_rows), scored=len(group),
                       better_than_paired_1=sum(value < 0 for value in differences),
                       l2_under_0p42=sum(row["rel_l2"] < .42 for row in group),
                       objective_evaluation_caps=sum(row["nfev"] >= case.nfev for row in group))
        for key in ("rel_l2", "iou", "h1_noisy_rms_over_sigma", "h2_noisy_rms_over_sigma",
                    "instrument_mismatch_at_fine_truth_over_sigma_complex", "calibration_fit_raw_rms", "seconds"):
            values = [row[key] for row in group if row[key] is not None]
            if values:
                low, middle, high = np.percentile(values, [25., 50., 75.])
                summary.update({key + "_median": middle, key + "_q25": low, key + "_q75": high})
        summaries.append(summary)
    write_csv(HERE / f"evidence/{PREFIX}_summary.csv", summaries)
    print(f"Scored {sum(row['score_status'] == 'scored' for row in rows)}/{len(rows)} endpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "score", "all"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--phasor-consistent", action="store_true", help="Rebuild the capture in the common e^-iwt convention")
    args = parser.parse_args()
    configure_canonical(args.phasor_consistent)
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage in ("fit", "all"):
        fit(args.workers)
    if args.stage in ("score", "all"):
        score()
