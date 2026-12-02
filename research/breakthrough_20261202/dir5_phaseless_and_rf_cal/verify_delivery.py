"""Assemble the independent physics and coverage receipts for the completed study."""
import csv
from pathlib import Path
import json

from common_dir5 import HERE, write_json


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def scores(path):
    with (HERE / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(valid, message):
    if not valid:
        raise ValueError(message)


def main():
    raw = read("measured/INDEPENDENT_INPUT_AUDIT.json")
    fresnel = read("measured/scores/INDEPENDENT_SCORE_RECEIPT.json")
    synthetic = read("synthetic_results/verification.json")
    radio = read("rf_results/verification.json")
    astra = read("review/ASTRA_DOUBLE_AUDIT.json")
    shunts = astra["independent_rf"]
    powers = astra["independent_power"]
    synth_cases = read("SYNTH_PREDICTION_SEAL.json")["predictions"]
    radio_cases = read("RF_PREDICTION_SEAL.json")["predictions"]
    measured_cases = scores("measured/scores/fresnel_all_scores.csv")
    require(len(synth_cases) == synthetic["independently_replayed"] == 374, "Expected the complete synthetic work")
    require(len(radio_cases) == radio["independent_predictions"] == 648, "Expected the complete RF work")
    require(fresnel["scored"] >= 132 and not fresnel["failures"], "Fresnel scores or optional calibration comparison missing")
    require(raw["acquired_native_rows"] == 82054 and raw["strict_no_measured_blank_or_object_phase_in_online_input"],
            "Fresnel source audit did not establish leakage isolation")
    require(synthetic["max_state_relative_residual"] < 1e-10 and synthetic["maximum_fit_relative_defect"] < 2e-10,
            "Synthetic independent original field replay exceeded tolerance")
    require(radio["max_forward_relative_defect"] < 1e-10 and radio["max_online_antenna_prediction_defect"] < 5e-8,
            "Radio original field replay exceeded tolerance")
    require(shunts["clean_state_pairs"] == 72 and shunts["max_z_rel"] < 1e-12, "Two-state noiseless audit exceeded tolerance")
    require(powers["views"] == 44 and powers["max_3_clean_rel"] < 1e-12 and powers["max_2_clean_rel"] < 1e-12,
            "Power phase lift audit exceeded tolerance")
    for case in synth_cases:
        require((HERE / case["path"]).is_file(), f"Synthetic prediction gone: {case['path']}")
        require(case["selected_cpu"] <= 12, f"Synthetic selection exceeded time: {case['path']}")
    for case in radio_cases:
        require((HERE / case["array"]).is_file(), f"RF prediction gone: {case['array']}")
    images = sorted(str(p.relative_to(HERE)) for p in (HERE / "figures").glob("*.png"))
    images += sorted(str(p.relative_to(HERE)) for p in (HERE / "measured/figures").glob("*.png"))
    require(len(images) >= 11, "Same-color plates or diagnostics missing")
    neon = read("neon-01/receipt.json")
    require(neon["verified_response"] and neon["workspace_matches"], "Isolation receipt missing for Neon")
    write_json(HERE / "INDEPENDENT_DOUBLE_PRECISION.json", dict(
        status="PASS",
        meaning="Coverage and numerical replay qualified. Scientific verdict is in SCIENTIFIC_DECISION_ZH.md.",
        arithmetic="float64 and complex128 on Apple M4 CPU",
        synthetic=synthetic,
        rf=radio,
        measured=dict(raw_original_rows=raw["acquired_native_rows"], original_object_frequency_count=raw["frequencies"],
                      completed_results=fresnel["scored"], scored_field_groups=len(measured_cases),
                      independent_dense_vie_solves=fresnel["independently_rebuilt_dense_solves"],
                      strict_no_measured_blank_or_object_phase=True),
        astra_max=dict(noiseless_rf_splits=shunts["clean_state_pairs"], max_rf_antenna_relative_defect=shunts["max_z_rel"],
                       reference_power_ports=powers["samples"],
                       three_power_clean_relative_defect=powers["max_3_clean_rel"],
                       two_power_clean_relative_defect=powers["max_2_clean_rel"],
                       no_xinan_compute=True),
        neon=dict(model=neon["reported_model"], checked_working_directory=True,
                  recorded_events=neon["recorded_tool_step_events"]),
        evidence=["review/ASTRA_DOUBLE_AUDIT.json", "review/ASTRA_CALIBRATION_AUDIT.json",
                  "5a_online/solver_double_verification.json", "measured/INDEPENDENT_INPUT_AUDIT.json",
                  "measured/scores/INDEPENDENT_SCORE_RECEIPT.json",
                  "measured/scores/FRESNEL_BLANK_REFERENCE_DIAGNOSTIC.json"],
        figures=images,
    ))
    print(f"PASS synthetic {len(synth_cases)}, Fresnel {fresnel['scored']}, RF {len(radio_cases)}, {len(images)} figures")


if __name__ == "__main__":
    main()
