"""Merge non-overlapping online receipts and separately label supporting costs."""
import argparse
import json
from pathlib import Path
import platform

import matplotlib
import numpy
import scipy

OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(root, glob):
    return {p.relative_to(root).as_posix(): read(p) for p in sorted(root.glob(glob))}


def generate(out):
    single = read(out / "raw/cost_single.json")
    first = read(out / "raw/cost_single_initial.json")
    multi = read(out / "output/raw/cost_multiband.json")
    scoring = read(out / "results/cost_score.json")
    solo = read(out / "gate1_single/cost.json")
    gate1 = read(out / "gate1_single/scores.json")
    files = [out / "neon-01/receipt.json", out / "neon-02/receipt.json"]
    review = {
        f.parent.name: {k: v for k, v in read(f).items()
                        if k in ("verified_response", "reported_model", "recorded_tool_step_events",
                                 "tool_names_with_recorded_activity", "result_status",
                                 "process_returncode", "wall_seconds")}
        for f in files if f.is_file()
    }
    n_keys = ("wall_s", "cpu_s", "budget_s", "stop", "paid_count", "selected_wall_s", "counts")
    m_keys = ("stage1_and_beam_wall_s", "online_wall_s", "online_cpu_s", "total_wall_s", "limit_wall_s",
              "stop", "audit_count", "physical_band_solves_with_offline_render")
    fresnel = compact(out, "gate1_fresnel/predictions/*/*.json")
    band = {name: row for name, row in compact(out, "gate1_multiband/ld26_shell*__*.json").items()
            if "total_wall_s" in row}
    ledger = {
        "date_singapore": "2026-12-03",
        "host": {"cpu": "Apple M4", "arch": platform.machine(), "gpu": None, "threads_per_process": 1,
                 "python": platform.python_version(), "numpy": numpy.__version__,
                 "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "accounting": [
            "Wall = outer perf_counter windows; CPU = process_time; synthetic and real jobs can overlap.",
            "Gate 0 production sum counts archived single initial + recovery and final multiband replay plus final scoring.",
            "Gate 0 monotonic start-to-end orchestration time was not instrumented; the recorded task sum is not elapsed orchestration time.",
            "Five-band Gate 1 charges Stage 1 paid archive, not a second actual execution of that stage.",
            "Fresnel wall by arm includes load, setup, training and audit and may overlap other processes.",
            "External review and offline scoring are separate. Release packaging and GitHub deployment are excluded.",
        ],
        "gate0": {
            "target_compute_window_s": 600,
            "serial_sum_recorded_production_wall_s": (
                first["elapsed_s"] + single["elapsed_s"] + multi["all"]["wall_s"] + scoring["elapsed_s"]
            ),
            "first_single_blind_fit_and_empty_mask_replay": first,
            "single_formal": single,
            "five_band_formal": multi,
            "five_band_preinterface_replay_seconds_reported": 40.76,
            "scoring_and_beam_design": scoring,
            "recoverable_assembly_attempts": {
                "initial_scoring_failed_at_numpy_boolean_JSON_conversion": True,
                "initial_scoring_seconds": None,
                "missing_wall_windows": ["initial scoring failure", "independent read-only audits"],
            },
            "plots": read(out / "figures/cost.json"),
        },
        "gate1_single": {
            "final_run": solo,
            "initial_pilot": read(out / "gate1_single_initial/cost.json"),
            "arms": {f"{obs}__{m}": rec["cost"] for obs, arms in gate1.items()
                     for m, rec in arms.items()},
        },
        "gate1_five_band": {name: {k: rec[k] for k in m_keys if k in rec}
                            for name, rec in band.items()},
        "gate1_fresnel": {name: {k: rec[k] for k in n_keys if k in rec}
                          for name, rec in fresnel.items()},
        "neon_cli": review,
    }
    (out / "COST_LEDGER.json").write_text(
        json.dumps(ledger, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    generate(parser.parse_args().out.resolve())
