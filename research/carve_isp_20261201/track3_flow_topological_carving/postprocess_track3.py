"""Produce the planned figures and statistics as frozen panels close."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep


HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"
PANELS = ("fresh", "austria", "history", "large", "fresnel")


def run(script, *arguments):
    subprocess.run([sys.executable, "-B", str(HERE/script), *map(str, arguments)], check=True)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def finish_panel(panel, run_path, scores):
    if panel in ("large", "fresh", "fresnel"):
        run("plot_confirmation_track3.py", "--panel", panel, "--run", run_path,
            "--scored", scores, "--out", HERE/"figures"/f"confirm_{panel}")
    if panel == "fresh":
        run("analyze_fresh_confirmation.py", "--run", run_path, "--scores", scores/"scores.csv",
            "--acquisition", HERE/"inputs/fresh20/offline/ACQUISITION_AUDIT.json",
            "--out", HERE/"verification/FRESH20_POSTSEAL_ANALYSIS.json")
        run("portable_references.py", "--out", HERE/"inputs/reference_bundle",
            "--include-fresh-after-seal", run_path/"RUN.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-pid", type=int, required=True)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["MPLCONFIGDIR"] = str(HERE/"verification/.mplconfig")
    remaining = set(PANELS)
    problems = {}
    while remaining:
        for panel in sorted(remaining):
            run_path, score_path = RESULTS/f"confirm_{panel}", RESULTS/f"confirm_score_{panel}"
            if not (run_path/"ONLINE_SEAL.json").is_file() or not (score_path/"OFFLINE_COST.json").is_file():
                continue
            try:
                finish_panel(panel, run_path, score_path)
            except (ValueError, subprocess.CalledProcessError) as error:
                problems[panel] = str(error)
                print(panel, "postprocess_error", error, flush=True)
            remaining.remove(panel)
            print("postprocess_closed", panel, flush=True)
        if remaining:
            if not alive(args.campaign_pid):
                raise RuntimeError(f"Campaign exited without sealed scores: {sorted(remaining)}")
            sleep(20)
    stats = RESULTS/"confirmation_tables"
    arguments = ["--target", "d_margin", "--target", "d_amplitude", "--split-cohort", "--out", stats]
    for panel in PANELS:
        arguments += ["--scores", f"{panel.capitalize()}={RESULTS/f'confirm_score_{panel}'/'scores.csv'}"]
    run("summarize_track3.py", *arguments)
    run("format_confirmation_track3.py", "--statistics", stats, "--out", stats/"MAIN_REPORT_TABLES.md")
    (RESULTS/"POSTPROCESS.json").write_text(json.dumps(dict(errors=problems), indent=2)+"\n")
    if problems:
        raise ValueError("At least one visual or diagnostic panel requires attention")


if __name__ == "__main__":
    main()
