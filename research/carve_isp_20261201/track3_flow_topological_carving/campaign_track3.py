"""Run the frozen confirmation at matched in-process CPU budgets on this Mac."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from seal_track3 import file_digest, seal_online


HERE = Path(__file__).resolve().parent
LOGS = HERE / "dispatch"
RESULTS = HERE / "results"
SINGAPORE = ZoneInfo("Asia/Singapore")


def command(script, args, label, *, recover_manifest=None, completion_field="finished"):
    log = LOGS / f"{label}.log"
    with log.open("a", encoding="utf-8") as stream:
        print(datetime.now(SINGAPORE).isoformat(), label, flush=True, file=stream)
        result = subprocess.run([sys.executable, "-B", str(HERE/script), *map(str, args)],
                                stdout=stream, stderr=subprocess.STDOUT)
    print(label, "exit", result.returncode, flush=True)
    if result.returncode:
        if recover_manifest is None or not recover_manifest.is_file():
            raise RuntimeError(f"{label} exited without complete evidence; see {log}")
        manifest = json.loads(recover_manifest.read_text())
        if completion_field not in manifest:
            raise RuntimeError(f"{label} stopped before sealing; see {log}")
    return result.returncode


def run_panel(config, panel, workers):
    path = RESULTS / f"confirm_{panel}"
    metrics = RESULTS / f"confirm_score_{panel}"
    options = ["--phase", "main", "--panel", panel, "--out", path,
               "--workers", workers, "--methods", *config["methods"],
               "--mode", config["mode"], "--guard-io",
               "--epochs", config["epochs"], "--control-iterations", config["control_iterations"]]
    for name, value in config["budgets"].items():
        options += [f"--{name}", value]
    if not (path/"ONLINE_SEAL.json").is_file():
        command("run_track3.py", options, f"confirm_{panel}", recover_manifest=path/"RUN.json")
    receipt = seal_online(path)
    print(panel, len(receipt["artifact_sha256"]), "sealed artifacts", flush=True)
    if not (metrics/"OFFLINE_COST.json").is_file():
        command("score_track3.py", ["--run", path, "--out", metrics,
                                    "--workers", min(workers, 2)], f"confirm_score_{panel}")


def fresh_and_measured(config, freeze, workers):
    options = ["--freeze", freeze, "--workers", min(2, workers)]
    receipt = HERE / "inputs/fresh20/offline/ACQUISITION_AUDIT.json"
    initial = command("generate_fresh20.py", options, "fresh_acquisition",
                      recover_manifest=receipt, completion_field="completed")
    if initial:
        command("generate_fresh20.py", options, "fresh_acquisition_retry",
                recover_manifest=receipt, completion_field="completed")
    for panel in ("fresh", "austria", "fresnel"):
        run_panel(config, panel, workers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--lanes", nargs="+", choices=("fresh", "history", "large", "austria", "fresnel"),
                   default=("fresh", "history", "large"))
    p.add_argument("--small-workers", type=int, default=3)
    p.add_argument("--large-workers", type=int, default=2)
    p.add_argument("--fresh-workers", type=int, default=2)
    args = p.parse_args()
    config = json.loads(args.config.read_text())
    if config["freeze_sha256"] != file_digest(args.freeze):
        p.error("the confirmation freeze has changed")
    for member, expected in config["files"].items():
        if file_digest(HERE/member) != expected:
            p.error(f"the frozen implementation has changed: {member}")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    with ThreadPoolExecutor(max_workers=len(args.lanes)) as executor:
        submitted = []
        for lane in args.lanes:
            if lane == "fresh":
                task = executor.submit(fresh_and_measured, config, args.freeze, args.fresh_workers)
            else:
                workers = args.large_workers if lane == "large" else args.small_workers
                task = executor.submit(run_panel, config, lane, workers)
            submitted.append(task)
        for task in submitted:
            task.result()


if __name__ == "__main__":
    main()
