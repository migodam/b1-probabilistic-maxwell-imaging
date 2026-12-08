"""Run the matched inverse and holdout stages in order, one worker at a time."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/".artifacts"/HERE.name
PREDICTIONS = OUT/"predictions"
SCORES = OUT/"scores"
TM = OUT/"backends/tm"


def stages():
    initial = ["--cases", "TEWB01", "pmwb3d_blind_00"]
    vector = ("run_vector_benchmark.py", "--phases")
    score = ("score_vector_cases.py", "--predictions", str(PREDICTIONS), "--out", str(SCORES))
    tm = ("--seconds", "20", "--iterations", "120", "--out", str(TM))
    return {
        "first_two_physics_fits": (*vector, "physics_and_backends", *initial),
        "first_two_holdouts": (*score, *initial),
        "physics_and_backend_fits": (*vector, "physics_and_backends"),
        "physics_and_backend_holdouts": score,
        "masked_tm_fits": ("backend_tm.py", "fit", *tm),
        "masked_tm_holdouts": ("backend_tm.py", "score", *tm, "--mechanisms"),
        "vector_current_diagnostics": ("backend_mechanisms.py", "--te-grid", "64", "--pec-grid", "14",
                                       "--out", str(OUT/"backends/current")),
        "calibration_core_fits": (*vector, "calibration_core"),
        "calibration_core_holdouts": score,
        "calibration_extension_fits": (*vector, "calibration_extensions"),
        "calibration_extension_holdouts": score,
        "export_master_table": ("export_tables.py",),
    }


def persist(path, records):
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(records, indent=2)+"\n")
    temp.replace(path)


def main():
    choices = stages()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="+", choices=tuple(choices))
    a = p.parse_args()
    log_dir = OUT/"run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    state = log_dir/"stage_status.json"
    prior = json.loads(state.read_text()) if state.exists() else {}
    environment = os.environ.copy()
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        environment[var] = "1"
    failed = []
    for name in a.only or choices:
        saved = prior.get(name, {})
        if saved.get("status") == "completed":
            print(f"{name} previously completed", flush=True)
            continue
        spec = choices[name]
        cmd = [sys.executable, "-B", "-X", "faulthandler", str(HERE/spec[0]), *spec[1:]]
        log = log_dir/f"{name}.log"
        with log.open("ab") as handle:
            job = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=ROOT, env=environment)
            clock = perf_counter()
            prior[name] = {"status":"running", "pid":job.pid, "argv":cmd, "log":str(log)}
            persist(state, prior)
            print(f"{name} started (PID {job.pid})", flush=True)
            result = job.wait()
        prior[name].update(status="completed" if result == 0 else "failed", exit_code=result,
                           elapsed_s=perf_counter()-clock)
        persist(state, prior)
        print(f"{name} {prior[name]['status']} in {prior[name]['elapsed_s']:.1f}s", flush=True)
        if result:
            failed.append(name)
            # A failed diagnostic must not withhold unrelated inversions.
            if name in ("first_two_physics_fits", "first_two_holdouts"):
                break
    if failed:
        raise SystemExit("Stages requiring attention: " + ", ".join(failed))


if __name__ == "__main__":
    main()
