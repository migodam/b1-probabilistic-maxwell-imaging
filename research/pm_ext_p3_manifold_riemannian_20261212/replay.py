"""Offline scoring from saved arrays. Run in a clean copy since the CSV and figure
outputs in this directory are regenerated. Use --figures to include vector plots.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def run(script, *args, **extra):
    env = os.environ.copy()
    env.update(extra)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, "-B", HERE / script, *args],
                   check=True, env=env, cwd=ROOT)


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--figures", action="store_true")
    opts = command.parse_args()
    run("check_geometry.py")
    run("mechanism.py", "--score-only")
    run("score_imaging.py")
    run("calibration/check_rf.py")
    run("calibration/score_rf.py")
    run("calibration/long_array.py", "--score-only")
    run("replay_rf.py")
    run("calibration/readout_flags.py")
    for mode in ("short", "long", "schur"):
        run("joint.py", "evaluate", P3_JOINT=mode)
    if opts.figures:
        run("draw.py")
        run("calibration/figures_rf.py")
        run("atlas.py")
    print("Replayed the saved material, held ports and calibration arrays.", flush=True)
