"""Finish newly qualified cases without passing private files to their fitter."""

import argparse
from pathlib import Path
import subprocess
import sys

from invert_blind import ARMS


HERE = Path(__file__).resolve().parent


def call(program, *args):
    subprocess.run([sys.executable, str(HERE / program), *map(str, args)], check=True)


def advance(study, identifiers):
    qualified = study / "qualified"
    candidates = study / "predictions"
    scores = study / "scores"
    call("assemble_qualified.py", "--path", study / "blind_data", "--packets", qualified, "--seal")
    for legal in sorted((qualified / "legal").glob("*.npz")):
        case = legal.stem
        if identifiers and case not in identifiers:
            continue
        output = scores / case
        if not (output / "summary.json").exists():
            if not all((candidates / f"{case}__{arm}.npz").exists() for arm in ARMS):
                call("run_qualified.py", "--data", qualified, "--out", candidates, "--identifiers", case)
            call("score_blind.py", "--data", qualified, "--predictions", candidates, "--out", output,
                 "--identifiers", case, "--n", 24, 32)
        if not (output / "slices.png").exists():
            call("plot_evidence.py", "slices", output / f"{case}__fields.npz", output / "slices.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=HERE)
    parser.add_argument("--identifiers", nargs="+")
    args = parser.parse_args()
    advance(args.study.resolve(), args.identifiers)
