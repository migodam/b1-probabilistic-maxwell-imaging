"""Matched full-model continuation at the original and a finer fitting grid."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from acquisition import make_fixture
from blind_models import make_array
from invert_blind import Problem, TRAIN, load_packet


def refine(args):
    with np.load(args.initial, allow_pickle=False) as archive:
        case = str(archive["observation_id"])
        if str(archive["arm"]) != "full":
            raise ValueError("This matched diagnostic expects the sealed full model")
        material, variant = archive["material"], str(archive["chart"])
    packet = load_packet(args.data, case, "full", False)
    array = make_array(float(packet["gap"]), float(packet["loss"]), float(packet["reference"]))
    args.out.mkdir(parents=True, exist_ok=True)
    for grid in args.grids:
        path = args.out / f"{case}__n{grid}.npz"
        if path.exists():
            continue
        launch = perf_counter()
        fixtures = {block: make_fixture(grid, array, block, "pulse", fixed_tuner=bool(packet["fixed_tuner"]))
                    for block in TRAIN}
        problem = Problem(fixtures, packet, "full", variant)
        start = perf_counter()
        result, residual, reason, history, state = problem.fit(material, args.trials, args.seconds, launch)
        stop = perf_counter()
        temporary = path.with_suffix(".partial.npz")
        np.savez_compressed(temporary, observation_id=case, arm="full", n=grid, chart=variant, material=result,
                            training_rms_sigma=residual, setup_seconds=start-launch, fit_seconds=stop-start,
                            **{f"{block}_fit": value["wave"] for block, value in zip(TRAIN, state, strict=True)})
        path.with_suffix(".json").write_text(json.dumps(dict(grid=grid, reason=reason, history=history), indent=2)+"\n")
        temporary.replace(path)
        print(case, grid, residual, reason, stop-start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grids", nargs="+", type=int, default=[14, 20])
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=120.)
    refine(parser.parse_args())
