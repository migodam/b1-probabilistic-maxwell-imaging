"""Run the frozen mode-crowded Q=80 arm at 75 dB for the phase comparison."""

import argparse
import json
from pathlib import Path

import run_inverse as inverse
from threadpoolctl import threadpool_limits

from v7_scan import ARTIFACT, EVIDENCE, cases, tie_best, write_json

MANIFEST = EVIDENCE / "mid_q_phase_control.json"
RUN = ARTIFACT / "phase_control"


def nominate(path):
    """Use the empty fixture scores alone to reconstruct the frozen nomination."""
    parts = ARTIFACT / "scan_parts"
    pool = []
    for key, _, aspect, _, q in cases():
        if aspect != "crowded" or not 30 <= q <= 150:
            continue
        result = json.loads((parts / f"{key}.json").read_text())
        overlap = result["modal"]["overlap_lorentz_local"]
        if 1 <= overlap <= 3:
            best = next(row for row in result["details"] if row["load_design"] == "optimized")
            pool.append((best, result["designs"][best["id"]]))
    row, design = tie_best(pool, key=lambda entry: entry[0]["id"],
                           score=lambda entry: entry[0]["phi_sum_70_80"])
    document = {
        "role": "75 dB phase-only matched physical control",
        "rule": "Among the closed crowded designs with 30<=Q<=150 and 1<=bare Lorentz overlap<=3 select maximum empty Phi70+Phi80, ties by id. This control is separate from the two 70/80 imaging candidates.",
        "phase_doses": [0, 1, -1, 2, -2],
        "target_scores_used": False,
        "modal_overlap_lorentz_bare": row["overlap_lorentz_local"],
        "scan_grid_q": row["q_control"],
        "design": design,
    }
    if path.is_file() and json.loads(path.read_text()) != document:
        raise ValueError("Recomputed selection differs from the frozen phase control")
    write_json(path, document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("nominate", "acquire", "fit", "score", "all"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--work", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "nominate":
        nominate(args.manifest)
        return
    document = json.loads(args.manifest.read_text())
    if document["target_scores_used"]:
        raise ValueError("Phase control must be selected only from empty-fixture information")
    args.work.mkdir(parents=True, exist_ok=True)
    frozen_file = args.work / "selection_frozen.json"
    if frozen_file.is_file() and json.loads(frozen_file.read_text()) != document:
        raise ValueError("Phase-control selection changed after acquisition")
    if not frozen_file.is_file():
        write_json(frozen_file, document)
    inverse.CASES = tuple((75, phase) for phase in document["phase_doses"])
    designs = [document["design"]]
    with threadpool_limits(limits=1):
        if args.stage in ("acquire", "all"):
            inverse.acquire(args.work, designs)
        if args.stage in ("fit", "all"):
            inverse.fit(args.work, designs, args.workers)
        if args.stage in ("score", "all"):
            exports = args.work / "exports"
            inverse.score(args.work, designs, exports)
            for source, target in (
                ("phase_robustness_comparison.csv", "mid_q_phase_control.csv"),
                ("reconstruction_maps.npz", "mid_q_phase_maps.npz"),
                ("inverse_execution.json", "mid_q_phase_execution.json"),
            ):
                (EVIDENCE / target).write_bytes((exports / source).read_bytes())


if __name__ == "__main__":
    main()
