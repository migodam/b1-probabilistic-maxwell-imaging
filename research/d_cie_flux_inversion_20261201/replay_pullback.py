"""Replay finite-precision sensitivity using the same fitted data and P-space."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from invert_online import ROOT, JointSolver, run, text_json, WALL


CASES = ("dfi26-016__full__n10", "dfi26-016__full__n20")


def replay(case, inputs, results, scratch):
    fit = inputs / f"{case}.npz"
    arm = "d_pullback_soft"
    explicit = run(fit, arm, "constant", scratch / "explicit", WALL)
    original = JointSolver.residual

    def canonical(self, chi, beta, P, E):
        if self.method == arm:
            return (beta / (1 + beta * chi)) * (P - chi * E)
        return original(self, chi, beta, P, E)

    try:
        JointSolver.residual = canonical
        canonical_run = run(fit, arm, "constant", scratch / "canonical", WALL)
    finally:
        JointSolver.residual = original
    archive = case + "/{}/constant/snapshots.npz"
    with np.load(results / archive.format("e_cie1_soft")) as e,             np.load(results / archive.format(arm)) as d,             np.load(scratch / "explicit" / archive.format(arm)) as x,             np.load(scratch / "canonical" / archive.format(arm)) as c:
        if not all(np.array_equal(e["step"], z["step"]) for z in (d, x, c)):
            raise ValueError(f"Wall cutoff interrupted the common replay of {case}")
        row = dict(
            obs_id=case,
            steps=e["step"].tolist(),
            explicit_original_trajectory_max_abs_chi=np.max(abs(d["chi"] - e["chi"]), axis=(1, 2)).tolist(),
            explicit_repeat_max_abs_chi=float(np.max(abs(d["chi"] - x["chi"]))),
            canonical_vs_e_max_abs_chi=float(np.max(abs(c["chi"] - e["chi"]))),
            canonical_vs_e_max_abs_fit=float(np.max(abs(c["pred_fit"] - e["pred_fit"]))),
            explicit_runtime=explicit["end_to_end_wall"],
            canonical_runtime=canonical_run["end_to_end_wall"],
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", type=Path, default=ROOT / "data" / "train")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "online")
    parser.add_argument("--receipt", type=Path, default=ROOT / "results" / "pullback_replay.json")
    ns = parser.parse_args()
    with TemporaryDirectory(prefix=".pullback-replay-", dir=ns.receipt.parent) as scratch:
        rows = [replay(case, ns.fit_dir, ns.results, Path(scratch)) for case in CASES]
    text_json(ns.receipt, dict(replays=rows, methods="difference only in evaluating the algebraically equal state residual"))
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
