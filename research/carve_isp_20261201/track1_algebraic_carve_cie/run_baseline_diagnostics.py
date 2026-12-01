"""Paid development diagnostics for DBIM linear solves and the native SOM space."""

import argparse
from pathlib import Path

import torch

from baseline_adapter import Budget, run
from campaign_inputs import load_case
from part1_io import save_npz, write_json
from track_paths import PART1


DBIM_IDS = ("va1_dev_002__full10", "va1_dev_003__half10", "va1_dev_004__full10")
SOM_ID = "va1_dev_003__half10"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=8.)
    args = parser.parse_args()
    torch.set_num_threads(1)
    budget = Budget(per_stage=36, audit_stride=12, wall_limit_s=args.seconds)
    rows = []
    for index, observation in enumerate(DBIM_IDS):
        case = load_case(observation, bundle=PART1 / "inputs" / "development")
        cases = [(f"dbim_cg{cap}", "dbim", cap) for cap in ((2, 6) if index % 2 == 0 else (6, 2))]
        if observation == SOM_ID:
            cases += [("som_fft_tsom", "som", 2), ("som_native_full_dark", "som_native", 2)]
        for label, arm, cap in cases:
            material, receipt, arrays = run(case, arm, budget=budget, revision="development_ablation",
                                            dbim_cg_iterations=cap)
            stem = args.output / f"{observation}__{label}"
            if material is not None:
                arrays["material"] = material
            save_npz(stem.with_suffix(".npz"), **arrays)
            write_json(stem.with_suffix(".json"), receipt)
            summary = {key: receipt[key] for key in ("observation_id", "arm", "wall_s", "CPU_s",
                "train_res", "phi", "stop_reason", "updates", "best_step")}
            summary.update(label=label, n_audited=len(receipt["audits"]),
                           n_eligible=sum(row["qualified"] and row["within_wall_budget"]
                                          for row in receipt["audits"]),
                           dbim_tangent_rhs=receipt["counts"].get("dbim_tangent_RHS", 0),
                           dbim_adjoint_rhs=receipt["counts"].get("dbim_adjoint_RHS", 0))
            rows.append(summary)
            print(observation, label, summary["updates"], summary["train_res"], flush=True)
    write_json(args.output / "SUMMARY.json", dict(wall_limit_s=budget.wall_limit_s,
               scope="exposed_development_training_only", rows=rows))


if __name__ == "__main__":
    main()
