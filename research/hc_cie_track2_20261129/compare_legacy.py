"""Replay archived short and long Austria endpoints with the shared offline metrics."""
import csv
import json

from inputs_model import HERE, LEGACY
from score_study import label_metrics

import numpy as np


def main():
    exp = HERE/"inputs/HC_CIE_research_20261129/experiment"
    output = HERE/"results"
    metric = label_metrics(LEGACY)
    rows = []
    for N, folder in ((500,"results"),(1500,"long_results")):
        for arm, old in (("native","native_dual_sourcewise"),("soft","released_nosource_dual_global")):
            for name, path in (
                ("20261129_bundle", exp/folder/f"{LEGACY}__{old}__zero.npz"),
                ("track2", output/"runs"/f"{LEGACY}__{arm}__zero__{N}.npz"),
            ):
                with np.load(path,allow_pickle=False) as data:
                    record = json.loads(data["receipt"].item())
                    measures = metric.score(data["material"])
                idx = record.get("winner_checkpoint",record.get("best_checkpoint"))
                selected = record["trace"][idx]
                rows.append({"environment":name,"arm":arm,"steps_per_stage":N,"chosen_step":selected["step"],
                             "physical_relative_error":selected.get("physical_residual",selected.get("physical_relative_error")),
                             **measures})
    with (output/"legacy_replay_comparison.csv").open("w",newline="") as file:
        w = csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
