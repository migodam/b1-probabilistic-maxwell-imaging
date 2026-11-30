"""Paired 32-specimen development comparison with the learning residual disabled."""
from collections import defaultdict
from pathlib import Path
from sys import path
from time import perf_counter

import numpy as np
import torch

path.insert(0, str(Path(__file__).resolve().parents[1]))
from develop_policy import COUNT, OFFSET, error
from eval_inputs import dump_json
from implicit_maxwell import predict_all
from split_step import preconditioned_current_step, shared_born_initializer, split_current_step
from train_current import training_problem
from train_data import SyntheticDataset, collate_samples
from vl_current import CurrentNet


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    folder = Path(__file__).resolve().parent
    data = SyntheticDataset(folder / "policy_data", "validation", COUNT, views=1, offset=OFFSET)
    start = perf_counter()
    outcomes = defaultdict(list)
    with torch.no_grad():
        for i in range(len(data)):
            sample = data[i]
            options = (("current_line", None, None), ("visible_dark_lines", split_current_step, None),
                       ("receiver_normal_precondition", preconditioned_current_step, None),
                       ("shared_born_initial", None, shared_born_initializer))
            for name, op, init in options:
                p, target = training_problem(collate_samples([sample]), "cpu")
                ticks = perf_counter()
                simulation = CurrentNet("unrolled_physics")(p, trace=True, step_operator=op, initializer=init)
                m = simulation["material"]
                fields, proof = predict_all(m, target["B"], target["S"], p.lossless)
                m = m.cpu().numpy().reshape(sample["chi"].shape)
                truth = sample["chi"]
                diff = m - truth
                pred = fields[0].cpu().numpy()
                row = dict(material_id=OFFSET+i, grid=int(m.shape[0]),
                           rel_l2=float(np.linalg.norm(diff)/np.linalg.norm(truth)),
                           bg_l2=float(np.linalg.norm(diff[truth<=.02])/np.linalg.norm(truth)),
                           held_source=error(pred,target["Y_target"][0].numpy(),sample["held_source_mask"]),
                           held_receiver=error(pred,target["Y_target"][0].numpy(),sample["held_receiver_mask"]),
                           elapsed_s=perf_counter()-ticks, max_original_residual=float(proof.max()),
                           fft=sum(v for k,v in p.counts.items() if k.endswith("_2D_transforms")),
                           trace=simulation["history"][-1][0].tolist())
                outcomes[name].append(row)
    measures = ("rel_l2", "bg_l2", "held_source", "held_receiver", "elapsed_s", "fft")
    summary = {k: {v: float(np.mean([line[v] for line in tab])) for v in measures}
               for k, tab in outcomes.items()}
    a = summary["current_line"]
    passed = {
        k: b["rel_l2"] <= a["rel_l2"]-.05 and b["held_source"] <= a["held_source"]*.95
        and b["held_receiver"] <= a["held_receiver"]*.95
        for k, b in summary.items() if k != "current_line"
    }
    dump_json(folder / "physical_step_comparison.json", dict(
        measures=summary, qualify=passed, rows=outcomes,
        rule="Mean rel_l2 reduction >=.05 and both heldout reductions >=5% to consider retraining",
        count=COUNT, elapsed_s=perf_counter()-start))
    print(summary, passed)


if __name__ == "__main__":
    main()
