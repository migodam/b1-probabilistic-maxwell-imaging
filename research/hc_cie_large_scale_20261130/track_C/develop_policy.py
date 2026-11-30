"""Freeze optional scalar refinement on independent procedural development objects."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from eval_inputs import dump_json
from campaign_inputs import _make_case
from cpu_reference import score_material
from infer_current import run_current_timed
from train_data import SyntheticDataset, prepare, true_forward

ARMS = ("iclm_vl", "vl_som_net")
POLICIES = ("direct", "scale")
OFFSET = 8100
COUNT = 32


def error(y, target, mask):
    return float(np.linalg.norm((y-target)[mask]) / np.linalg.norm(target[mask]))


def policy_study(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = SyntheticDataset(args.data, "validation", COUNT, views=1, offset=OFFSET)
    started = perf_counter()
    rows = []
    for index in range(COUNT):
        x = data[index]
        chi = x["chi"].reshape(-1)
        key = "independent_dev_" + str(OFFSET + index)
        case = _make_case(key, key, "track_c_development", "track_c_development",
                          x["B_input"], x["S_input"], x["Y_input"], x["centers"],
                          x["chi"].shape, x["radius"], x["k0"], mask=x["mask_input"],
                          kernel=x["kernel"])
        print(key, case.shape, x["meta"]["receiver_pattern"], flush=True)
        for arm in ARMS:
            predictions = {}
            for policy in POLICIES:
                output = run_current_timed(case, arm, args.weights, device=args.device, policy=policy)
                material = output["material"]
                earlier = next((v for v in predictions.values() if np.array_equal(v[0], material)), None)
                if earlier is not None:
                    prediction, proof = earlier[1:]
                elif np.any(material):
                    prediction, proof = true_forward(
                        material.astype(np.float64).reshape(case.shape), x["B"].astype(np.complex128),
                        x["S"].astype(np.complex128), x["kernel"].astype(np.complex128))
                else:
                    prediction, proof = np.zeros_like(x["Y_target"]), {"max_state_residual": 0.}
                predictions[policy] = (material, prediction, proof)
                row = dict(obs_key=key, arm=arm, policy=policy,
                           wall_s=output["wall_s"], endpoint=output["selected_endpoint"],
                           shape=list(case.shape), k0L=case.k0*case.roi_L,
                           train_res=output["train_res"],
                           held_source=error(prediction, x["Y_target"], x["held_source_mask"]),
                           held_receiver=error(prediction, x["Y_target"], x["held_receiver_mask"]),
                           **score_material(material, chi))
                rows.append(row)
    choices, averages = {}, {}
    for arm in ARMS:
        where = {p: [r for r in rows if (r["arm"], r["policy"]) == (arm, p)] for p in POLICIES}
        summary = {p: {key: float(np.mean([r[key] for r in table]))
                       for key in ("rel_l2", "held_source", "held_receiver", "wall_s")}
                   for p, table in where.items()}
        for p in POLICIES:
            summary[p]["runaway"] = sum(r["rel_l2"] > 1.5 for r in where[p])
        d, s = summary["direct"], summary["scale"]
        select_scale = (s["rel_l2"] < d["rel_l2"] - .015 and s["held_source"] <= d["held_source"]
                        and s["held_receiver"] <= d["held_receiver"] and s["runaway"] <= d["runaway"])
        choices[arm] = "scale" if select_scale else "direct"
        averages[arm] = summary
    dump_json(args.out, dict(freeze=choices, rules="Use scale only with mean L2 improved by >.015, both hidden axes noninferior, no extra uncontrolled maps",
                             elapsed_s=perf_counter()-started, comparisons=averages,
                             rows=rows, independent_specimens=COUNT, offset=OFFSET))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("development/policy_data"))
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, default=Path("INFERENCE_POLICY.json"))
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.prepare:
        prepare(a.data, {"validation": COUNT}, views=1, workers=2, offset=OFFSET, names=("validation",))
    if a.weights:
        policy_study(a)
    if not a.prepare and not a.weights:
        p.error("Expected --prepare or --weights")


if __name__ == "__main__":
    main()
