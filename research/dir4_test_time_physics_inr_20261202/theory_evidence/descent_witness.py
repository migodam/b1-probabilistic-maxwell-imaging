"""Construct a feasible common descent from a sealed finalist using only fitted ports."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.func import jvp, vjp

from review_sealed import DESIGNS, Field, ParameterMap, Sampling, TASK, TV, direct


def witness(problem, receipt, row, theta):
    name = row["method"]
    design = DESIGNS[name]
    network = Field(design.field, receipt["box"][1], receipt["seed"], receipt["initial"],
                    n=receipt["n"])
    chart = ParameterMap(network, Sampling.build(receipt["n"], design.q))
    phase = tuple(row["phase"])
    f = lambda t: chart.material(t, phase)
    m, pull = vjp(f, theta)
    material = m.detach().numpy()
    tv = TV(receipt["n"], weight=3e-4 if design.tv else 0.)
    _, grad, old_train, _, _, _ = direct(problem, material, None)
    old_loss = .5*old_train**2
    old_tv = float(tv.value(material))
    raw = pull(torch.as_tensor(grad))[0].detach()
    penalized = pull(torch.as_tensor(grad+tv.grad(material)))[0].detach()
    raw_norm, penalized_norm = float(raw.norm()), float(penalized.norm())
    if not raw_norm or not penalized_norm:
        return dict(common_descent=False, reason="zero gradient")
    proposed = -(raw/raw_norm + penalized/penalized_norm)
    joined = float(proposed.norm())
    if joined < 1e-12:
        return dict(common_descent=False, reason="antiparallel objective gradients")
    direction = proposed/joined
    _, dm = jvp(f, (theta,), (direction,))
    # Bound the first-order max per-cell material increment and total parameter increment.
    length = min(.025, .005/max(1e-12,float(dm.detach().abs().max())))
    result = dict(common_descent=False, audit=row["audit"], phase=row["stage"]+1,
                  normalized_port_residual_before=old_train, loss_before=old_loss,
                  tv_before=old_tv, data_parameter_gradient=raw_norm,
                  regularized_parameter_gradient=penalized_norm,
                  directional_data=float(torch.dot(raw,direction)),
                  directional_regularized=float(torch.dot(penalized,direction)))
    for attempt in range(4):
        with torch.no_grad():
            new_m = f(theta+length*direction).numpy()
        _, _, new_train, _, _, _ = direct(problem, new_m, None)
        new_loss = .5*new_train**2
        tv_after = float(tv.value(new_m))
        result.update(parameter_increment_norm=length, trial=attempt+1,
                      max_chi_increment=float(np.max(np.abs(new_m-material))),
                      normalized_port_residual_after=new_train, loss_after=new_loss, tv_after=tv_after,
                      delta_data=new_loss-old_loss,
                      delta_regularized=(new_loss+tv_after)-(old_loss+old_tv))
        if result["delta_data"] < 0 and result["delta_regularized"] < 0:
            result["common_descent"]=True
            break
        length *= .25
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--online", type=Path, default=TASK/"data/online")
    args=parser.parse_args()
    torch.set_num_threads(1)
    start=perf_counter()
    pairs=json.loads((args.run/"seal.json").read_text())["pairs"]
    rows=[]
    for entry in pairs:
        ident, name=entry["id"],entry["method"]
        if not ident.startswith("bp2_") or name not in ("rff_matched", "fourier_matched"):
            continue
        prefix=args.run/"lanes"/ident/name
        receipt=json.loads(prefix.with_suffix(".json").read_text())
        legal=[v for v in receipt["rows"] if v.get("qualified") and v["wall"]<=receipt["budget"]]
        row=min(legal,key=lambda v:v["loss"])
        with np.load(prefix.with_suffix(".npz")) as archive:
            theta=torch.as_tensor(archive["latent"][row["array_index"]])
        with np.load(args.online/(ident+".npz")) as archive:
            problem=dict(archive)
        rows.append(dict(id=ident, method=name, **witness(problem,receipt,row,theta)))
    out=dict(scope="Offline diagnosis of 10 finalists at their paid selected stage, only fitted data. "
                   "Perturbations cannot change the sealed result.", rows=rows, wall_seconds=perf_counter()-start)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
