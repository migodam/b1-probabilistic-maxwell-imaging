"""Freeze the public-objective development choices before confirmation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from run_inversion import write_json

HERE = Path(__file__).resolve().parent


def freeze():
    development = json.loads((HERE / "development.json").read_text())
    phases = {4: ("B_P01", "B_P02"), 6: ("B_P03", "B_P04")}
    evidence = {}
    for L, objects in phases.items():
        folder = HERE / "results" / f"dev{L}"
        seal = json.loads((folder / "SEALED_PREDICTIONS.json").read_text())
        evidence.update({(r["object_id"], r["method"]): r["phi"] for r in seal["rows"]
                         if r["object_id"] in objects and r["noise"] == .05})
    names = tuple(name for roster in phases.values() for name in roster)
    gmean = {arm: float(np.exp(np.mean(np.log([evidence[name, arm] for name in names]))))
             for arm in ("vl", "vl03")}
    global_depth = 1.0 if gmean["vl"] <= gmean["vl03"] else .3
    local_gain = float(np.mean([1. - evidence[name, f"{arm}shared"] / evidence[name, arm]
                               for name in phases[6] for arm in ("b1", "b2")]))
    development["physical"].update(backend="batch_bicgstab", batch_rhs=8, batch_maxiter=10,
                                   batch_preconditioner="helmholtz")
    development.update(status="FROZEN", global_loss_depth=global_depth,
                       shared_port_residual=(local_gain >= .01),
                       wall_budget_sec={"4": 80, "6": 140, "8": 210},
                       global_stage_steps=[8, 12, 900], global_audit_mode="stage_edges",
                       development_selection=dict(observations=names, global_phi_geomean=gmean,
                                                  shared_port_mean_gain=local_gain,
                                                  used_confirmation_labels=False,
                                                  used_development_material_metrics=False),
                       confirmation_success=dict(material_l2_max=.50, halfpeak_iou_min=.70,
                                                 stable_at_both_noise_levels=True),
                       half_aperture_trigger=dict(exclusive_stable_at_same_size=2,
                                                  median_relative_l2_drop=.10))
    write_json(HERE / "FROZEN.json", development)
    return development


if __name__ == "__main__":
    print(json.dumps(freeze()["development_selection"], ensure_ascii=False), flush=True)
