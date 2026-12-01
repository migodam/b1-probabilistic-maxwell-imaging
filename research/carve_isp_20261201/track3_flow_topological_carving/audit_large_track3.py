"""Short CPU test of original VIE tangent and adjoint through the sparse solver."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from audit_sealed_track3 import original_apply, state_replay
from carve_physics import ExactTM
from inputs_track3 import load_online


def run(side, budget):
    case, = load_online("part2_main_0000__6l", side=side)
    chosen = np.arange(0, case.ns, case.ns // 4)[:4]
    small = replace(case, B=case.B[:, chosen], Y=case.Y[:, chosen], mask=case.mask[:, chosen],
                    source_ids=case.source_ids[chosen])
    radial = np.linalg.norm(small.centers, axis=1)
    roi = small.metadata["public_roi_mask"]
    hole = np.linalg.norm(small.centers - [.095, -.12], axis=1) < .061
    material = np.where(roi & ~hole, .35 + .8*radial, 0.)
    audit = ExactTM(small, budget)
    row = dict(side=side, model="one public 6λ acquisition, four source columns; manufactured test material",
               source_ids=small.source_ids.tolist(), support=int(np.count_nonzero(material)),
               budget_s=budget)
    state = audit.try_material(material, "manufactured_nonuniform_background")
    if state is None:
        return dict(row, status="FORWARD_UNQUALIFIED", rows=audit.rows, solves=audit.solves, cpu_s=audit.elapsed,
                    wall_s=audit.wall)
    assert state.engine.__class__.__name__ == "IterativeFactor"
    replay = state_replay(small, state.material, state.current, state.prediction)
    p = np.cos(8.*small.centers[:, 0]) * (roi & (radial > .08))
    p /= np.linalg.norm(p)
    tangent_rhs = state.field * p[:, None]
    tangent = audit.solve(state, tangent_rhs, label="manufactured_tangent")
    if tangent is None:
        return dict(row, status="FORWARD_PASS_TANGENT_UNQUALIFIED", forward=replay, solves=audit.solves,
                    cpu_s=audit.elapsed, wall_s=audit.wall)
    target = (np.linspace(.1, .4, small.Y.size).reshape(small.Y.shape) + .35j) * small.mask
    adjoint = audit.adjoint(state, residual=target)
    if adjoint is None:
        return dict(row, status="FORWARD_TANGENT_PASS_ADJOINT_UNQUALIFIED", forward=replay,
                    solves=audit.solves, cpu_s=audit.elapsed, wall_s=audit.wall)
    tangent_defect = tangent - material[:, None] * original_apply(small, tangent) - tangent_rhs
    # Complex-symmetric disk kernel makes G^H z = conjugate(G conjugate(z)).
    adjoint_rhs = small.S.conj().T @ target / audit.normalizer
    adjoint_defect = adjoint - original_apply(small, (material[:, None] * adjoint).conj()).conj() - adjoint_rhs
    shot_tangent = np.linalg.norm(tangent_defect, axis=0) / np.linalg.norm(tangent_rhs, axis=0)
    shot_adjoint = np.linalg.norm(adjoint_defect, axis=0) / np.linalg.norm(adjoint_rhs, axis=0)
    lhs = np.vdot(target, np.where(small.mask, small.S @ tangent, 0.)) / audit.normalizer
    rhs = np.vdot(adjoint, tangent_rhs)
    dual_defect = float(abs(lhs-rhs) / max(abs(lhs), abs(rhs), 1e-30))
    assert max(shot_tangent) < 1e-7 and max(shot_adjoint) < 1e-7 and dual_defect < 1e-6
    np.testing.assert_allclose(tangent[hole], tangent_rhs[hole], rtol=1e-10, atol=1e-10)
    return dict(row, status="PASS", forward=replay, tangent_max_relative=float(shot_tangent.max()),
                adjoint_max_relative=float(shot_adjoint.max()), tangent_adjoint_relative_defect=dual_defect,
                solves=audit.solves, counts=dict(audit.counts), cpu_s=audit.elapsed, wall_s=audit.wall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=64)
    parser.add_argument("--budget", type=float, default=4.)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    started = perf_counter(), process_time()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        result = run(args.side, args.budget)
    result["full_wall_s"], result["full_cpu_s"] = perf_counter()-started[0], process_time()-started[1]
    path = args.output or Path(__file__).with_name(f"audit_large_{args.side}.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["status"], result["cpu_s"], result["wall_s"])


if __name__ == "__main__":
    main()
