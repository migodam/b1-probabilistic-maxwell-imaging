"""Compare the two original exact-audit paths on the same independent dev states."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from part1_io import HERE, write_json
from campaign_inputs import load_case
from engine.shared import Budget, PhysicalContext
from gpu_solver import PhysicalSolveError


def main():
    begin,cpu = perf_counter(),process_time()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path, default=HERE/"AUDIT_BENCHMARK.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    cases = [("va1_dev_000__full10",[0,6,12,18]),
             ("va1_dev_004__full10",[2,6,12,18]),
             ("va1_dev_006__full10",[2,6,12,18])]
    for key, steps in cases:
        case = load_case(key, bundle=HERE/"inputs/development")
        pred = args.run/"predictions"/f"{key}__hard_cie.npz"
        with np.load(pred,allow_pickle=False) as z:
            samples = z["candidate_chi"][steps]
        context = PhysicalContext(case, device="cuda", dtype=torch.complex64,
                                  budget=Budget())
        for path in ("dense","archived"):
            for index, values in zip(steps,samples):
                material = torch.as_tensor(values, dtype=torch.float32, device="cuda").reshape(-1)
                torch.cuda.synchronize()
                start = perf_counter()
                try:
                    r = context.lossless_audit(material, force_dense=path=="dense")
                except PhysicalSolveError as exc:
                    q = dict(qualified=False, why=str(exc), phi=None)
                else:
                    q = dict(qualified=True, method=r["solve"].method, phi=float(r["objective"]),
                             train_res=float(r["relative_data_residual"]),
                             source_max=float(r["solve"].max_relative_residual),
                             audit_precision=r["audit_precision"])
                torch.cuda.synchronize()
                rows.append(dict(observation_id=key, candidate_index=index,
                                 path=path, wall_s=perf_counter()-start, **q))
    base = {(r["observation_id"],r["candidate_index"]):r for r in rows if r["path"]=="archived"}
    dense = [r for r in rows if r["path"]=="dense"]
    differences = [abs(r["phi"]-base[(r["observation_id"],r["candidate_index"])]["phi"])
                   for r in dense if r["qualified"] and base[(r["observation_id"],r["candidate_index"])]["qualified"]]
    high = lambda path: sum(r["wall_s"] for r in rows if r["path"]==path
                           and not r["observation_id"].startswith("va1_dev_000"))
    approve = (len(differences)==len(dense) and max(differences)<2e-5
               and high("dense")<high("archived"))
    write_json(args.output, dict(rows=rows, dense_wall_large_s=high("dense"),
        archived_wall_large_s=high("archived"), maximum_qualified_phi_diff=max(differences,default=None),
        both_qualified=len(differences), prefer_original_dense_auditor=approve,
        total_wall_s=perf_counter()-begin,total_CPU_s=process_time()-cpu))
    print(f"Large independent samples: dense {high('dense'):.3f}s, archived {high('archived'):.3f}s, "
          f"max Δφ {max(differences,default=float('nan')):.3g}, use dense {approve}")


if __name__=="__main__":
    main()
