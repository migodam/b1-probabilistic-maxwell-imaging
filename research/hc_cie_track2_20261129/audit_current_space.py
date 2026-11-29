"""Offline fixed-material representation check for the paired Austria observations."""
from collections import Counter
import json
import time

from solver import (HERE, CoefficientSpace, PhysicalAudit, SoftSpace, modes_and_schedule,
                    norm2, receiver_modes, total_transforms)
from inputs_model import CLEAN, LEGACY, load, load_truth

import numpy as np
from scipy import linalg as la


def relative(residual, reference):
    return float(np.sqrt(norm2(residual) / norm2(reference)))


def main():
    timings = (time.perf_counter(), time.process_time())
    counts = Counter()
    pairs = {}
    exact_case = load(CLEAN)
    m = load_truth(CLEAN)
    forward = PhysicalAudit(exact_case, exact_case.green(counts=counts), counts)
    target, eq_error = forward.state(m)
    for record in (LEGACY, CLEAN):
        case = load(record)
        bands, _, rank = modes_and_schedule(case)
        JD, groups = receiver_modes(case, rank, counts)
        V = groups[0][1]
        visible = V @ (V.conj().T @ target)
        leakage = JD-visible
        result = {"fixed_lock_relative_visible":relative(leakage,visible),
                  "fixed_lock_relative_full":relative(leakage,target),"stages":[]}
        for mf in bands:
            atlas = CoefficientSpace(case.shape, mf, groups, counts)
            matrix = atlas.apply(np.eye(len(atlas.frequencies),dtype=complex))
            u,s,_ = la.svd(matrix,full_matrices=False,check_finite=False)
            counts["Fourier_span_SVD"] += 1
            u = u[:,s>1e-12*s[0]]
            affine = target-JD
            soft = SoftSpace(case.shape,mf,groups,counts).project(target)
            result["stages"].append({
                "m_f":mf,"native_best_relative_error":relative(affine-u@(u.conj().T@affine),target),
                "soft_best_relative_error":relative(target-soft,target),"complete_Fourier_relative_error":0.,
            })
        pairs[record] = result
    payload = {"conditions":pairs,"originalMaxwell_state_relative_residual":eq_error,
               "offline_cost":{"wall_s":time.perf_counter()-timings[0],"CPU_s":time.process_time()-timings[1],
                               "FFT_2D":total_transforms(counts),**counts}}
    (HERE/"results/representation_diagnostic.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(pairs,indent=2))


if __name__=="__main__":
    main()
