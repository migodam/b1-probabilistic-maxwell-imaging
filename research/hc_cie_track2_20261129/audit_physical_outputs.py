"""Re-solve representative sealed outputs with an independent dense physical kernel."""
import json
import time

from solver import HERE
from inputs_model import CLEAN, LEGACY, R13, _path, load
from verify_inputs import direct_rows, err

import numpy as np
from scipy import linalg as la

CASES = (
    (LEGACY, "d2", 3000), (CLEAN, "d1", 3000), (R13[1], "d1", 500),
    ("FoamTwinDielTM_8GHz_13tx", "d1", 500),
)


def main():
    wall,cpu=time.perf_counter(),time.process_time()
    records=[]
    for case_id,arm,budget in CASES:
        case=load(case_id)
        with np.load(HERE/"results/runs"/f"{case_id}__{arm}__zero__{budget}.npz",allow_pickle=False) as data:
            receipt=json.loads(data["receipt"].item())
            x=data["material"]
            archived_prediction=data["train_predictions"][receipt["best_checkpoint"]]
        active=np.flatnonzero(x)
        if case_id in R13:
            with np.load(_path(case_id),allow_pickle=False) as p:
                g=p["G"][np.ix_(active,active)]
        else:
            g=direct_rows(case,case.k0,active)[:,active]
        A = -x[active,None]*g
        A[np.diag_indices(len(active))] += 1
        J = la.solve(A,x[active,None]*case.B[active],check_finite=False)
        pred=case.S[:,active]@J
        if case.mask is not None:
            pred*=case.mask
        delta=float(err(pred,archived_prediction))
        if delta>1e-7:
            raise ValueError(f"Original Maxwell prediction replay failed for {case_id}: {delta:g}")
        records.append({"case":case_id,"arm":arm,"steps_per_stage":budget,"active_dimension":len(active),
                        "prediction_relative_error":delta,"LU":1,"rhs":case.ns})
    output={"audits":records,"CPU_s":time.process_time()-cpu,"wall_s":time.perf_counter()-wall}
    (HERE/"results/independent_physical_replay.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output))


if __name__=="__main__":
    main()
