"""Verify the raw-wave state receipt when a Jacobian is asked for after a residual."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from chart_front import ChartConfig, initialize_state, predict, read_state
from chart_validation import public_x
from vector_data import POSITIONS


def run(target):
    cfg = ChartConfig(outer_degree=4,thickness_degree=2,shell=True)
    x = public_x(cfg)
    ratio = 1.13
    start = perf_counter()
    w0,d0,r0 = predict(x,ratio,POSITIONS,cfg,False)
    w1,d1,r1 = predict(x,ratio,POSITIONS,cfg,True)
    repeated = perf_counter()-start
    start = perf_counter()
    state = initialize_state(x,ratio,POSITIONS,cfg)
    w2,d2,r2 = read_state(state)
    w3,d3,r3 = read_state(state,True)
    reused = perf_counter()-start
    w4,d4,r4 = read_state(state,True)
    assert d0 is d2 is None
    assert np.array_equal(w0,w1) and np.array_equal(w0,w2) and np.array_equal(w0,w3) and np.array_equal(w0,w4)
    assert np.array_equal(d1,d3) and np.array_equal(d1,d4)
    assert (r2["trace_rhs"],r2["trace_factorizations"],r2["trace_tangent_rhs"]) == (8,1,0)
    assert (r3["trace_rhs"],r3["trace_factorizations"],r3["trace_tangent_rhs"]) == (0,0,8*len(x))
    assert (r4["trace_rhs"],r4["trace_factorizations"],r4["trace_tangent_rhs"]) == (0,0,0)
    info=dict(predictions_bitwise_equal=True,jacobians_bitwise_equal=True,repeated_seconds=repeated,
              shared_seconds=reused,repeated=[r0,r1],shared=[r2,r3,r4])
    target.write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,
                   default=Path(__file__).resolve().parents[2]/".artifacts/nonspherical_trace_20261208/chart_state_receipts.json")
    args=p.parse_args()
    run(args.out)
