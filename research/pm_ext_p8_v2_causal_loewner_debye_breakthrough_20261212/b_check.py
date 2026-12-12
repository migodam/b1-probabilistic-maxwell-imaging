"""Independent smoke tests on a smooth analytic object, not on any benchmark target."""
import os
for variable in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import argparse
from time import perf_counter, process_time
from pathlib import Path
import numpy as np
from b_model import BASE, CASES, EPS0, TAU, FREQ, RUN, HERE, Fixture, contract, debye, ensure_design


def shape(model):
    x, y, z = model.points.T
    q = 1.-((x-.02)/.27)**2-((y+.005)/.31)**2-((z-.01)/.25)**2
    amp = np.minimum(1.,np.maximum(0.,4*q))
    return np.array([BASE + 3*amp, 40*amp, .80*amp])


def rel(a,b):
    return float(np.linalg.norm(a-b) / np.linalg.norm(b))


def smoke():
    codes = ensure_design()
    rows, t0, c0 = [], perf_counter(), process_time()
    for n,f,fine in ((16,7.2,True),(16,1.5,True),(16,7.2,False),(32,7.2,True)):
        outputs = {}
        for device in (("mps","cpu") if n==16 else ("mps",)):
            t = perf_counter()
            op = Fixture(n,f,held=n==32,fine=fine,device=device)
            setup = perf_counter()-t
            chi = debye(shape(op),f)/BASE-1
            t = perf_counter()
            s,ds,cache,error=op.evaluate(chi,jac=n==16)
            elapsed = perf_counter()-t
            t = perf_counter()
            snew,_,_,_=op.evaluate(.99*chi,jac=n==16,cache=cache)
            hot = perf_counter()-t
            gamma=contract.load_states(codes,f)
            w=contract.coded(s[:16,:16],gamma)
            outputs[device]=(w,ds,snew)
            row=dict(n=n,frequency_GHz=f,fine=fine,device=device,setup_s=setup,
                     eval_s=elapsed,reuse_s=hot,residual=error,max_gamma=float(np.max(abs(gamma))),
                     max_coded_norm=float(np.linalg.svd(w,compute_uv=False).max()),
                     warm_audit=op.last_audit,ledger=dict(op.ledger))
            if device=="cpu":
                row["cpu_mps_wave_rel"]=rel(outputs["mps"][0],w)
                row["cpu_mps_ds_rel"]=rel(outputs["mps"][1],ds)
                row["cpu_mps_warm_rel"]=rel(outputs["mps"][2],snew)
                assert max(v for k,v in row.items() if k.startswith("cpu_mps")) < 1e-4
            assert row["max_coded_norm"]<=1+1e-6 and row["max_gamma"]<1.
            rows.append(row)
            print(n,f,fine,device,setup,elapsed,hot,error,op.last_audit["main_spectral_norm_s"],
                  row.get("cpu_mps_ds_rel"),flush=True)
            del op,cache
    import torch
    contract.write_json(HERE/"evidence/b_check_smoke.json",dict(rows=rows,torch_version=torch.__version__,
                      wall_s=perf_counter()-t0,cpu_s=process_time()-c0,
                      mps_recommended_bytes=torch.mps.recommended_max_memory()))


if __name__=="__main__":
    smoke()
