"""One actual frozen material current step at each intended large-grid shape, on Mac."""
from __future__ import annotations

from collections import Counter
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from routeb_data import load_production_training, load_shared_prefix
from routeb_operators import HERE, fourier
from routeb_online import StageContract, StageSpace, MatchedCurrent, mask_groups, _tensor
from routeb_diagnostics import write_json
from gpu_solver import TorchGreen, TorchPorts
from cie_band import estimate_cie_state


def run(id, side, electrical):
    start = perf_counter()
    case = load_production_training("part2",id,side=side,frequency=electrical)
    counts = Counter()
    warm = load_shared_prefix(id,side=side)
    mhost = warm.material
    device = torch.device("cpu")
    dtype = torch.complex128
    roi = np.asarray(case.metadata["roi_mask"],dtype=bool).reshape(-1)
    material = _tensor(np.where(roi,mhost,0.),device,torch.float64)
    b = _tensor(case.B,device,dtype)
    weights = b.abs().square().sum(0).reciprocal()
    green = TorchGreen(case.G.kernel,case.shape,counts,device=device,dtype=dtype)
    ports = TorchPorts(case.S,case.Y,case.mask,counts,device=device,dtype=dtype)
    receiver_case=SimpleNamespace(k=case.k, nr=case.nr, B=case.B, S=case.S,Y=case.Y,mask=case.mask)
    jd, g = estimate_cie_state(receiver_case, _tensor(roi,device,torch.bool), counts)
    jt = _tensor(jd,device,dtype)
    given = mask_groups(receiver_case,jt,g)
    ef = b+green.apply(jt)
    r, rf = (96,48)
    bank=fourier(side,2*r+16)*roi[:,None]
    result = []
    for suffix in ("hard","soft"):
        ii = []
        for name in ("fourier","pde"):
            clock=perf_counter()
            arm=f"{name}_{suffix}"
            s=StageSpace(case,given,bank,r,rf,material=material,current=jt,field=ef,arm=arm,
                         settings=StageContract(),device=device,dtype=dtype,counts=counts,roi=roi)
            solver=MatchedCurrent(s,green,ports,weights)
            j,_,_,capture,_,before,after,_=solver.step(jt,ef,material,2.)
            if suffix=="hard":
                diff=j-jt
                leak=float((diff-s.dark_component(diff)).norm()/jt.norm())
            else:
                leak=None
            s.close()
            ii.append(dict(arm=arm,paywall=perf_counter()-clock, before=float(before),after=float(after),
                           delta=float(before-after),capture=float(capture), hard_leak=leak,
                           n_masks=len(g), rank=r, protected=rf, groups=s.group_summaries,
                           basis_bytes=s.peak_basis_bytes, factor_bytes=s.factor_storage_bytes))
        result.extend(ii)
    return dict(case=id,side=side,electrical=electrical,rows=result,counts=dict(counts),wall_s=perf_counter()-start)


if __name__=="__main__":
    torch.set_num_threads(1)
    records=[run("part2_main_0012__6l",96,6),run("part2_main_0012__6l",128,6),
             run("part2_main_0005__8l",128,8)]
    write_json(HERE/"verification/large_grid_current_probe.json",dict(probes=records))
