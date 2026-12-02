"""Fixed-material time-to-accuracy tests in the archived current coordinates."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
from scipy import linalg
import torch

from pcie_core import CurrentStep, MetricSettings, coeff_delta, synchronise
from pcie_single import HERE, geometry, load_original
from pcie_spectrum import currents, synthesize_spectral_case
from data.pcie_data_truth import load_score_case
from engine.va_cie import VisibleCurrentSpace
from gpu_solver import TorchGreen, TorchPorts
from part1_io import save_npz, write_json
from physics_avl_cie import CurrentSpace, receiver_modes


def restrict_source(case):
    columns = ["B", "Y", "mask"]
    stored = {name:getattr(case,name) for name in
              ("id","shape", "S", "k0","roi_L","radius","_kernel0","measured","delta","metadata",*columns)}
    for var in columns:
        stored[var] = stored[var][:, :1]
    return SimpleNamespace(**stored)


def exact_quadratic(case, material, t, beta, jd):
    geom = geometry(case)
    from pcie_data import FFTGreen
    green = FFTGreen(geom["kernel"], case.shape[0])
    s = case.S[case.mask[:,0]]
    d = np.linalg.norm(case.Y[case.mask[:,0],0])**-1
    ws = np.linalg.norm(case.B)**-1
    w = ws/(material+1./beta)
    z = jd-material[:,None]*(case.B+green.apply(jd))
    y = s@jd-case.Y[case.mask[:,0]]
    a = np.vstack((d*s@t, w[:,None]*(t-material[:,None]*green.apply(t))))
    base = np.vstack((d*y,w[:,None]*z))
    route = linalg.lstsq(a, -base, cond=1e-13, check_finite=False)[0]
    return float(.5*np.linalg.norm(base+a@route)**2), float(.5*np.linalg.norm(base)**2)


def run(case, material, space_id, mf, beta, reference, *, mode, metric, device, cap):
    device = torch.device(device)
    c = Counter()
    synchronise(device)
    clock, cpu = perf_counter(), process_time()
    geom = geometry(case) | {"backend": "cudss" if device.type=="cuda" else "scipy"}
    green = TorchGreen(geom["kernel"], geom["shape"], c, device=device, dtype=torch.complex128)
    ports = TorchPorts(case.S, case.Y, case.mask, c, device=device, dtype=torch.complex128)
    b = torch.as_tensor(case.B.copy(), device=device)
    m = torch.as_tensor(material, device=device)
    weights = torch.linalg.vector_norm(b,dim=0).square().reciprocal()
    j0, v = receiver_modes(case, 15, c)
    config = dict(device=device, dtype=torch.complex128, counts=c)
    space = (CurrentSpace(case.shape,mf,v,coefficient=True,**config) if space_id=="hard" else
             VisibleCurrentSpace(case.shape,mf,v,**config))
    j = torch.as_tensor(j0, device=device)
    e = b+green.apply(j)
    gamma = space.adjoint(j.new_zeros(j.shape))
    opt = CurrentStep(green,ports,weights,geom,c,metric)
    rows = []
    threshold_hit = {}
    minimum, initial = reference
    for step in range(1,cap+1):
        j,e,inc = opt.step(j,e,m,beta,space)
        delta = coeff_delta(inc[:len(space.frequencies)], gamma[:len(space.frequencies)])
        gamma = gamma+inc
        r = j-m[:,None]*e
        rr = (r/(m[:,None]+1./beta)).abs().square().sum()
        data = ports.residual(j).abs().square().sum()
        value = float(.5*(rr*weights+data*ports.wd))
        gap = max(0.,value-minimum)/max(initial-minimum,1e-300)
        when = perf_counter()-clock
        for cutoff in (1e-3,1e-6,1e-9):
            if gap<cutoff and str(cutoff) not in threshold_hit:
                threshold_hit[str(cutoff)] = {"step":step,"wall_s":when}
        if bool(delta<1e-3) and "E01" not in threshold_hit:
            threshold_hit["E01"] = {"step":step,"wall_s":when,"relative_gap":gap}
        rows.append((step,when,value,gap,float(delta)))
        if gap<1e-9:
            break
    opt.close()
    synchronise(device)
    summary = dict(case=case.id, space=space_id, method=mode, dtype="complex128",
                   engine=device.type, beta=beta, mf=mf, updates=len(rows), time_to=threshold_hit,
                   setup_reference_off_clock=True, optimal_value=minimum, initial_value=initial,
                   final_gap=rows[-1][3], wall_s=perf_counter()-clock, CPU_s=process_time()-cpu, counts=dict(c))
    return summary, np.asarray(rows)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE/"fixed_current")
    p.add_argument("--device", default="cpu")
    p.add_argument("--cap", type=int, default=300)
    args=p.parse_args()
    torch.set_num_threads(1)
    tests=[]
    for key in ("austria_eps4_400MHz","austria_eps7_400MHz"):
        tests.append((load_original(key),load_score_case(key).material,7))
    tests.extend((*synthesize_spectral_case(side,electrical,shape),modes) for side,electrical,shape,modes in
                 ((48,4,"cavity",8),(60,6,"multiple_rings",9)))
    common = dict(max_age=10000, restricted_work=1_000_000_000, restricted_fallback="identity")
    arms = {
        "native":MetricSettings(),
        "ambient_state":MetricSettings("state", **common),
        "ambient_wood":MetricSettings("woodbury", **common),
        "restricted_fd_fresh":MetricSettings("restricted", **common),
        "restricted_fft_fresh":MetricSettings("restricted_exact", **common),
        "augmentation_fd":MetricSettings("restricted", augmented_every=8, **common),
        "augmentation_exact":MetricSettings("restricted_exact", augmented_every=8, **common),
    }
    for case,material,mf in tests:
        one=restrict_source(case)
        jd, _ = receiver_modes(one,15,Counter())
        m = material.reshape(-1)
        for space, t in currents(one,mf).items():
            reference = exact_quadratic(one,m,t,6.,jd)
            for arm, metric in arms.items():
                path=args.out/case.id/f"{space}_{arm}"
                row, history=run(one,m,space,mf,6.,reference,mode=arm,metric=metric,device=args.device,cap=args.cap)
                write_json(path.with_suffix(".json"),row)
                save_npz(path.with_suffix(".npz"),history=history)
                print(row["case"],space,arm,row["updates"],row["time_to"].get("1e-06"),flush=True)


if __name__=="__main__":
    main()
