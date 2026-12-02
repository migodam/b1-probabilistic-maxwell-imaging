"""Check the coarse Gram direction inside the full native large current space."""
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from pcie_core import CurrentStep, MetricSettings, HERE, PART2, current_value_grad
from pcie_multiband import SoftDiskSpace
from cie_band import HardDiskSpace, estimate_cie_state
from large_data import DOMAIN_SIZE, coords, make_kernel
from multiband_data import load_band, cases
from gpu_solver import TorchGreen, TorchPorts
from part1_io import read_json,write_json


def run(view, scope, opt):
    scale, side = view
    start=perf_counter()
    c=Counter()
    material_coords=coords(side)
    mask=(material_coords**2).sum(1)<=.25
    case=next(a for a in cases("development") if a.scale==scale)
    band=load_band(PART2/"dataset_multiband",case.id,side,scale)
    roi=torch.as_tensor(mask)
    d,groups=estimate_cie_state(band,roi,c)
    kernel=make_kernel(side,scale)
    device=torch.device("cpu")
    dtype=torch.complex128
    modes=min(side//2,int(np.ceil(np.sqrt(21)*scale))+1)
    cls=HardDiskSpace if scope=="hard" else SoftDiskSpace
    shape=(side,side)
    space=cls(shape,modes,groups,roi,device=device,dtype=dtype,counts=c)
    b=torch.as_tensor(band.B.copy())
    green=TorchGreen(kernel,shape,c,dtype=dtype)
    ports=TorchPorts(band.S,band.Y,band.mask,c,dtype=dtype)
    w=torch.linalg.vector_norm(b,dim=0).square().reciprocal()
    geom=dict(kernel=kernel,shape=shape,k=band.k,length=DOMAIN_SIZE,
              radius=DOMAIN_SIZE/(side*np.sqrt(np.pi)),backend="scipy")
    baseline=CurrentStep(green,ports,w,geom,c,MetricSettings())
    accelerated=CurrentStep(green,ports,w,geom,c,opt)
    m=torch.as_tensor((3*np.exp(-20*(material_coords**2).sum(1)))*mask)
    j=torch.as_tensor(d)
    e=b+green.apply(j)
    sourcewise = scope == "hard"
    ja,ea,_=baseline.step(j,e,m,6.,space,sourcewise=sourcewise)
    jr,er,increment=accelerated.step(j,e,m,6.,space,sourcewise=sourcewise)
    initial=float(current_value_grad(j,e,m,6.,w,green,ports)[0])
    orig=float(current_value_grad(ja,ea,m,6.,w,green,ports)[0])
    pcie=float(current_value_grad(jr,er,m,6.,w,green,ports)[0])
    assert pcie<=orig+1e-12*max(1.,abs(orig))
    assert torch.linalg.vector_norm(jr-j-space.apply(increment))<1e-10*torch.linalg.vector_norm(jr)
    if scope=="hard":
        visible=float(space._visible(jr-j).norm()/(jr-j).norm())
        assert visible<1e-12
    else:
        visible=None
    blocks=accelerated.metric.refresh
    assert any(r["reason"]=="restricted_space" and r["reduced_rows"]<r["native_rows"] for r in blocks)
    accelerated.close()
    assert c["sparse_LU"]==1
    return dict(case=case.id,scale=scale,side=side,space=scope,orig_value=orig,
                pcie_value=pcie,initial=initial,relative_visible_error=visible,
                blocks=blocks,wall_s=perf_counter()-start,counts=dict(c),
                sourcewise=sourcewise, visible_ranks=[v.shape[1] for _,v in groups])


if __name__=="__main__":
    torch.set_num_threads(1)
    config=read_json(HERE/"R2_LARGE_SETTINGS.json")
    results=[run(view,space,MetricSettings(**config[f"r2_fd8_{space}"]))
             for view in ((6,96),(8,128)) for space in ("hard","soft")]
    write_json(HERE/"verification/large_basis_extension.json",dict(probes=results))
    for r in results:
        print(r["scale"],r["side"],r["space"],r["blocks"][0]["native_rows"],
              r["blocks"][0]["reduced_rows"],r["orig_value"],r["pcie_value"],flush=True)
