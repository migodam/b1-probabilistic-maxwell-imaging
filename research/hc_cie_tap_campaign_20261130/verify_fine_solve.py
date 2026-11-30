"""Check original residuals, exact support elimination and the core adjoint."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from campaign_inputs import _kernel
from fine_solve import refined_support_solve
from gpu_solver import TorchGreen, TorchPhysicalAudit, TorchPorts
from halo_lu import CorePreconditioner
from synthetic_forward import make_acquisition, make_material


def verify(device):
    rng=np.random.default_rng(173)
    torch.set_num_threads(1)
    side=96
    m,_,_=make_material("repair_dev",5,side)
    b,_,_,grid,radius,k=make_acquisition(side,3.68,"half",rng,tx=5,rx=18)
    counts=Counter()
    green=TorchGreen(_kernel(grid,(side,side),radius,k),(side,side),counts,device=device,
                     dtype=torch.complex128)
    result=refined_support_solve(m,b,green,rtol=1e-10)
    if result is None or not result.converged:
        raise AssertionError("Independent fine-grid field did not qualify")
    contrast=torch.as_tensor(m,device=device)
    x,b=torch.as_tensor(result.current),torch.as_tensor(b,device=device)
    mask=(contrast!=0).nonzero().flatten()
    explicit=torch.eye(mask.numel(),device=device,dtype=x.dtype)
    explicit-=contrast[mask,None]*green.dense(indices=mask)
    expected=torch.linalg.solve(explicit,contrast[mask,None]*b[mask])
    small_error=float((x[mask]-expected).norm()/expected.norm())
    original_residual=float(result.max_relative_residual)

    side=12
    b,s,_,grid,radius,k=make_acquisition(side,3.2,"half",rng,tx=4,rx=11)
    green=TorchGreen(_kernel(grid,(side,side),radius,k),(side,side),counts,device=device,
                     dtype=torch.complex128)
    m=torch.as_tensor(rng.uniform(.07,7.,side**2),device=device)
    core=torch.topk(m,42).indices
    precondition=CorePreconditioner(green,m,core,torch.complex128)
    core_m=torch.zeros_like(m)
    core_m[core]=m[core]
    dense=torch.eye(side**2,dtype=green.dtype,device=device)-core_m[:,None]*green.dense()
    v=torch.as_tensor(b,device=device)
    w=torch.as_tensor(s.T[:,:4],device=device)
    p,q=precondition.apply(v),precondition.apply(w,adjoint=True)
    errors=dict(fine_lu_vs_dense=small_error,fine_state=original_residual,
                core_inverse=float((dense@p-v).norm()/v.norm()),
                core_adjoint_inverse=float((dense.mH@q-w).norm()/w.norm()),
                core_inner_product=float(abs((p*w.conj()).sum()-(v*q.conj()).sum())/(v.norm()*w.norm())))
    side=64
    b,s,mask,grid,radius,k=make_acquisition(side,6.,"half",rng,tx=3,rx=8)
    green=TorchGreen(_kernel(grid,(side,side),radius,k),(side,side),counts,device=device,
                     dtype=torch.complex128)
    surface=np.linalg.norm(grid-np.array([.1,-.04]),axis=1)<.075
    m=torch.as_tensor(surface*(4.5+.4*rng.random(side**2)),device=device)
    direction=torch.as_tensor(surface*rng.standard_normal(side**2),device=device)
    direction=direction/direction.norm()
    shape=mask.shape
    y=.08*(rng.standard_normal(shape)+1j*rng.standard_normal(shape))
    ports=TorchPorts(s,y,mask,counts,device=device,dtype=green.dtype)
    audit=TorchPhysicalAudit(green,ports,b,counts,rtol=1e-10,active_dense_max=1500)
    field=audit.evaluate(m,gradient=True)
    adjoint=audit.solve(m,adjoint=True,rhs=ports.adjoint(field["pred"]-ports.Y))
    h=1e-3
    f=lambda z:float(audit.evaluate(z)["objective"])
    fd=(f(m-2*h*direction)-8*f(m-h*direction)+8*f(m+h*direction)-f(m+2*h*direction))/(12*h)
    grad=float((field["gradient"]*direction).sum())
    errors.update(large_sparse_forward=float(field["solve"].max_relative_residual),
                  large_sparse_adjoint=float(adjoint.max_relative_residual),
                  large_sparse_gradient=abs(fd-grad)/max(abs(fd),abs(grad),1e-8))
    if max(errors.values())>=1e-9:
        raise AssertionError(errors)
    return dict(qualified=True,device=device,errors=errors,counts=dict(counts))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    raw=json.dumps(verify(args.device),indent=2)+"\n"
    if args.out:
        args.out.write_text(raw)
    print(raw,end="")
