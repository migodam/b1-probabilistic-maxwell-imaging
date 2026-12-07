"""Check the original Bloch symbol against an absolutely convergent direct sum."""

import argparse
import json
from pathlib import Path

import numpy as np

from bulk_native import NativeSymbol, outer, correction
from bulk_audit import HERE, alias_axis_indices, dyadic, IDENTITY
from sphere_forward import cube_self


def run(folder):
    recovered=json.loads((folder/"native_phase24.json").read_text())
    coeffs=[np.array(recovered["coeff"+str(order)]) for order in (2,4)]
    lattice=NativeSymbol()
    t=.37+1.8j
    q=np.array([.176,.239,.33])
    grid=alias_axis_indices(22)
    grid=grid[np.any(grid,axis=1)]
    old=np.einsum("q,qij->ij",np.cos(grid@q),dyadic(grid,t))
    near=grid[np.max(abs(grid),axis=1)<=2]
    _,_,replacement=lattice.spatial(t)
    if not np.array_equal(near,lattice.near):
        raise ArithmeticError("Near-grid local order differs")
    old+=cube_self(1.,t)*IDENTITY+np.einsum("q,qij->ij",np.cos(near@q),replacement)
    infinite=(t*t*IDENTITY-outer(q,q))/(q@q-t*t)+lattice.defect(t,q)
    error=float(np.max(abs(infinite-old)))
    steps=[]
    for eta in (.2,.1,.05,.025):
        point=eta*np.array([1.3,.8,.6])
        d=lattice.defect(eta,point)
        fourth=d+correction(point,eta,coeffs,4)
        fifth_imp=1j*125*eta**5/(144*np.pi)*IDENTITY
        steps.append([eta,float(np.linalg.norm(fourth)),float(np.linalg.norm(fourth+fifth_imp))])
    value=json.dumps(dict(direct_vs_ewald=error,steps=steps),indent=2)+"\n"
    (folder/"ewald_check.json").write_text(value)
    print(value,end="")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HERE.parents[1]/".artifacts/maxwell_interface_rank_20261208/bulk_run")
    args=p.parse_args()
    run(args.output)
