"""Test unit-norm witnesses for the nonnormal Fourier–Local defect on the core cases."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fftn,ifftn

from fourier_local import inverse_symbol,physical_six,repair_proxy_passivity
from kernel3 import Kernel3
from operator_t4_study import inputs


def bounds(row):
    n=row["n"]
    physical=Kernel3(n,side=1.08*row["diameter"])
    p=physical.pad
    x,_=inputs(physical,row["diameter"],row["shape"],row["peak_eps"],row["loss_tangent"],1)
    mask=x!=0
    c=physical_six(physical)
    proxy,_=repair_proxy_passivity(c) if row["arm"]=="passive_recycle" else (c,0)
    mu=complex(*row["reference_contrast"])
    diagonal=1-x*physical.self_term
    t=np.sqrt((1-mu*physical.self_term)/diagonal)*mask
    q=inverse_symbol(proxy,mu)
    order=(0,1,2,1,3,4,2,4,5)
    symbol=q[list(order)].reshape(3,3,p,p,p)

    def bulk(a,adjoint=False):
        field=(a*mask).reshape(n,n,n,3).transpose(3,0,1,2)
        wave=fftn(field,s=(p,)*3,axes=(-3,-2,-1))
        transform=np.einsum("ijxyz,jxyz->ixyz",symbol.conj() if adjoint else symbol,wave)
        result=ifftn(transform,axes=(-3,-2,-1))[:,:n,:n,:n].transpose(1,2,3,0).reshape(-1)
        return result*mask

    def h(a):
        v=t*a
        return t*(v-x*physical.apply(v[:,None])[:,0])

    def h_adj(a):
        v=t.conj()*a
        return t.conj()*(v-physical.apply((x.conj()*v)[:,None],adjoint=True)[:,0])

    def defect(a):
        return a-h(bulk(a))

    def defect_adj(a):
        return a-bulk(h_adj(a),adjoint=True)

    rng=np.random.default_rng(12082026)
    v=(rng.standard_normal(len(x))+1j*rng.standard_normal(len(x)))*mask
    u=(rng.standard_normal(len(x))+1j*rng.standard_normal(len(x)))*mask
    left=np.vdot(u,defect(v))
    right=np.vdot(defect_adj(u),v)
    adjoint_gap=float(abs(left-right)/max(abs(left),abs(right)))
    v/=np.linalg.norm(v)
    samples=[]
    for step in range(12):
        forward=defect(v)
        samples.append(float(np.linalg.norm(forward)))
        adjoint=defect_adj(forward)
        v=adjoint/np.linalg.norm(adjoint)
    return {"n":n,"arm":row["arm"],"reference_contrast":row["reference_contrast"],
            "relative_adjoint_gap":adjoint_gap,"unit_witness_norms":samples,
            "observed_norm_lower_bound":max(samples)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    archive=json.loads(args.core.read_text())
    results=[]
    for row in archive.values():
        if isinstance(row,dict) and row.get("arm") in ("fourier","passive_recycle"):
            result=bounds(row)
            results.append(result)
            print(result["n"],result["arm"],result["observed_norm_lower_bound"],flush=True)
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
