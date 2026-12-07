"""T4 replay of the Zhong–Xu 2019 coated cube acquisition and CIE-I schedule."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np


def ports(physical):
    from kernel3 import dyadic

    angle=2*np.pi*np.arange(20)/20
    positions=[]
    dipoles=[]
    for (i,j,perp),center in (((0,1,2),(.2,0,-.1)),((1,2,0),(.1,0,-.15)),((0,2,1),(-.05,.1,0))):
        ring=np.zeros((len(angle),3))
        ring[:,i]=3*np.cos(angle)
        ring[:,j]=3*np.sin(angle)
        positions.extend(ring+center)
        dipoles.extend(np.tile(np.eye(3)[perp],(len(angle),1)))
    source=[]
    receivers=[]
    for coord,pol in zip(positions,dipoles):
        kernel=dyadic(physical.points-coord,physical.k)
        source.append((kernel@pol).ravel())
        receivers.append(physical.h**3*kernel.transpose(1,0,2).reshape(3,-1))
    return np.asarray(source,dtype=np.complex64),np.concatenate(receivers,dtype=np.complex64)


def coated_cube(physical):
    depth=np.max(abs(physical.points),axis=1)
    chi=np.where(depth<.5,1+.8j,np.where(depth<1.,.5+.3j,0))
    return np.repeat(chi,3)


def main():
    import cupy as cp
    from cie3d import CIEBlock,PAPER_STAGES,solve_cie3d
    from gpu_backend import VectorBackend
    from kernel3 import Kernel3
    from operator_t4_study import atomic_json

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--budget",type=float,default=900.)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    keys=args.out/"coated_cube_observations.npz"
    if not keys.is_file():
        fine=Kernel3(60,side=3.)
        f,receivers=ports(fine)
        ref=VectorBackend(fine,width=8,method="jacobi_bicgstab")
        start=perf_counter()
        current,_,err=ref.solve_rows(coated_cube(fine),cp.asarray(f),max_steps=512,fallback=True)
        if not np.isfinite(err).all() or np.max(err)>1e-5:
            atomic_json(args.out/"fine_failure.json",{"original_residual_max":float(np.max(err)),"ledger":ref.stats()})
            raise ArithmeticError("Fine reference original VIE residual failed")
        clean=(cp.asarray(receivers)@current.T).get()
        rng=np.random.default_rng(20190221)
        noise=rng.normal(size=clean.shape)+1j*rng.normal(size=clean.shape)
        noise*=.10*np.linalg.norm(clean)/np.linalg.norm(noise)
        measured=(clean+noise).astype(np.complex64)
        with keys.with_suffix(".npz.part").open("wb") as stream:
            np.savez_compressed(stream,measurement=measured,clean=clean)
        keys.with_suffix(".npz.part").replace(keys)
        atomic_json(args.out/"coated_cube_observations.json",{"fine_n":60,"sources":60,"observed_rows":180,
                    "original_residual_max":float(np.max(err)),"noise_relative_frobenius":.10,
                    "wall_seconds":perf_counter()-start,"fft_ledger":ref.stats()})
        del current,ref,fine,receivers
        cp.get_default_memory_pool().free_all_blocks()

    start=perf_counter()
    n=30
    chart=Kernel3(n,side=3.)
    f,receivers=ports(chart)
    back=VectorBackend(chart,width=12,method="jacobi_fast")

    def green(columns,adjoint=False):
        return back.rows(back.greengrid(back.fields(cp.ascontiguousarray(columns.T)),adjoint=adjoint)).T

    with np.load(keys,allow_pickle=False) as reference:
        measured,clean=reference["measurement"],reference["clean"]
    block=CIEBlock(cp.asarray(f.T),cp.asarray(measured),cp.asarray(receivers),green,
                   lambda current:green(current,adjoint=True),label="300 MHz")
    fitted=solve_cie3d([block],(n,)*3,stages=PAPER_STAGES,xp=cp,bounds=None,
                       on_iterate=None,return_currents=False,wall_seconds=args.budget)
    chi=cp.asnumpy(fitted["contrast"]).reshape(n,n,n)
    true_chi=coated_cube(chart)[::3].reshape(n,n,n)
    area=abs(chi)>=.4
    nominal=abs(true_chi)>=.4
    current,_,err=back.solve_rows(np.repeat(chi.ravel(),3),cp.asarray(f),max_steps=512,fallback=True)
    predicted=(cp.asarray(receivers)@current.T).get()
    material_l2=float(np.linalg.norm(chi-true_chi)/np.linalg.norm(true_chi))
    paper_error=float(np.sqrt(np.mean(abs((chi-true_chi)/(1+true_chi))**2)))
    result={"kind":"native_cie_coated_cube","original_vie_residual_max":float(np.max(err)),
            "prediction_rel_l2_clean":float(np.linalg.norm(predicted-clean)/np.linalg.norm(clean)),
            "state_qualified":bool(np.isfinite(err).all() and np.max(err)<=1e-5),
            "contrast_rel_l2":material_l2,"paper_error_17":paper_error,
            "volume_iou":float(np.sum(area&nominal)/np.sum(area|nominal)),"threshold_abs_chi":.4,
            "stop":fitted["stop"],"stages":fitted["stages"],"wall_seconds":perf_counter()-start,
            "ledger":back.stats()}
    np.savez_compressed(args.out/"coated_cube_candidate.npz",contrast=chi,nominal=true_chi,
                        predicted=predicted)
    atomic_json(args.out/"coated_cube_cie.json",result)
    print(json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    if "BUNDLED_SOURCES" not in globals():
        main()
    else:
        with TemporaryDirectory(prefix="port-maxwell-original-cie-") as tmp:
            source=Path(tmp)
            for name,code in BUNDLED_SOURCES.items():
                (source/name).write_text(code,encoding="utf-8")
            sys.path.insert(0,str(source))
            main()
