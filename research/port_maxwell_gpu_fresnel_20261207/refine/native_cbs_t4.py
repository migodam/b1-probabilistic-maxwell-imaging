"""Author's MacroMax vector CBS with its own spectral curl-curl and absorber."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np


def native_residual(electric, epsilon, right, spacing, k):
    dims=(-3,-2,-1)
    symbols=np.meshgrid(*(2*np.pi*np.fft.fftfreq(n,d=spacing) for n in epsilon.shape),indexing="ij",sparse=True)
    u=np.fft.fftn(electric,axes=dims)
    norm_squared=sum(value**2 for value in symbols)
    dot=sum(value*component for value,component in zip(symbols,u))
    curl_curl=np.fft.ifftn(u*norm_squared-np.array([value*dot for value in symbols]),axes=dims)
    result=curl_curl-k*k*epsilon*electric
    # Keep the sign diagnostic explicit so the operator convention can be inspected.
    return [float(np.linalg.norm(result-sign*right)/np.linalg.norm(right)) for sign in (1,-1)]


def main():
    from kernel3 import Kernel3
    from operator_t4_study import atomic_json, inputs
    import torch

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--sources",type=int,default=16)
    parser.add_argument("--maxiter",type=int,default=1000)
    parser.add_argument("--install-dir",type=Path)
    args=parser.parse_args()
    if args.install_dir:
        args.install_dir.mkdir(parents=True,exist_ok=True)
        if not all(any(args.install_dir.glob(name+"-*.dist-info")) for name in ("macromax","coloredlogs","humanfriendly")):
            subprocess.run([sys.executable,"-m","pip","install","--no-deps","--target",str(args.install_dir),
                            "macromax==0.2.2","coloredlogs==15.0.1","humanfriendly==10.0"],check=True)
        sys.path.insert(0,str(args.install_dir))
    import macromax
    from macromax.bound import AbsorbingBound
    if "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Native Vector CBS timing requires a T4")
    macromax.backend.config(type="torch",device="cuda")
    args.out.mkdir(parents=True,exist_ok=True)
    for n,shape,eps in ((24,"double",5),(32,"shell",8)):
        out=args.out/f"macromax_n{n}.json"
        if out.is_file():
            continue
        physical=Kernel3(n,side=1.62)
        x,f=inputs(physical,1.5,shape,eps,.05,81)
        mode_indices=np.linspace(0,80,args.sources).astype(int)
        # One full vacuum wavelength of absorber outside each side of the same interior mesh.
        layer=int(np.ceil(1/physical.h))
        p=n+2*layer
        grid=macromax.Grid((p,)*3,physical.h)
        interior=(slice(layer,layer+n),)*3
        epsilon=np.ones((p,p,p),dtype=np.complex64)
        epsilon[interior]+=x[::3].reshape((n,)*3)
        absorber=AbsorbingBound(grid,thickness=physical.h*layer,
                               extinction_coefficient_function=lambda t:.7*t**2)
        eps_native=epsilon+absorber.electric_susceptibility
        warm_start=perf_counter()
        solver=macromax.Solution(grid=grid,vectorial=True,wavenumber=physical.k,epsilon=epsilon,
                                 bound=absorber,source_distribution=np.zeros((3,p,p,p),dtype=np.complex64),
                                 dtype=np.complex64)
        torch.cuda.synchronize()
        preparation_seconds=perf_counter()-warm_start
        history=[]
        for source in mode_indices:
            rhs=np.zeros((3,p,p,p),dtype=np.complex64)
            rhs[(slice(None),*interior)]=(physical.k**2*x*f[source]).reshape(n,n,n,3).transpose(3,0,1,2)
            torch.cuda.synchronize()
            start=perf_counter()
            # Direct source_distribution is the RHS of (curl curl - k² epsilon) E.
            solver.E=0
            solver.iteration=0
            solver.source_distribution=rhs
            result=solver.solve(callback=lambda item:item.iteration<args.maxiter and item.residue>1e-8)
            scattered=np.asarray(result.E,dtype=np.complex128)
            torch.cuda.synchronize()
            native_seconds=perf_counter()-start
            start=perf_counter()
            residual=native_residual(scattered,eps_native,rhs,physical.h,physical.k)
            cropped=scattered[(slice(None),*interior)].transpose(1,2,3,0).reshape(-1)
            current=x*(f[source]+cropped)
            common_original=x*f[source]-(current-x*physical.apply(current[:,None])[:,0])
            common=float(np.linalg.norm(common_original)/np.linalg.norm(x*f[source]))
            row={"source_id":int(source),"native_iterations":int(result.iteration),
                 "native_stop_correction":float(result.residue),"native_operator_rel_residual":residual[0],
                 "other_source_sign_residual":residual[1],"common_vie_rel_residual":common,
                 "native_wall_seconds":native_seconds,"verification_wall_seconds":perf_counter()-start}
            history.append(row)
            print(json.dumps({"kind":"native_cbs_source","n":n,**row},allow_nan=False),flush=True)
        atomic_json(out,{"n":n,"padded_grid":p,"absorption_layer_cells":layer,"shape":shape,"eps":eps,
                         "package":importlib.metadata.version("macromax"),"torch":torch.__version__,
                         "shared_preparation_seconds":preparation_seconds,"results":history})


if __name__=="__main__":
    if "BUNDLED_SOURCES" not in globals():
        main()
    else:
        with TemporaryDirectory(prefix="port-maxwell-native-cbs-") as tmp:
            source=Path(tmp)
            for name,code in BUNDLED_SOURCES.items():
                (source/name).write_text(code,encoding="utf-8")
            sys.path.insert(0,str(source))
            main()
