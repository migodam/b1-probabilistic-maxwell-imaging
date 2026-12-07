"""Compare the GPU voxel model against a standard-only coupled-sphere solution."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


def sphere_fraction(geometry):
    points = geometry.points
    fraction = np.zeros(len(points))
    offsets = ((np.arange(6)+.5)/6-.5) * geometry.h
    for x in offsets:
        for y in offsets:
            for z in offsets:
                r = points + (x,y,z)
                near_x = abs(r[:,0])-.025
                fraction += near_x**2 + r[:,1]**2 + r[:,2]**2 <= .025**2
    return fraction.reshape((geometry.n,)*3) / len(offsets)**3


def main():
    import cupy as cp
    from fresnel_dbim import Calibration, FresnelPorts
    from gpu_backend import FrequencyBackends

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--calibration",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--grid",nargs="+",type=int,default=(24,32,48))
    parser.add_argument("--frequencies",nargs="+",type=int,default=(6000,8000))
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    calibration = Calibration.load(args.calibration)
    if not calibration.id.startswith("TwoSpheres-"):
        raise ValueError("Use only the designated TwoSpheres standard")

    with np.load(args.reference,allow_pickle=False) as reference:
        for n in args.grid:
            geometry = calibration.geometry(n,.160)
            chi = cp.asarray(1.6*sphere_fraction(geometry),dtype=cp.float32)
            backends = FrequencyBackends(16,"jacobi_bicgstab",warm_ports=False)
            for f in args.frequencies:
                path = args.out/f"twospheres_n{n}_{f}.json"
                if path.is_file():
                    continue
                start = perf_counter()
                angles = reference[f"keys_{f}"]
                expected = reference[f"physical_{f}"]
                length = len(angles)
                keys = np.column_stack((np.full(2*length,f),np.tile(angles,(2,1)),
                                        np.repeat((0,1),length)))
                ports = FresnelPorts(geometry,keys,cp,np.complex64)
                backend = backends(f,geometry)
                result = ports.physical(chi,backend)
                values = cp.asnumpy(result.waveform).reshape(2,length).T
                rows = reference[f"held_{f}"]
                errors = np.linalg.norm(values-expected,axis=0)/np.linalg.norm(expected,axis=0)
                held = np.linalg.norm(values[rows]-expected[rows],axis=0)/np.linalg.norm(expected[rows],axis=0)
                item = {"kind":"two_spheres_gpu_forward","n":n,"frequency_MHz":f,
                        "complex_rel_l2_vs_multipole_pp_tp":errors.tolist(),
                        "held_rel_l2_vs_multipole_pp_tp":held.tolist(),
                        "original_vie_residual_max":result.residual_max,
                        "wall_seconds":perf_counter()-start,"stats":backend.stats()}
                with (path.with_suffix(".npz.part")).open("wb") as stream:
                    np.savez_compressed(stream,keys=keys,voxel_wave=values)
                path.with_suffix(".npz.part").replace(path.with_suffix(".npz"))
                path.with_suffix(".json.part").write_text(json.dumps(item,allow_nan=False)+"\n")
                path.with_suffix(".json.part").replace(path)
                print(json.dumps(item),flush=True)
            del backends
            cp.get_default_memory_pool().free_all_blocks()


if __name__=="__main__":
    if "BUNDLED_SOURCES" not in globals():
        main()
    else:
        with TemporaryDirectory(prefix="port-maxwell-standard-") as tmp:
            source=Path(tmp)
            for name, code in BUNDLED_SOURCES.items():
                (source/name).write_text(code,encoding="utf-8")
            sys.path.insert(0,str(source))
            main()
