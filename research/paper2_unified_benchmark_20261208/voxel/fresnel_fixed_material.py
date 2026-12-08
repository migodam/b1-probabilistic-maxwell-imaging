"""Re-solve each certified coarse Fresnel material exactly embedded on 48 cubed cells."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from fresnel import CASES, read_online
from fresnel_dbim import Calibration, FresnelDBIM, LMOptions, save_predictions
from gpu_backend import FrequencyBackends
from run_fresnel_t4 import write_json


def run(args):
    device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if "T4" not in device:
        raise RuntimeError("Use a Colab T4 for the re-solve")
    origin, z = CASES[args.case]
    frozen = args.fits/args.case/"dbim_tv24"
    seal = json.loads((frozen/"sealed_receipt.json").read_text())
    if (seal["n"],seal["case"],seal["center_z_mm"]) != (24,args.case,z):
        raise ValueError("Coarse arm locates material in a different physical frame")
    calibrator = "calibration_unit.json" if args.case == "spheres" else "calibration.json"
    calibration = Calibration.load(args.online/calibrator)
    if calibration.id != seal["calibration_id"]:
        raise ValueError("Readout must preserve the fitted calibration")
    _,_,keys = read_online(args.online,origin,calibration)
    with np.load(frozen/"material.npz",allow_pickle=False) as source:
        grid = source["material"]
    restored = grid.repeat(2,axis=1).repeat(2,axis=2).repeat(2,axis=3)
    backend = FrequencyBackends(4,"jacobi_fast",warm_ports=False,residual_refinement=True)
    model = FresnelDBIM(calibration.geometry(48,.160,center_z_m=z/1000),calibration,backend,
                       xp=cp,options=LMOptions(loss_max=0.),reciprocal=True)
    destination = args.out/args.case
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/"SEALED.json").exists():
        return
    t = perf_counter()
    try:
        waves,details = model.predict(restored,keys)
    except ArithmeticError as error:
        write_json(destination/"prediction_failure.json",{"case":args.case,"error":str(error),
                                                           "readout_seconds":perf_counter()-t})
        raise
    save_predictions(destination/"prediction.npz",keys,waves)
    write_json(destination/"SEALED.json",{"case":args.case,"coarse_n":24,"fine_n":48,"device":device,
                                         "calibration_id":calibration.id,"readout_seconds":perf_counter()-t,
                                         "per_frequency":details,
                                         "ledger":{str(k[0]):v.stats() for k,v in backend.all.items()}})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--fits",type=Path,default=Path("fresnel_fits"))
    p.add_argument("--online",type=Path,default=Path("data/iop_processed"))
    p.add_argument("--out",type=Path,default=Path("fresnel_fixed_material"))
    p.add_argument("--case",choices=("spheres","cylinder_aligned","cylinder_centered"),required=True)
    run(p.parse_args())
