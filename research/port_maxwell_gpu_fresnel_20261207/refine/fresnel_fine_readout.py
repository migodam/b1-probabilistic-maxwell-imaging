"""Evaluate sealed 24^3 materials on a 48^3 forward grid for the three blind TP tones."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


def main():
    import cupy as cp
    from fresnel_dbim import Calibration,FresnelDBIM,load_online,save_predictions
    from gpu_backend import FrequencyBackends

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed",type=Path,required=True)
    parser.add_argument("--online",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    view="iop_processed"
    online=args.online/view
    cal=Calibration.load(online/"calibration.json")
    opts=list(product(("target-01","target-02","target-03"),("dbim","cie","chaumet","dbim_continuation")))
    for target,arm in opts:
        source=args.sealed/view/target/arm
        if not (source/"sealed_receipt.json").is_file():
            raise RuntimeError(f"Complete the current Fresnel seals before the fine readout: {target}/{arm}")
    for target,arm in opts:
        source=args.sealed/view/target/arm
        output=args.out/target/arm
        output.mkdir(parents=True,exist_ok=True)
        seal=output/"sealed_receipt.json"
        if seal.is_file():
            continue
        receipt=json.loads((source/"sealed_receipt.json").read_text())
        if receipt["calibration_id"]!=cal.id or receipt["n"]!=24:
            raise ValueError("Fine readout requires the frozen 24³ candidate and the same calibration")
        _,_,request=load_online(online,target,cal)
        keys=request[np.isin(request[:,0],(7500,7750,8000)) & (request[:,4]==1)]
        with np.load(source/"material.npz",allow_pickle=False) as arrays:
            material=arrays["material"]
        for axis in (1,2,3):
            material=np.repeat(material,2,axis=axis)
        start=perf_counter()
        factory=FrequencyBackends(width=8,method="jacobi_bicgstab",warm_ports=False)
        center_z_mm=receipt.get("center_z_mm",0.)
        geometry=cal.geometry(48,receipt["width_mm"]/1000,center_z_m=center_z_mm/1000)
        model=FresnelDBIM(geometry,cal,factory,xp=cp,reciprocal=True)
        pred,metadata=model.predict(material,keys)
        save_predictions(output/"prediction.npz",keys,pred)
        report={"view":view,"target":target,"arm":arm,"original_grid":24,"forward_grid":48,"center_z_mm":center_z_mm,
                "calibration_id":cal.id,"wall_seconds":perf_counter()-start,"prediction_metadata":metadata,
                "ledger":{str(key[0]):provider.stats() for key,provider in factory.all.items()}}
        partial=seal.with_suffix(".part")
        partial.write_text(json.dumps(report,allow_nan=False)+"\n")
        partial.replace(seal)
        print(json.dumps({"kind":"fine_readout_closed",**report}),flush=True)
        del model,factory
        cp.get_default_memory_pool().free_all_blocks()


if __name__=="__main__":
    if "BUNDLED_SOURCES" not in globals():
        main()
    else:
        with TemporaryDirectory(prefix="port-maxwell-fine-readout-") as tmp:
            folder=Path(tmp)
            for name,code in BUNDLED_SOURCES.items():
                (folder/name).write_text(code,encoding="utf-8")
            sys.path.insert(0,str(folder))
            main()
