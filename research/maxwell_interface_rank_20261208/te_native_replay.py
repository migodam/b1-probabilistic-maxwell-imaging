"""Replay each sealed TE candidate on the independent target receivers using its own native front."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from te_continuation import CONTINUATION
from te_front import Exterior, Geometry, local_exterior_receiver
from te_generate import epsilon
from te_invert import ARMS, e_shape
from te_restart import ALT, RESTART
from te_score import GATE, PORTS, fitted_material, raster_material, score_map
from te_setup import IDS, INVERSE, RESULT, SEALED, coordinates, group_from_packet
from te_setup import pixel_coeff, receivers, wave_solver


def one(ident):
    with np.load(SEALED/(ident+".npz"),allow_pickle=False) as pkt:
        sealed={name:pkt[name] for name in pkt.files}
    opts={label:group_from_packet(sealed,label) for label in PORTS}
    models={label:Exterior(opts[label]) for label in PORTS}
    voxel={}
    polys=[sealed[k] for k in sealed if k.startswith("polygon_")]
    amps=sealed["contrast"]
    ptrue=np.zeros(12)
    ptrue[[5,11][:len(polys)]]=amps
    mesh=Geometry(ptrue,False,audit_polygons=polys)
    oracle={label:{item:e_shape(models[label].assemble(mesh,ptrue,fitted,False)[0]-sealed[f"clean_{label}"])
                   for item,fitted in (("old",False),("fitted",True))} for label in PORTS}
    for label in PORTS:
        oracle[label]["fvm_mesh_gap"]=e_shape(sealed[f"clean_{label}"]-sealed[f"meshcheck_{label}"])
    xy=coordinates(256)
    truth=epsilon(polys,amps,*np.moveaxis(xy,-1,0))[0]-1.
    rows=[]
    for root,mode,arms in ((INVERSE,"primary",ARMS),(RESTART,"restart",ALT),
                           (CONTINUATION,"continuation",("fitted_oed",))):
        ends=root/ident
        for arm in arms:
            if not (ends/(arm+".npz")).exists():
                continue
            with np.load(ends/(arm+".npz"),allow_pickle=False) as frozen:
                p=frozen["parameters"]
            rec=json.loads((ends/(arm+".json")).read_text())
            material=raster_material(p) if arm.startswith("dbim") else fitted_material(p)
            _,quality=score_map(material,truth,xy,truth>0)
            row=dict(arm=arm,path=mode,fit_sigma=rec["fit_sigma"],wall_s=rec["wall_s"],cost=rec["counts"],**quality)
            if not arm.startswith("dbim"):
                geo=Geometry(p,False)
            for label in PORTS:
                if arm.startswith("dbim"):
                    if label not in voxel:
                        wave=wave_solver(opts[label])
                        wave.receiver=local_exterior_receiver(wave,*receivers(opts[label][2]))
                        voxel[label]=wave
                    pred=voxel[label].solve(pixel_coeff(p)).y
                else:
                    pred=models[label].assemble(geo,p,arm.startswith("fitted"),False)[0]
                row[label]={"raw_rms":e_shape(pred-sealed[f"noisy_{label}"]),
                            "clean_rms":e_shape(pred-sealed[f"clean_{label}"])}
            rows.append(row)
            print(ident,mode,arm,*[round(row[v]["raw_rms"],3) for v in PORTS],flush=True)
    return {"id":ident,"rows":rows,"oracle":oracle}


def main():
    for p in (INVERSE/"ALL_PREDICTIONS_SEALED.json",RESTART/"RESTARTS_SEALED.json",
              CONTINUATION/"CONTINUATION_SEALED.json"):
        if not p.exists():
            raise RuntimeError(f"{p.name} must exist before replay")
    RESULT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(one,IDS))
    (RESULT/"native_replay.json").write_text(json.dumps(dict(gate=float(GATE),objects=rows),indent=2))


if __name__=="__main__":
    main()
