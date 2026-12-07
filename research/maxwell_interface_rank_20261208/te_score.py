"""Open the held-out TE packets only after the complete prediction freeze."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from time import perf_counter

import numpy as np
from scipy.stats import chi2, ncx2

from te_setup import FVM, IDS, INVERSE, K, MATCHED, N, RESULT, SEALED, SIGMA, coordinates
from te_setup import group_from_packet, pixel_coeff, receivers, wave_solver
from te_front import Exterior, Geometry, line_parameters, local_exterior_receiver
from te_generate import epsilon
from te_invert import ARMS, e_shape
from te_restart import ALT, RESTART
from te_continuation import CONTINUATION
from te_fvm import TEFluxReference

PORTS = ("hold_port", "hold_freq")
Q95 = float(chi2.ppf(.95,20))
GATE = np.sqrt(Q95/20)
DESIRED_BIAS = .327


def fitted_material(p):
    n,b, *_ = line_parameters(p)

    def evaluate(x,y):
        x,y=np.broadcast_arrays(x,y)
        xy=np.stack((x,y),axis=-1)
        signed=((xy+1)*N/2)@n.T-b
        mask=(signed.reshape(*signed.shape[:-1],2,4)<=0).all(axis=-1)
        return (1+(mask@p[[5,11]])*((abs(x)<1)&(abs(y)<1)),)

    return evaluate


def raster_material(x):
    x = x.reshape(N,N)

    def evaluate(a,b):
        wa,wb=np.broadcast_arrays(a,b)
        ar=((wa+1)*N/2).astype(int).clip(0,N-1)
        br=((wb+1)*N/2).astype(int).clip(0,N-1)
        return (1+x[br,ar]*((abs(wa)<1)&(abs(wb)<1)),)

    return evaluate


def direct_reference(group, material, ppw=FVM[1]):
    f,theta,angle=group
    solver=TEFluxReference(ppw,k=K*f,exterior_ratio=2.5,pml_start=MATCHED[1],
                           pml_width=MATCHED[2],damping=MATCHED[3])
    fields,stats=solver.solve(material, theta,samples=13 if ppw==FVM[1] else 9)
    y=solver.receivers(fields["scattered_h"],*receivers(angle))
    return y,stats


def score_map(material, gt, xy, inside):
    out=material(*np.moveaxis(xy,-1,0))[0]-1
    err=out-gt
    return out, dict(material_rel_l2=float(np.linalg.norm(err)/np.linalg.norm(gt)),
                     target_rms=float(np.sqrt(np.mean(err[inside]**2))),
                     background_rms=float(np.sqrt(np.mean(err[~inside]**2))),
                     material_peak=float(out.max()),
                     preserved_positive_area=float(np.mean(out>.2)))


def pair_metrics(y,ref,actual,mesh):
    disc=y-ref
    recovered=ref-actual
    total=y-actual
    disp=float(2*np.vdot(disc,recovered).real/disc.size/SIGMA**2)
    b=e_shape(total)
    p=float(ncx2.cdf(Q95,20,20*b*b))
    return dict(clean_sigma=b, discrete_sigma=e_shape(disc), recovered_material_sigma=e_shape(recovered),
                repeated_reference_gap_sigma=e_shape(mesh),
                clean_sigma_squared_interaction=disp,
                numerical_identity_error=float(abs(b*b-e_shape(disc)**2-e_shape(recovered)**2-disp)),
                pass_probability_1p253_conditional_on_fine_mean=p,
                within_90pct_bias_budget=bool(b<=DESIRED_BIAS))


def score_one(job):
    ident, flavor = job
    start=perf_counter()
    parent,output_dir,arms={"primary":(INVERSE,RESULT,ARMS),
                           "restarts":(RESTART,RESULT/"restarts",ALT),
                           "continuation":(CONTINUATION,RESULT/"continuation",("fitted_oed",))}[flavor]
    folder=parent/ident
    with np.load(SEALED/(ident+".npz"),allow_pickle=False) as packet:
        sealed={key:packet[key] for key in packet.files}
    opts={view:group_from_packet(sealed,view) for view in PORTS}
    for label in PORTS:
        if sealed["clean_"+label].size!=10:
            raise ValueError("Statistical threshold requires ten independent complex channels")
    receiver={label:Exterior(opts[label]) for label in PORTS}
    voxel={}
    polys=[sealed[key] for key in sealed if key.startswith("polygon_")]
    contrast=sealed["contrast"]
    true_p=np.zeros(12)
    true_p[[5,11][:len(contrast)]]=contrast
    true_shape=Geometry(true_p,False,audit_polygons=polys)
    true_coarse={}; true_fitted={}
    for label in PORTS:
        true_coarse[label]=receiver[label].assemble(true_shape,true_p,False,False)[0]
        true_fitted[label]=receiver[label].assemble(true_shape,true_p,True,False)[0]
    oracle=dict(
        truth_retained_reference_gap={label:e_shape(sealed["meshcheck_"+label]-sealed["clean_"+label])
                                      for label in PORTS},
        old_true_material={label:e_shape(true_coarse[label]-sealed["clean_"+label]) for label in PORTS},
        new_true_material={label:e_shape(true_fitted[label]-sealed["clean_"+label]) for label in PORTS}
    )

    xy=coordinates(256)
    gt=epsilon(polys,contrast,*np.moveaxis(xy,-1,0))[0]-1
    inside=gt>0
    arrays={"truth_map":gt}
    all_rows=[]
    for arm in arms:
        begin=perf_counter()
        with np.load(folder/(arm+".npz"),allow_pickle=False) as packet:
            p=packet["parameters"]
        receipt=json.loads((folder/(arm+".json")).read_text())
        if arm.startswith("dbim"):
            material=raster_material(p)
        else:
            material=fitted_material(p)
            model=Geometry(p,False)
        image,quality=score_map(material,gt,xy,inside)
        arrays[arm+"_map"]=image
        for view in PORTS:
            if arm.startswith("dbim"):
                if view not in voxel:
                    wave=wave_solver(opts[view])
                    wave.receiver=local_exterior_receiver(wave,*receivers(opts[view][2]))
                    voxel[view]=wave
                y=voxel[view].solve(pixel_coeff(p)).y
            else:
                y=receiver[view].assemble(model,p,arm.startswith("fitted"),False)[0]
            reference,benchmark=direct_reference(opts[view],material)
            actual=sealed["clean_"+view]
            realiz=sealed["noisy_"+view]
            mesh=sealed["meshcheck_"+view]-actual
            score=pair_metrics(y,reference,actual,mesh)
            vf=e_shape(reference-actual)
            raw=e_shape(y-realiz)
            ve=e_shape(reference-realiz)
            arrays[arm+"_native_"+view]=y
            arrays[arm+"_ref_"+view]=reference
            arrays["target_"+view]=realiz
            arrays["target_clean_"+view]=actual
            row=dict(id=ident,arm=arm,view=view, raw_sigma=raw,
                     external_rescore_raw_sigma=ve, external_rescore_clean_sigma=vf,
                     native_gate_1p253=bool(raw<=GATE), native_gate_3=bool(raw<=3),
                     external_gate_1p253=bool(ve<=GATE), external_gate_3=bool(ve<=3),
                     fit_sigma=receipt["fit_sigma"], inversion_wall_s=receipt["wall_s"],
                     continuation_first_stage_wall_s=receipt.get("base_stage_wall_s",0.),
                     continuation_first_stage_cost=receipt.get("base_stage_cost"),
                     fitted_guarded_reference_gap_le_p1=bool(e_shape(mesh)<=.1),
                     fit_cost=receipt["counts"],
                     evaluation_wall_s=benchmark["wall_seconds"], **quality, **score)
            all_rows.append(row)
        print(ident,arm,
              [f"{r['view']}={r['raw_sigma']:.3f} / ref {r['external_rescore_raw_sigma']:.3f}"
               for r in all_rows[-2:]],"L2",f"{quality['material_rel_l2']:.3f}",
              "scoring wall",f"{perf_counter()-begin:.1f}", flush=True)
    np.savez_compressed(output_dir/(ident+".npz"),**arrays)
    output={"id":ident,"oracle":oracle,"wall_s":perf_counter()-start,"rows":all_rows}
    (output_dir/(ident+".json")).write_text(json.dumps(output,ensure_ascii=False,indent=2))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--restarts",action="store_true")
    modes.add_argument("--continuation",action="store_true")
    args=parser.parse_args()
    if not (INVERSE/"ALL_PREDICTIONS_SEALED.json").exists():
        raise RuntimeError("All four six-arm prediction manifests must exist before held-out scoring")
    if args.restarts and not (RESTART/"RESTARTS_SEALED.json").exists():
        raise RuntimeError("Initialization intervention must be sealed before its score")
    if args.continuation and not (CONTINUATION/"CONTINUATION_SEALED.json").exists():
        raise RuntimeError("Frequency continuation must be sealed before its score")
    flavor="restarts" if args.restarts else "continuation" if args.continuation else "primary"
    target = RESULT if flavor=="primary" else RESULT/flavor
    target.mkdir(exist_ok=True, parents=True)
    cohort = IDS
    if args.restarts:
        cohort=[ident for ident in IDS if (RESTART/ident/"seed.json").exists()]
    elif args.continuation:
        cohort=json.loads((CONTINUATION/"CONTINUATION_SEALED.json").read_text())["ids"]
    active=[(ident,flavor) for ident in cohort if not (target/(ident+".json")).exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item in pool.map(score_one,active):
            print("Scored",item["id"],flush=True)
    final=[json.loads((target/(ident+".json")).read_text()) for ident in cohort]
    (target/"results.json").write_text(json.dumps(dict(gate=float(GATE),objects=final),ensure_ascii=False,indent=2))
    rows=[r for q in final for r in q["rows"]]
    if rows:
        with (target/"results.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
