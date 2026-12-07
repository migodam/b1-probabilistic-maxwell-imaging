"""Fit legal Fresnel PP packets and seal complex predictions on the T4."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

for env in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env]="1"

import cupy as cp
import numpy as np


def write_json(path, report):
    pending = path.with_name(path.name + ".part")
    pending.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False) + "\n")
    pending.replace(path)


def save_material(path, material):
    pending = path.with_name(path.name + ".part")
    with pending.open("wb") as f:
        np.savez_compressed(f, material=material, epsilon_real=1+material[0], loss_at_6_ghz=material[1])
    pending.replace(path)


def fit_cie(model, keys, observed, output, deadline):
    from cie3d import solve_cie3d, fresnel_cie_block
    from fresnel_dbim import FresnelPorts

    n=model.geometry.n
    best={"material":np.zeros((2,n,n,n),dtype=np.float32),
          "cost":float(np.linalg.norm(observed)), "audit":[]}

    def candidate(contrast, event):
        step=event["step"]
        if step not in (1,2,3,5) and step%5:
            return
        if perf_counter() >= deadline:
            return
        estimate=np.stack((cp.asnumpy(contrast.real).reshape(n,n,n),np.zeros((n,n,n),dtype=np.float32)))
        audit_start=perf_counter()
        try:
            verified, detail=model.predict(estimate,keys,enforce_contract=False)
        except ArithmeticError as error:
            best["audit"].append({"step":step,"status":"state_residual_rejected","reason":str(error),
                                  "audit_seconds":perf_counter()-audit_start})
            return
        seconds=perf_counter()-audit_start
        rms=float(np.linalg.norm(verified-observed))
        paid = perf_counter() <= deadline
        improved = paid and rms<best["cost"]
        best["audit"].append({"step":step,"status":"accepted" if improved else "rejected",
                              "fit_relative_l2":rms/np.linalg.norm(observed),
                              "audit_seconds":seconds,"completed_in_budget":paid})
        if improved:
            best.update(material=estimate,cost=rms)
            save_material(output/"checkpoint_material.npz",estimate)
            write_json(output/"checkpoint_receipt.json",best["audit"][-1])

    blocks=[]
    for f in np.unique(keys[:,0]):
        pos=np.flatnonzero(keys[:,0]==f)
        ports=FresnelPorts(model.geometry,keys[pos],cp,np.complex64)
        backend=model.backend(int(f))
        blocks.append(fresnel_cie_block(ports,observed[pos],model.calibration.by_frequency[int(f)],
                                        backend.greengrid,
                                        lambda arr, solver=backend: solver.greengrid(arr,adjoint=True)))
    remaining=deadline-perf_counter()
    if remaining<=0:
        return best["material"], {"stop_reason":"wall_in_operator_preparation",
                                  "audit":best["audit"],"final_training_rel_l2":1.0}, np.zeros_like(observed)

    result=solve_cie3d(blocks,(n,n,n),xp=cp,bounds=((0.,7.),(0.,0.)),wall_seconds=remaining,
                       on_iterate=candidate,host_coefficients=True,return_currents=False)
    receipt={"stop_reason":result["stop"],"cie_timed_receipt":result["history"],
             "cie_stages":result["stages"],"cie_frequencies":result["frequencies"],
             "audit":best["audit"], "final_training_rel_l2":best["cost"]/np.linalg.norm(observed)}
    return best["material"],receipt,None


def choose_coarse_seed(model, keys, observed, deadline):
    """Compare simple radial seeds with air using the lowest fit-only frequency."""
    selected = keys[:, 0] == min(keys[:, 0])
    low_keys, low_observed = keys[selected], observed[selected]
    geometry = model.geometry
    distance = np.linalg.norm(geometry.points - (0., 0., geometry.center_z_m), axis=1)
    shape = (geometry.n,) * 3
    observed_norm = float(np.linalg.norm(low_observed))
    best, best_error = None, observed_norm
    trials = []
    for radius_fraction in (1.5/12, 2.5/12, 3.5/12):
        radius_m = geometry.width_m * radius_fraction
        fraction = np.clip(.5 + (radius_m - distance) / geometry.h, 0, 1).reshape(shape)
        for contrast in (1., 2., 3.):
            if perf_counter() >= deadline:
                return best, trials
            material = np.zeros((2, *shape), dtype=np.float32)
            material[0] = contrast * fraction
            trial = {"radius_mm": 1000*radius_m, "contrast": contrast,
                     "frequency_MHz": int(low_keys[0, 0])}
            try:
                waveform, audit = model.predict(material, low_keys, enforce_contract=False)
                error = float(np.linalg.norm(waveform - low_observed))
                trial["original_vie_residual_max"] = audit[0]["original_vie_residual_max"]
                trial["fit_relative_l2"] = error / observed_norm
                if error < best_error and perf_counter() < deadline:
                    best, best_error = material, error
            except ArithmeticError as failure:
                trial["failure"] = str(failure)
            trials.append(trial)
    return best, trials


def continuation_initial(model,keys,observed,budget,settings):
    """Fit only permitted low-band rows on a small grid before the full audit."""
    from dataclasses import replace
    from scipy.ndimage import zoom
    from fresnel_dbim import FresnelDBIM, LMOptions, _BudgetReached
    from gpu_backend import FrequencyBackends

    admitted=keys[:,0]<=settings.bootstrap_max_mhz
    geometry=replace(model.geometry,n=settings.bootstrap_grid)
    factory=FrequencyBackends(16,"jacobi_fast",residual_refinement=settings.refine_residual)
    coarse=FresnelDBIM(geometry,model.calibration,factory,xp=cp,reciprocal=True,
                       options=LMOptions(steps=18,cg_steps=10,loss_max=0.,ridge=settings.ridge,
                                         smoothness=settings.smoothness,budget_seconds=budget))
    start=perf_counter()
    seed, trials = None, []
    if settings.coarse_seed == "radial_grid":
        seed, trials = choose_coarse_seed(coarse, keys[admitted], observed[admitted], start + budget / 2)
        coarse.options = replace(coarse.options, budget_seconds=max(0., start + budget - perf_counter()))
    seed_rejection = None
    try:
        fit=coarse.fit(keys[admitted],observed[admitted],initial=seed,enforce_contract=False)
    except (ArithmeticError, _BudgetReached) as failure:
        if seed is None:
            raise
        seed_rejection = str(failure) or "time_budget_in_seeded_original_audit"
        coarse.options = replace(coarse.options, budget_seconds=max(0., start + budget - perf_counter()))
        fit=coarse.fit(keys[admitted],observed[admitted],enforce_contract=False)
    ratio=model.geometry.n/geometry.n
    initial=fit.material if ratio==1 else zoom(fit.material,(1,ratio,ratio,ratio),order=1)
    log={"grid":geometry.n,"fit_MHz":np.unique(keys[admitted,0]).tolist(),"wall_seconds":perf_counter()-start,
         "fit_stop":fit.stop_reason,"history":fit.history,"seed_trials":trials,"seed_rejection":seed_rejection,
         "mvp_ledger":{str(k[0]):v.stats() for k,v in factory.all.items()}}
    return initial,log


def main():
    from fresnel_dbim import Calibration, FresnelDBIM, LMOptions, _BudgetReached, load_online, save_predictions
    from gpu_backend import FrequencyBackends
    from chaumet_cg import fit_chaumet_cg, CGOptions

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("blind_online"))
    parser.add_argument("--output",type=Path,default=Path("fresnel_t4_sealed"))
    parser.add_argument("--observation",choices=("raw_difference","iop_processed"))
    parser.add_argument("--target",choices=("target-01","target-02","target-03"))
    parser.add_argument("--arm",choices=("dbim","cie","chaumet","dbim_plain","dbim_continuation"))
    parser.add_argument("--n",type=int,default=24)
    parser.add_argument("--budget",type=float,default=150.)
    parser.add_argument("--center-z-mm",type=float,default=0.,help="Translate the inversion box vertically in the fixed scanner frame")
    parser.add_argument("--coarse-seed",choices=("air","radial_grid"),default="air")
    parser.add_argument("--bootstrap-grid",type=int,choices=(12,24),default=12)
    parser.add_argument("--bootstrap-max-mhz",type=int,choices=(4000,4250,4500,4750,5000),default=5000)
    parser.add_argument("--refine-residual",action="store_true",help="Retry near-gate states with the FP64 original defect")
    parser.add_argument("--solver",default="jacobi_recycle",
                        choices=("jacobi_recycle","jacobi_bicgstab","jacobi_fast","fourier_adapt","passive_recycle"))
    parser.add_argument("--ridge",type=float,default=5e-5)
    parser.add_argument("--smoothness",type=float,default=1e-3)
    args=parser.parse_args()

    targets=(args.target,) if args.target else ("target-01","target-02","target-03")
    views=(args.observation,) if args.observation else ("iop_processed","raw_difference")
    args.output.mkdir(exist_ok=True,parents=True)
    device=cp.cuda.runtime.getDeviceProperties(0)["name"]
    device=device.decode() if isinstance(device,bytes) else device
    for view in views:
        calibration=Calibration.load(args.data/view/"calibration.json")
        geometry=calibration.geometry(args.n,.160,center_z_m=args.center_z_mm/1000)
        for ordinal,target in enumerate(targets):
            rotation=("dbim","cie","chaumet")
            shift=ordinal % len(rotation)
            arms=(args.arm,) if args.arm else rotation[shift:]+rotation[:shift]
            for arm in arms:
                output=args.output/view/target/arm
                seal=output/"sealed_receipt.json"
                if seal.is_file():
                    saved=json.loads(seal.read_text())
                    frozen = (saved.get("calibration_id"), saved["n"], saved["budget_s"],
                              saved.get("center_z_mm",0.), saved.get("coarse_seed","air"),
                              saved.get("bootstrap_grid",12), saved.get("bootstrap_max_mhz",5000),
                              saved.get("refine_residual",False))
                    if frozen != (calibration.id,args.n,args.budget,args.center_z_mm,args.coarse_seed,
                                  args.bootstrap_grid,args.bootstrap_max_mhz,args.refine_residual):
                        raise ValueError("Use a new results directory after changing calibration, grid, budget or initialization")
                    continue
                started=perf_counter()
                output.mkdir(exist_ok=True,parents=True)
                keys,y,design=load_online(args.data/view,target,calibration)
                method="plain" if arm=="dbim_plain" else args.solver
                factory=FrequencyBackends(width=16,method=method,warm_ports=arm!="dbim_plain",
                                         residual_refinement=args.refine_residual)
                model=FresnelDBIM(geometry,calibration,factory,xp=cp,options=LMOptions(
                    steps=18,cg_steps=10,loss_max=0.,cache_fields_on_host=False,
                    ridge=args.ridge,smoothness=args.smoothness,
                    budget_seconds=max(0.,args.budget-(perf_counter()-started))), reciprocal=arm!="dbim_plain")
                tag={"view":view,"target":target,"arm":arm,"n":args.n,"width_mm":160,"budget_s":args.budget,
                     "center_z_mm":args.center_z_mm,"coarse_seed":args.coarse_seed,
                     "bootstrap_grid":args.bootstrap_grid,"bootstrap_max_mhz":args.bootstrap_max_mhz,
                     "refine_residual":args.refine_residual,
                     "calibration_id":calibration.id,
                     "fit_channels":len(y),"prediction_channels":len(design),"state_solver":method,
                     "double_precision_audit":"T4 original dyadic convolution",
                     "ridge":args.ridge,"smoothness":args.smoothness}
                print(json.dumps({"kind":"fresnel_fit_start",**tag}),flush=True)
                def keep(material, fit, event):
                    save_material(output/"checkpoint_material.npz",material)
                    write_json(output/"checkpoint_receipt.json",event)

                prefix=None
                if arm=="dbim_continuation":
                    from dataclasses import replace
                    initial,prefix=continuation_initial(model,keys,y,min(45.,args.budget/4),args)
                    model.options=replace(model.options,budget_seconds=max(0.,started+args.budget-perf_counter()))
                    try:
                        fitted=model.fit(keys,y,on_checkpoint=keep,initial=initial)
                    except (ArithmeticError, _BudgetReached) as failure:
                        prefix["fine_initial_rejected"]=str(failure) or "time_budget_in_seeded_original_audit"
                        model.options=replace(model.options,budget_seconds=max(0.,started+args.budget-perf_counter()))
                        fitted=model.fit(keys,y,on_checkpoint=keep)
                if arm in ("dbim","dbim_plain","chaumet","dbim_continuation"):
                    if arm!="dbim_continuation":
                        fitted=(model.fit(keys,y,on_checkpoint=keep) if arm in ("dbim","dbim_plain") else
                            fit_chaumet_cg(model,keys,y,on_checkpoint=keep,
                                           options=CGOptions(steps=200,trials_per_step=6)))
                    material=fitted.material
                    train_rel=float(np.linalg.norm(fitted.fit_waveform-y)/np.linalg.norm(y))
                    receipt={"stop_reason":fitted.stop_reason,"history":fitted.history,
                             "final_training_rel_l2":train_rel}
                    if prefix is not None:
                        receipt["coarse_frequency_prefix"]=prefix
                else:
                    material,receipt,_=fit_cie(model,keys,y,output,started+args.budget)
                cp.cuda.get_current_stream().synchronize()
                fit_seconds=perf_counter()-started
                stats_before={str(k[0]):v.stats() for k,v in factory.all.items()}
                if prefix is not None:
                    stage_prefix=f"n{prefix['grid']}_"
                    stats_before.update({stage_prefix+k:v for k,v in prefix["mvp_ledger"].items()})
                save_material(output/"material.npz",material)
                print(json.dumps({"kind":"fresnel_fit_finished",**tag,"fit_s":fit_seconds,
                                  "fit_rel_l2":receipt["final_training_rel_l2"]}),flush=True)
                try:
                    pred, scoring_metadata=model.predict(material,design)
                    save_predictions(output/"prediction.npz",design,pred)
                except ArithmeticError as err:
                    write_json(output/"prediction_failure.json",{**tag,"reason":str(err),"fit_s":fit_seconds,
                                                              "fit_receipt":receipt,"fit_mvp_ledger":stats_before})
                    print(json.dumps({"kind":"fresnel_prediction_failed",**tag,"reason":str(err)}),flush=True)
                else:
                    total_ledger={str(k[0]):v.stats() for k,v in factory.all.items()}
                    if prefix is not None:
                        total_ledger.update({stage_prefix+k:v for k,v in prefix["mvp_ledger"].items()})
                    write_json(seal,{**tag,"fit_s":fit_seconds,"total_s":perf_counter()-started,
                                    "fit_receipt":receipt,"prediction_metadata":scoring_metadata,
                                    "fit_mvp_ledger":stats_before,
                                    "overall_mvp_ledger":total_ledger,
                                    "device":device})
                    print(json.dumps({"kind":"fresnel_pred_sealed",**tag,"total_s":perf_counter()-started,
                                      "fit_rel_l2":receipt["final_training_rel_l2"]}),flush=True)
                del model,factory
                cp.get_default_memory_pool().free_all_blocks()


if __name__=="__main__":
    if "BUNDLED_SOURCES" not in globals():
        main()
    else:
        with TemporaryDirectory(prefix="port-maxwell-fresnel-blind-") as tmp:
            source=Path(tmp)
            for name, code in BUNDLED_SOURCES.items():
                (source/name).write_text(code,encoding="utf-8")
            sys.path.insert(0,str(source))
            main()

