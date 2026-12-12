"""Run the isolated campaign on a single GPU. Requires an unpacked bundle."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import argparse, gc, json, platform, sys, zipfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import cupy as cp
import numpy as np
import scipy
from fresnel_dbim import (Calibration,FresnelDBIM,LMOptions,_BudgetReached,load_online,save_predictions)
from gpu_backend import FrequencyBackends
from run_fresnel_t4 import continuation_initial
from profile_metric import Profile,Split,Flip,Isotropic,Edge,Root,Average
from check_metric import test,tangent

HERE = Path(__file__).resolve().parent
IN = HERE/"inputs"
MODELS = dict(dbim=FresnelDBIM,profile=Profile,split=Split,flip=Flip,isotropic=Isotropic,edge=Edge,root=Root,avg=Average)
HI = (7500,7750,8000)


def json_out(p,data):
    tmp=p.with_suffix(".part")
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False,
                               default=lambda a:a.item())+"\n")
    tmp.replace(p)


def sync():
    cp.cuda.get_current_stream().synchronize()
    return perf_counter()


def clear():
    sync()
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()


def model(cal,cls,seconds,n=24,method="jacobi_fast"):
    factory=FrequencyBackends(16 if n==24 else 8,method,warm_ports=(n==24))
    options=LMOptions(steps=18,cg_steps=10,loss_max=0.,ridge=5e-5,
                      smoothness=1e-3,cache_fields_on_host=False,budget_seconds=max(0.,seconds))
    return cls(cal.geometry(n,.160),cal,factory,xp=cp,options=options,reciprocal=True)


def ledger(m):
    return {str(key[0]):v.stats() for key,v in m.backend_factory.all.items()}


def packet(protocol,case):
    cal=Calibration.load(IN/"calibration.json")
    if protocol=="main":
        k,y,keys=load_online(IN,case,cal)
        assert len(y)=={"target-01":28107,"target-03":28081}[case]
    else:
        with np.load(IN/(case+".npz"),allow_pickle=False) as z:
            assert set(z.files)=={"keys","waveform","design"}
            k,y,keys=z["keys"],z["waveform"],z["design"]
        assert len(k)==len(y)==1604 and len(keys)==538
        assert (k[:,0]==4000).all() and (k[:,4]==0).all()
        assert (k[:,1]!=0).all() and (k[:,3]%60!=0).all()
        assert (keys[:,0]==4000).all() and (keys[:,4]==0).all()
        assert ((keys[:,1]==0)|(keys[:,3]%60==0)).all()
    return cal,k,y,keys


def shared(folder,config,case):
    record = folder/"shared.json"
    long = config["budget"]
    if not record.exists():
        t0 = sync()
        cal,k,y,_ = packet(config["protocol"],case)
        root = model(cal,FresnelDBIM,long)
        settings = SimpleNamespace(bootstrap_grid=12,bootstrap_max_mhz=5000,
                                   refine_residual=False,coarse_seed="air",ridge=5e-5,smoothness=1e-3)
        prefix = min(45.,long/4)
        x,rec = continuation_initial(root,k,y,prefix,settings)
        elapsed = sync()-t0
        assert np.all((x>=0)&(x<=7)) and np.all(x[1]==0)
        np.savez_compressed(folder/"initial.npz",material=x)
        rec.update(initial_budget=prefix,charged_s=elapsed)
        json_out(record,rec)
        print(case,"shared",round(elapsed,3),rec["fit_stop"],flush=True)
    with np.load(folder/"initial.npz",allow_pickle=False) as z:
        x=z["material"]
    rec=json.loads(record.read_text())
    assert x.shape==(2,24,24,24) and np.all((x>=0)&(x<=7))
    return x,rec


def fit(folder,config,case,arm,initial,shared_rec):
    if (folder/"fit.json").exists():
        return
    folder.mkdir(exist_ok=True)
    limit = config["budget"]
    base = float(shared_rec["charged_s"])
    t0 = sync()
    cal,k,y,_ = packet(config["protocol"],case)
    inst = model(cal,MODELS[arm],limit-base-(sync()-t0))
    checkpoints=[]
    def keep(x,fit,event):
        elapsed = sync()-t0+base
        accepted = elapsed<limit and event["original_vie_residual_max"]<=1.e-5
        checkpoints.append(dict(x=x,wave=fit,clock=elapsed,accepted=accepted,meta=event))
        print(case,arm,event["event"],round(elapsed,3),round(event["weighted_fit_relative_l2"],6),
              "eligible",accepted,flush=True)
    try:
        sol = inst.fit(k,y,initial=initial,enforce_contract=config["protocol"]=="main",on_checkpoint=keep)
        stop,history = sol.stop_reason,sol.history
    except (ArithmeticError,_BudgetReached) as e:
        stop = "fine_initial_failure "+(str(e) or "time_elapsed")
        history = []
    wall = sync()-t0+base
    paid = [r for r in checkpoints if r["accepted"]]
    if paid:
        last = paid[-1]
        x,w,read_s = last["x"],last["wave"],last["clock"]
        rho=float(last["meta"]["original_vie_residual_max"])
        step=len(paid)-1
    else:
        x,w,read_s,rho,step = np.zeros_like(initial),np.zeros_like(y),0.,0.,-1
    assert read_s<limit and rho<=1e-5 and np.all((x>=0)&(x<=7)) and np.all(x[1]==0)
    np.savez_compressed(folder/"training.npz",keys=k,waveform=w,material=x)
    if checkpoints:
        np.savez_compressed(folder/"path.npz",x=np.stack([a["x"][0] for a in checkpoints]))
    if getattr(inst,"extra",None):
        np.savez_compressed(folder/"profile.npz",**inst.extra)
    meta = dict(case=case,arm=arm,budget=limit,fit_seconds=wall,shared_s=base,exclusive_s=wall-base,
                train_relative=float(np.linalg.norm(w-y)/np.linalg.norm(y)),count=len(y),
                calibration=cal.id,
                selected_s=read_s,rho=rho,selected_step=step,stop=stop,
                log=[{key:r[key] for key in ("clock","accepted","meta")} for r in checkpoints],
                history=history,training_ledger=ledger(inst),diagnostic=getattr(inst,"diagnostic",{}),
                memory_pool_bytes=int(cp.get_default_memory_pool().total_bytes()))
    json_out(folder/"fit.json",meta)
    print(case,arm,"fit seal",round(wall,3),"step",step,"stop",stop,flush=True)


def evaluate(folder,config,case,arm,n):
    if (folder/f"readout{n}.json").exists():
        return
    cal,_,_,design = packet(config["protocol"],case)
    with np.load(folder/"training.npz",allow_pickle=False) as z:
        x=z["material"]
    rec=json.loads((folder/"fit.json").read_text())
    if rec["selected_step"]>=0:
        with np.load(folder/"path.npz",allow_pickle=False) as z:
            assert np.array_equal(z["x"][rec["selected_step"]],x[0])
    else:
        assert not np.any(x)
    if n==48:
        assert config["protocol"]=="main"
        design=design[np.isin(design[:,0],HI)&(design[:,4]==1)]
        assert len(design)==6561
        for axis in (1,2,3):
            x=np.repeat(x,2,axis)
    t0=sync()
    attempts=[]
    for method in (("jacobi_bicgstab","jacobi_fast") if n==48 else ("jacobi_fast","jacobi_bicgstab")):
        inst=model(cal,FresnelDBIM,0,n,method)
        try:
            pred,metadata=inst.predict(x,design,enforce_contract=config["protocol"]=="main")
        except ArithmeticError as err:
            attempts.append(dict(method=method,reason=str(err),ledger=ledger(inst)))
            del inst
            clear()
        else:
            break
    else:
        json_out(folder/f"failed{n}.json",dict(attempts=attempts))
        raise ArithmeticError("Both readout backends failed the original VIE")
    elapsed=sync()-t0
    rho=max(s["original_vie_residual_max"] for s in metadata)
    assert rho<=1.e-5 and np.isfinite(pred).all()
    save_predictions(folder/f"prediction{n}.npz",design,pred)
    json_out(folder/f"readout{n}.json",dict(case=case,arm=arm,grid=n,method=method,seconds=elapsed,
             rho=rho,metadata=metadata,ledger=ledger(inst),failed_attempts=attempts))
    print(case,arm,n,"sealed",len(pred),"seconds",round(elapsed,3),"rho",rho,flush=True)


def write_results(root,archive):
    temp = archive.with_suffix(".partial")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted(root.rglob("*")):
            if f.is_file() and f.suffix in {".json",".npz"}:
                z.write(f,f.relative_to(root.parent))
    temp.replace(archive)


def main(archive):
    t0=sync()
    config=json.loads((HERE/"manifest.json").read_text())
    for key in config["files"]:
        assert (HERE/key).is_file()
    protocol=config["protocol"]
    assert protocol in {"angles","main"}
    root=HERE/"seals"/protocol
    root.mkdir(exist_ok=True,parents=True)
    if (root/"manifest.json").exists():
        assert json.loads((root/"manifest.json").read_text())==config
    else:
        json_out(root/"manifest.json",config)
    card=cp.cuda.runtime.getDeviceProperties(0)["name"]
    if isinstance(card,bytes):
        card=card.decode()
    print("Starting",protocol,card,cp.__version__,config["arms"],flush=True)
    for j,case in enumerate(config["targets"]):
        d=root/case
        d.mkdir(exist_ok=True)
        init,rec=shared(d,config,case)
        clear()
        order=config["arms"][::1 if j==0 else -1]
        for arm in order:
            fit(d/arm,config,case,arm,init,rec)
            clear()
            write_results(root,archive)
        for n in ([24,48] if protocol=="main" else [24]):
            for arm in order:
                evaluate(d/arm,config,case,arm,n)
                clear()
                write_results(root,archive)
        if not (d/"test.json").exists():
            start=sync()
            cal,k,y,_=packet(protocol,case)
            result=test(cal,k)
            result["tangent"]=tangent(cal,k,y,d/"score_only.npz",cp)
            result["seconds"]=sync()-start
            json_out(d/"test.json",result)
            print(case,"operator tests",result,flush=True)
            clear()
    elapsed=sync()-t0
    info=dict(protocol=protocol,status="sealed",device=card,cupy=cp.__version__,
              python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,
              driver=int(cp.cuda.runtime.driverGetVersion()),gpu_count=cp.cuda.runtime.getDeviceCount(),
              wall_s=elapsed,pool=int(cp.cuda.runtime.getDeviceProperties(0)["totalGlobalMem"]))
    json_out(root/"complete.json",info)
    write_results(root,archive)
    print("Complete",json.dumps(info),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    main(ap.parse_args().archive.resolve())
