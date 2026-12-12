"""Six serial Fresnel replays. Only anonymous training data and instrument are available here."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name]="1"
import argparse
from pathlib import Path
import json,platform,sys,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fresnel"))
import pair as p
from pair import np,torch,clock,sync,emit,read,WIDTH
from scipy.ndimage import convolve1d
TARGETS=p.TARGETS
ARMS=("C","B","D")
ORDER=[(t,a) for t,arms in zip(TARGETS,(ARMS,ARMS[::-1])) for a in arms]
DEADLINE=210.
FIT=198.
TONES=(7500,7750,8000)
WORK=p.PROJECT/".artifacts"/HERE.parent.name/HERE.name


class Fixed:
    """One locally constant weighted fit. Reuse the same gain, mass clamp and edge blend as B."""
    def __init__(self):
        self.last={}

    @staticmethod
    def blur(z):
        out=z
        for axis in range(3):
            out=convolve1d(out,[.25,.5,.25],axis=axis,mode="nearest")
        return out

    @torch.no_grad()
    def prox(self,x):
        start=clock()
        z=torch.as_tensor(x,dtype=torch.float32).clone().flatten().clamp(0.,7.)
        scale=z.amax().clamp_min(.05)
        u=z/scale
        w=1+2*u
        w=(w/w.sum()).reshape(x.shape).numpy()
        pred=self.blur(w*z.reshape(x.shape).numpy())/self.blur(w)
        fitted=torch.from_numpy(pred).flatten().clamp(0.,7.)
        fitted=(fitted*(z.sum()/fitted.sum().clamp_min(1e-12)).clamp(.5,2.)).clamp(0.,7.)
        cube=u.reshape(x.shape)
        edge=torch.zeros_like(cube)
        for i in range(3):
            d=cube.diff(dim=i).square()
            edge.narrow(i,0,cube.size(i)-1).add_(d)
            edge.narrow(i,1,cube.size(i)-1).add_(d)
        mix=.12+.48/(1+edge.flatten()/(6*.15**2))
        y=(z+mix*(fitted-z)).clamp(0.,7.)
        if not torch.isfinite(y).all():
            raise ArithmeticError("non-finite weighted local estimate")
        self.last=dict(steps=0,parameters=0,kind="fixed_binomial",device="cpu",
                       displacement=float(torch.linalg.vector_norm(y-z)),
                       relative_displacement=float(torch.linalg.vector_norm(y-z)/
                                                   torch.linalg.vector_norm(z).clamp_min(1e-12)),
                       blend_mean=float(mix.mean()))
        out=y.reshape(x.shape).numpy().astype(x.dtype)
        self.last["seconds"]=clock()-start
        return out


class TimedStage(p.Stage):
    """Retain the earlier LM and prior-filter arithmetic. Only time checks and D are new."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.deadline=self.start+FIT
        if self.arm=="D":self.prior=Fixed()

    def reserve(self,event,retry=False):
        seen=[(step,t) for step in self.trace for t in step["trials"]
              if t.get("ntones")==len(self.parts)]
        times=[t["audit_s"] for step,t in seen]
        directions=[t["elapsed_s"]-s["start_s"] for s,t in seen
                    if "start_s" in s and t.get("attempt")==0]
        ref=times if retry or not directions else directions
        guess=.80*min(ref) if ref else 0.
        now=clock()-self.start
        event.update(start_s=now,remaining_s=FIT-now,estimate_s=guess,
                     estimate_source="audit" if retry or not directions else "first_trial")
        if guess>0 and FIT-now<guess:
            event["forecast_stop"]=True
            raise p.Timeout("forecast_retry" if retry else "forecast_direction")

    def direction(self,x,states,r,mu,log):
        self.reserve(log)
        update,mu=super().direction(x,states,r,mu,log)
        if update is None:return None,mu
        def call(mu,attempt,event):
            if attempt:self.reserve(event,retry=True)
            try:
                return update(mu,attempt,event)
            finally:
                if self.arm=="D" and event.get("kind")=="INR":
                    event["kind"]="fixed"
                    event["fixed"]=event.pop("inr")
        return call,mu


def tpkeys(keys):
    sel=(keys[:,4]==1)&np.isin(keys[:,0],TONES)
    rows=keys[sel]
    assert rows.shape==(6561,5)
    return rows


def fsync(path):
    with path.open("rb") as f:os.fsync(f.fileno())


def primary_wave(out,leaf,cal,design,x,start):
    """Compute PP auxiliaries for the frozen TP leakage. No observed TP is read."""
    tick,cpu=clock(),time.process_time()
    keys=tpkeys(design)
    geometry=cal.geometry(24,WIDTH)
    pred=np.empty(len(keys),complex)
    reports=[]
    for f in TONES:
        t=clock()
        ix=np.flatnonzero(keys[:,0]==f)
        assert len(ix)==2187
        query=keys[ix]
        aux=query.copy()
        aux[:,4]=0
        unique,inv=np.unique(np.vstack((query,aux)),axis=0,return_inverse=True)
        a,b=np.split(inv.ravel(),2)
        eng=p.Frequency(geometry,cal,unique)
        _,_,wave,res=eng.audit(x)
        pred[ix]=eng.inst.map_wave(wave[a],query[:,4],wave[b])
        sync()
        reports.append(dict(f=f,n=len(ix),max_residual=res,counts=eng.count,
                            completed_s=clock()-start,seconds=clock()-t))
        del eng
    path=out/leaf
    p.save_predictions(path,keys,pred)
    fsync(path)
    sync()
    end=clock()
    return dict(total_s=end-start,seconds=end-tick,cpu_s=time.process_time()-cpu,
                finite=bool(np.isfinite(pred).all()),n=len(pred),tones=reports)


def armwork(out,online,target,arm):
    if (out/"strict.json").is_file():return
    out.mkdir(parents=True,exist_ok=True)
    sync()
    start,cpu,epoch=clock(),time.process_time(),time.time()
    before=p.memory()
    cal=p.Calibration.load(online/"calibration.json")
    keys,y,design=p.load_online(online,target,cal)
    assert np.isfinite(y).all() and len(np.unique(keys[:,0]))==13
    low=keys[:,0]<=5000
    coarse=p.Stage(12,cal,keys[low],y[low],start,arm,out,"cpu")
    x0,_,log0=coarse.solve(cpu)
    np.savez(out/"coarse.npz",x=x0)
    del coarse
    p.release()
    seed=p.project(p.zoom(x0,2,order=1))
    stamp=clock()
    fine=TimedStage(24,cal,keys,y,start,arm,out,"cpu")
    fine.cost["build_s"]=clock()-stamp
    x,wave,log=fine.solve(cpu,seed)
    sync()
    fit_s=clock()-start
    fit_cpu=time.process_time()-cpu
    if arm=="D":
        log["timing"]["fixed_s"]=log["timing"].pop("neural_s")
        log["calls"]["fixed"]=log["calls"].pop("inr")
    log["stop"]=log["stop"].replace("deadline_forecast","forecast")
    last=log["accepted"][-1]
    # Freeze the one allowed endpoint, including the last completed legal fit.
    np.savez(out/"fit.npz",x=x,keys=keys,waveform=wave)
    fsync(out/"fit.npz")
    del fine
    p.release()
    ready=clock()-start
    waveinfo=primary_wave(out,"primary.npz",cal,design,x,start)
    total=waveinfo["total_s"]
    charged=time.process_time()-cpu
    fit_ok=(last["step"]>0 and last["elapsed_s"]<=FIT and last["max_residual"]<=1.e-5)
    signal_ok=(waveinfo["finite"] and waveinfo["n"]==6561 and
               max(t["max_residual"] for t in waveinfo["tones"])<=1.e-5)
    report=dict(target=target,arm=arm,start_epoch=epoch,budget_s=DEADLINE,fit_limit_s=FIT,
                calibration_id=cal.id,fit_s=fit_s,fit_cpu_s=fit_cpu,ready_s=ready,total_s=total,
                total_cpu_s=charged,fit_late_s=max(0.,fit_s-FIT),late_s=max(0.,total-DEADLINE),
                fit_ok=fit_ok,signal_ok=signal_ok,eligible=fit_ok and signal_ok and total<=DEADLINE,
                nfit=len(y),coarse=log0,fine=log,primary=waveinfo,primary_step=last["step"],
                start_resources=before,resources=p.memory())
    emit(out/"strict.json",report)
    print("PRIMARY",target,arm,report["eligible"],round(fit_s,3),round(total,3),
          last["step"],log["stop"],flush=True)


def diagnose(base,online,target):
    reports={a:read(base/target/a/"strict.json") for a in ARMS}
    common=min(r["primary_step"] for r in reports.values())
    for arm in ARMS:
        out=base/target/arm
        if (out/"diagnostic.json").exists():continue
        step=reports[arm]["primary_step"]
        # All primary endpoint scores are still unavailable at this stage.
        full=p.predict(online,out,target,step)
        with np.load(out/f"held{step:02d}.npz") as held,np.load(out/"primary.npz") as endpoint:
            k=held["keys"]
            sel=(k[:,4]==1)&np.isin(k[:,0],TONES)
            assert np.array_equal(k[sel],endpoint["keys"])
            gap=np.linalg.norm(held["waveform"][sel]-endpoint["waveform"])/max(
                1.e-30,np.linalg.norm(endpoint["waveform"]))
        post=None
        if common!=step:
            t=clock()
            cal=p.Calibration.load(online/"calibration.json")
            with np.load(online/f"{target}_predict_keys.npz") as d:design=d["keys"]
            with np.load(out/f"step{common:02d}.npz") as trial:x=trial["x"]
            post=primary_wave(out,"common.npz",cal,design,x,t)
        emit(out/"diagnostic.json",dict(target=target,arm=arm,step=step,common=common,
             full=full,common_extra=post,relative_tp_replay=float(gap)))
        print("POST",target,arm,step,common,"gap",float(gap),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online",type=Path,default=p.DEFAULT_ONLINE)
    parser.add_argument("--work",type=Path,default=WORK)
    args=parser.parse_args()
    base=args.work
    base.mkdir(parents=True,exist_ok=True)
    if (base/"all_sealed.json").exists():return
    started=time.time()
    p.setup("cpu")
    assert torch.get_num_threads()==torch.get_num_interop_threads()==1
    env=dict(device="cpu",processor=platform.machine(),os=platform.platform(),python=platform.python_version(),
             numpy=np.__version__,torch=torch.__version__,scipy=p.scipy.__version__,logical_cores=os.cpu_count(),
             threads=torch.get_num_threads(),interop=torch.get_num_interop_threads())
    if Path("/proc/cpuinfo").exists():
        env["cpu_model"]=next(r.split(":",1)[1].strip() for r in Path("/proc/cpuinfo").read_text().splitlines()
                              if r.startswith("model name"))
    emit(base/"device.json",env)
    for target,arm in ORDER:
        armwork(base/target/arm,args.online,target,arm)
        p.release()
    summaries=[]
    for target,arm in ORDER:
        r=read(base/target/arm/"strict.json")
        summaries.append({k:r[k] for k in ("target","arm","primary_step","total_s","eligible")})
    frozen=time.time()
    emit(base/"primary_sealed.json",dict(entries=summaries,start_epoch=started,sealed_epoch=frozen))
    for target in TARGETS:diagnose(base,args.online,target)
    emit(base/"all_sealed.json",dict(entries=summaries,start_epoch=started,primary_epoch=frozen,end_epoch=time.time()))
    print("FINISHED",flush=True)


if __name__=="__main__":main()
