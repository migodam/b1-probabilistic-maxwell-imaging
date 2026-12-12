"""Conditional validation on the first example of each independent development family.

The network sees exact coarse means. Freeze both methods' nominal predictions for all
five examples before reading fine truth, switch tolerances, or measured waves here.
"""
import argparse,sys,json
from time import perf_counter,process_time,sleep
from pathlib import Path
from train_cell import HERE,J,nn,np,writecsv
sys.path.insert(0,str(HERE.parent))
from lift import conservative
from ports import take_upper,held_probe_response,coded,SRC,FREQUENCIES
from contract import load_states

METHODS=("slope","network")
KEYS=("fit","h1","h2")
COUNT=5


def sample(i):
    if not (0<=i<COUNT): raise ValueError("This protocol fixes validation 0 through 4.")
    return J/"data"/"val"/f"{i:04d}.npz"


def design():
    with np.load(SRC/"legal/design.npz") as f:
        assert tuple(f["frequency_ghz"])==tuple(FREQUENCIES[:4])
        return f["codes"]


def gamma(code,index=None):
    # Exactly the setup_rng branch of data/generate.py, only for offline validation.
    if index is None:
        tol=None
    else:
        with np.load(sample(index)) as f: seed=int(f["seed"])
        assert seed==250622000+index
        setup=np.random.default_rng(np.random.SeedSequence(seed).spawn(6)[2])
        tol=setup.uniform(.995,1.005,(12,3,3))
    return [load_states(code,f,tol) for f in FREQUENCIES]


def observe(s,g):
    a=[coded(t[:16,:16],r) for t,r in zip(s,g)]
    return dict(fit=np.asarray(a[:4]),h2=a[-1],h1=np.asarray(
        [held_probe_response(t,r) for t,r in zip(s[:4],g[:4])]))


def replay_draw(index,sigma,calibrated):
    """The generator's three independent noise streams, used after prediction sealing only."""
    with np.load(sample(index)) as p:
        seed=int(p["seed"])
    streams=np.random.SeedSequence(seed).spawn(6)[3:]
    result={}
    for key,stream in zip(KEYS,streams):
        gen=np.random.default_rng(stream)
        z=calibrated[key]
        if key!="h1":
            a,b=np.triu_indices(4)
            z=z[...,a,b]
        noisy=z+sigma*(gen.normal(size=z.shape)+1j*gen.normal(size=z.shape))
        if key=="h1":
            result[key]=noisy
        else:
            out=np.empty_like(calibrated[key])
            out[...,a,b]=out[...,b,a]=noisy
            result[key]=out
    return result


class Runner:
    def __init__(self,args):
        self.start,self.c=perf_counter(),process_time()
        self.pacing=self.pressure=0.
        self.work=args.work/"waves"
        self.work.mkdir(parents=True,exist_ok=True)
        self.args=args
        self.models={}
        self.op=nn.load(args.work/"model.npz")
        self.nominal=gamma(design())
        if args.backend=="mps":
            import torch
            torch.set_num_threads(1)
            from data.strong_mps import StrongMPSFixture
            self.factory=StrongMPSFixture
        else:
            from physics import Fixture
            self.factory=Fixture
        self.pace()

    def pace(self):
        t=perf_counter()
        while True:
            delay=(process_time()-self.c)/self.args.duty-(perf_counter()-self.start)
            if delay<.01: break
            sleep(min(delay,2))
        self.pacing+=perf_counter()-t
        if self.args.backend=="mps":
            import subprocess
            t=perf_counter()
            while int(subprocess.check_output(["sysctl","-n","kern.memorystatus_vm_pressure_level"],text=True))>1:
                sleep(8)
            self.pressure+=perf_counter()-t

    def one(self,i,method):
        path=self.work/f"{i:04d}_{method}.npz"
        if path.exists():return
        t,c=perf_counter(),process_time()
        before=self.pacing+self.pressure
        with np.load(sample(i)) as data:
            if method=="truth":
                material=data["x24"]
            else:
                x=data["x12"].ravel().clip(0.,5.5)
                material=(self.op(x) if method=="network" else conservative(x,.219)).material
        prep=perf_counter()-t
        matrices=[]
        checks=[]
        for f in FREQUENCIES:
            stamp,k=perf_counter(),process_time()
            if f not in self.models:self.models[f]=self.factory(24,f,held=True,fine=True,fft_workers=1)
            model=self.models[f]
            setup=perf_counter()-stamp
            before_fb=model.ledger["cpu_fallback_rhs"]
            wave,_,record,res=model.evaluate(material.ravel())
            del record
            if self.args.backend=="mps":
                import torch
                torch.mps.synchronize()
            assert np.isfinite(wave).all() and res<=1.e-5
            checks.append([f,setup,perf_counter()-stamp,process_time()-k,res,
                           model.ledger["cpu_fallback_rhs"]-before_fb])
            matrices.append(wave)
            self.pace()
        obs=observe(matrices,self.nominal)
        sync=self.pacing+self.pressure-before
        receipt=dict(elapsed_s=perf_counter()-t,cpu_s=process_time()-c,backend=self.args.backend,
                     prep_s=prep,active=int(np.count_nonzero(material)),max_res=max(r[4] for r in checks),
                     tones_s=sum(r[2] for r in checks),wait_s=sync)
        with path.with_suffix(".part").open("wb") as stream:
            np.savez(stream,material=material,open_s=np.asarray(matrices),
                     checks=np.asarray(checks),**obs,**receipt)
        path.with_suffix(".part").replace(path)
        print(i,method,receipt,flush=True)

    def finish(self):
        self.pace()
        info=dict(wall_s=perf_counter()-self.start,cpu_s=process_time()-self.c,
                  sleep_s=self.pacing,memory_guard_s=self.pressure,duty=self.args.duty)
        (self.work/"batch.json").write_text(json.dumps(info,indent=2)+"\n")
        print(info,flush=True)


def verify(work,names,backend):
    for i in range(COUNT):
        for name in names:
            with np.load(work/f"{i:04d}_{name}.npz") as p:
                assert str(p["backend"])==backend
                assert max(p["checks"][:,4])<=1.e-5 and p["checks"].shape==(5,6)
                assert all(np.isfinite(p[q]).all() for q in ("material","fit","h1","h2","open_s"))


def scores(args):
    target=args.work/"waves"
    assert (target/"predictions_sealed.json").exists()
    verify(target,(*METHODS,"truth"),args.backend)
    codes=design()
    rows=[]
    times=[]
    for i in range(COUNT):
        with np.load(sample(i)) as d:
            obs={"fit":d["y"],"h1":d["h1"],"h2":d["h2"]}
            sigma=float(d["sigma"])
            meta=dict(index=i,family=str(d["family"]),snr=int(d["snr"]))
        with np.load(target/f"{i:04d}_truth.npz") as t:
            calibrated=observe(t["open_s"],gamma(codes,i))
            ideal={key:t[key] for key in KEYS}
        replay=replay_draw(i,sigma,calibrated)
        cases=[("thermal_draw",calibrated,replay),("numerical_replay",replay,obs),
               ("truth_actual_vs_observed",calibrated,obs),("tolerance_only",ideal,calibrated),
               ("truth_nominal_vs_observed",ideal,obs)]
        for method in (*METHODS,"truth"):
            with np.load(target/f"{i:04d}_{method}.npz") as p:
                if method!="truth":
                    z={k:p[k] for k in KEYS}
                    cases.extend([(method+"_vs_observed",z,obs),(method+"_vs_truth",z,ideal)])
                receipt={k:p[k].item() for k in ("backend","elapsed_s","cpu_s","wait_s","prep_s",
                             "tones_s","active","max_res")}
                times.append(dict(**meta,method=method,**receipt,
                                  fallback=int(p["checks"][:,5].sum()),setup_s=float(p["checks"][:,1].sum())))
        for comparison,a,b in cases:
            rec={}
            for k in KEYS:
                v=a[k]-b[k]
                if k!="h1":v=take_upper(v)
                rec[k+"_sigma"]=float(np.linalg.norm(v.ravel())/np.sqrt(2*v.size)/sigma)
            rows.append(dict(**meta,comparison=comparison,**rec))
    writecsv(args.report/"waves.csv",rows)
    writecsv(args.report/"wave_costs.csv",times)
    for name,_,_ in cases:
        print(name,{k:np.mean([r[k] for r in rows if r["comparison"]==name]) for k in rec})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["solve","score"])
    p.add_argument("--work",type=Path,default=J/"cell")
    p.add_argument("--report",type=Path,default=HERE)
    p.add_argument("--backend",default="mps",choices=["cpu","mps"])
    p.add_argument("--duty",type=float,default=.285)
    args=p.parse_args()
    if args.phase=="score": return scores(args)
    if not 0<args.duty<=1: raise ValueError("Set a valid duty limit")
    m=Runner(args)
    if (m.work/"batch.json").exists():raise FileExistsError("Use another --work.")
    for i in range(COUNT):
        for name in METHODS[::1 if i%2==0 else -1]:m.one(i,name)
    verify(m.work,METHODS,args.backend)
    (m.work/"predictions_sealed.json").write_text(json.dumps(
        [f"{i:04d}_{name}.npz" for i in range(COUNT) for name in METHODS],indent=2)+"\n")
    for i in range(COUNT):m.one(i,"truth")
    m.finish()


if __name__=="__main__":
    main()
