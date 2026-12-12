"""Validate all eight in-time and diagnostic seals with no measurement or label access."""
from pathlib import Path
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name]="1"
import argparse,json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STORE=ROOT/".artifacts"/HERE.parent.name/HERE.name
ARMS=("C","B","N","D")
TARGETS=("target-01","target-03")
ORDER=[(t,a) for t,arms in zip(TARGETS,(ARMS,ARMS[::-1])) for a in arms]
TRIPLE=[7500,7750,8000]
OUTPUT=("device.json","run.log","all_sealed.json","primary_sealed.json")


def read(p):
    return json.loads(p.read_text())


def packet(p):
    with np.load(p,allow_pickle=False) as q:return {k:q[k] for k in q.files}


def verify_cutoff(stage):
    """Rebuild each tail forecast in chronological order, without future timings."""
    audits,directions=[],[]
    elapsed=0.
    def check_forecast(event,retry):
        ref=audits if retry or not directions else directions
        predicted=.8*min(ref) if ref else 0.
        remaining=198.-event["start_s"]
        assert abs(event["remaining_s"]-remaining)<1.e-8
        assert abs(event["estimate_s"]-predicted)<1.e-8
        assert event["estimate_source"]==("audit" if retry or not directions else "first_trial")
        assert bool(event.get("forecast_stop"))==(predicted>0. and remaining<predicted)
    witness=[]
    for step in stage["trace"]:
        if step["step"]!="seed":
            check_forecast(step,False)
            if step.get("forecast_stop"):assert not step["trials"]
        for trial in step["trials"]:
            if trial.get("attempt",0)>0:check_forecast(trial,True)
            if trial.get("forecast_stop"):assert "ntones" not in trial
            elapsed+=trial.get("audit_s",0.)
            if trial.get("ntones")==13:
                audits.append(trial["audit_s"])
                if trial.get("attempt")==0:
                    directions.append(trial["elapsed_s"]-step["start_s"])
            if trial["accepted"]:witness.append(trial)
    assert abs(elapsed-stage["timing"]["audit_s"])<1.e-6
    for trial,point in zip(witness,stage["accepted"][1:],strict=True):
        assert trial["ntones"]==13 and trial["elapsed_s"]<=point["elapsed_s"]<=198.
        assert trial["value"]==point["objective"] and trial["fit_rel"]==point["fit_rel"]
        assert trial["kind"]==point["kind"] and trial["max_residual"]==point["max_residual"]


def verify(data):
    env=read(data/"device.json")
    assert env["threads"]==env["interop"]==1 and env["device"]=="cpu"
    batch=read(data/"all_sealed.json")
    initial=read(data/"primary_sealed.json")
    assert batch["entries"]==initial["entries"] and len(batch["entries"])==8
    assert initial["sealed_epoch"]==batch["primary_epoch"]<batch["end_epoch"]
    assert initial["start_epoch"]==batch["start_epoch"]
    names=[data/k for k in OUTPUT]
    records={}
    boundary=batch["start_epoch"]
    for (t,a),entry in zip(ORDER,batch["entries"],strict=True):
        p=data/t/a
        r=read(p/"strict.json")
        post=read(p/"diagnostic.json")
        assert r["target"]==post["target"]==entry["target"]==t
        assert r["arm"]==post["arm"]==entry["arm"]==a
        assert r["budget_s"]==210. and r["fit_limit_s"]==198.
        assert r["start_epoch"]>=boundary-1e-3
        boundary=r["start_epoch"]+r["total_s"]
        assert boundary<=batch["primary_epoch"]+1e-3
        assert r["calibration_id"]=="TwoSpheres-treams-full-helicity-L10-iop_processed"
        assert 0<r["fit_s"]<=r["ready_s"]<=r["total_s"]==entry["total_s"]==r["primary"]["total_s"]
        assert abs(r["late_s"]-max(0.,r["total_s"]-210.))<1.e-9
        assert abs(r["fit_late_s"]-max(0.,r["fit_s"]-198.))<1.e-9
        verify_cutoff(r["fine"])
        for phase,limit in (("coarse",45.),("fine",198.)):
            stage=r[phase]
            pts=stage["accepted"]
            assert all(q["elapsed_s"]<=limit for q in pts[1:])
            assert all(q["max_residual"]<=1.e-5 for q in pts)
            assert all(y["elapsed_s"]>x["elapsed_s"] and y["fit_rel"]<x["fit_rel"]
                       and y["objective"]<x["objective"] for x,y in zip(pts,pts[1:]))
            assert all(q.get("tangent_residual",0.)<=1.e-5 for q in stage["trace"])
            for event in stage["trace"]:
                for trial in event["trials"]:
                    if trial.get("accepted"):
                        assert trial["ntones"]==(5 if phase=="coarse" else 13)
                        assert trial["elapsed_s"]<=limit
                    if "fixed" in trial:
                        assert a=="D" and trial["fixed"]["parameters"]==trial["fixed"]["steps"]==0
                    if "inr" in trial:
                        assert a in ("B","N") and trial["inr"]["parameters"]==3745 and trial["inr"]["steps"]==64
        k=post["step"]
        pts=r["fine"]["accepted"]
        assert k==len(pts)-1==entry["primary_step"]==r["primary_step"]
        fit=packet(p/"fit.npz")
        assert set(fit)=={"keys","x","waveform"}
        assert set(np.unique(fit["keys"][:,0]))==set(range(4000,7251,250))-{5250}
        assert (fit["keys"][:,4]==0).all() and len(fit["keys"])==r["nfit"]
        for j,pt in enumerate(pts):
            name=p/f"step{j:02d}.npz"
            names.append(name)
            z=packet(name)
            assert set(z)=={"x","fit"} and pt["step"]==j
            x=z["x"]
            assert x.shape==(24,)*3 and x.dtype==np.float64 and np.min(x)>=0 and np.max(x)<=7
            assert np.count_nonzero(x)==pt["support"]<=768 and np.max(x)==pt["peak"]
            assert len(z["fit"])==len(fit["keys"]) and np.isfinite(z["fit"]).all()
        assert np.array_equal(z["x"],fit["x"]) and np.array_equal(z["fit"],fit["waveform"])
        coarse=packet(p/"coarse.npz")
        assert set(coarse)=={"x"} and coarse["x"].shape==(12,)*3 and np.count_nonzero(coarse["x"])<=256
        q=packet(p/"primary.npz")
        assert set(q)=={"keys","waveform"} and q["keys"].shape==(6561,5)
        assert np.array_equal(np.unique(q["keys"][:,0]),TRIPLE) and (q["keys"][:,4]==1).all()
        assert len(np.unique(q["keys"],axis=0))==6561 and np.isfinite(q["waveform"]).all()
        tones=r["primary"]["tones"]
        assert [q["f"] for q in tones]==TRIPLE and all(q["n"]==2187 for q in tones)
        assert all(r["ready_s"]<=q["completed_s"]<=r["total_s"] for q in tones)
        ok=(k>0 and pts[k]["elapsed_s"]<=198 and max(q["max_residual"] for q in tones)<=1.e-5
            and r["total_s"]<=210)
        assert ok==r["eligible"]==entry["eligible"]
        held_name=p/f"held{k:02d}.npz"
        held=packet(held_name)
        assert set(held)=={"keys","waveform"} and held["keys"].shape==(45927,5)
        assert np.isfinite(held["waveform"]).all()
        assert len(post["full"]["tones"])==17 and max(l["max_residual"] for l in post["full"]["tones"])<=1.e-5
        sel=np.isin(held["keys"][:,0],TRIPLE)&(held["keys"][:,4]==1)
        assert np.array_equal(q["keys"],held["keys"][sel])
        gap=np.linalg.norm(q["waveform"]-held["waveform"][sel])/max(np.linalg.norm(q["waveform"]),1.e-30)
        assert abs(gap-post["relative_tp_replay"])<1.e-11
        if post["common"]!=k:
            assert post["common"]<k and post["common_extra"] is not None
            common=packet(p/"common.npz")
            assert set(common)=={"keys","waveform"} and np.array_equal(common["keys"],q["keys"])
            assert np.isfinite(common["waveform"]).all()
            assert max(l["max_residual"] for l in post["common_extra"]["tones"])<=1.e-5
            names.append(p/"common.npz")
        else:
            assert post["common_extra"] is None
        names.extend([p/f for f in ("strict.json","diagnostic.json","coarse.npz","fit.npz","primary.npz")])
        names.append(held_name)
        records[t,a]=(r,post)
    for t in TARGETS:
        common=min(records[t,a][0]["primary_step"] for a in ARMS)
        assert all(records[t,a][1]["common"]==common for a in ARMS)
    assert all(p.is_file() for p in names) and len(set(names))==len(names)
    return records,names


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=STORE)
    p.add_argument("--list",action="store_true")
    args=p.parse_args()
    records,names=verify(args.work)
    if args.list:
        for name in sorted(names):print(name.relative_to(args.work).as_posix())
    else:
        print("verified",len(records),"records,",len(names),"files")
        for k,(r,post) in records.items():
            print(k,r["eligible"],r["primary_step"],r["total_s"],post["relative_tp_replay"])
