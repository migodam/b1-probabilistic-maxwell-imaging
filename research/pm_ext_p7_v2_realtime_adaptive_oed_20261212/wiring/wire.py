"""Preselected four-drive wiring baseline, independent from the fixed-drive jobs."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import os
import shutil
import sys
from time import perf_counter, process_time

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","P7_BAND_THREADS"):
    os.environ[key]="1"
sys.dont_write_bytecode = True
PUBLIC=Path(__file__).resolve().parent
sys.path.insert(0,str(PUBLIC.parent))
import numpy as np
import study
from contract import (ACTIVE,ACTIVE_UPPER,UPPER,coded,load_states,load_transfer,
                      network_from_coordinates,corresponding_real_jac,write_npz,write_json)
from physics import Fixture
from study import (OBJECTS,SNRS,SOURCE,FIT_FREQS,load,base,save_csv)
W=study.W/"wiring"
PRIOR=.06
K=24
PARENT_PASSIVE=np.setdiff1d(np.arange(16),ACTIVE)
TAGS=("legal","pred","audit")
KIND="wire"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cases():
    for target in OBJECTS:
        for snr in SNRS:
            yield target,snr,study.key(target,snr,K,KIND)


def archive():
    with np.load(SOURCE/"legal/design.npz") as z:
        c=z["codes"]
    assert c.shape==(24,12)
    return c


def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


class Wiring:
    """Adapter for the original connection order, with native tangent columns."""
    def __init__(self,active):
        self.active=np.array(active,dtype=int)
        assert self.active.shape==(4,) and np.all(self.active[1:]>self.active[:-1])
        self.passive=np.setdiff1d(np.arange(16),self.active)
        self.perm=np.empty(16,int)
        self.perm[ACTIVE]=self.active
        self.perm[PARENT_PASSIVE]=self.passive
        self.indices=np.ix_(self.perm,self.perm)
        lookup=np.zeros((16,16),int)
        lookup[UPPER]=lookup[UPPER[::-1]]=np.arange(136)
        packed_index=lookup[self.perm[UPPER[0]],self.perm[UPPER[1]]]
        self.undo=np.argsort(packed_index)
        np.testing.assert_array_equal(packed_index[self.undo],np.arange(136))

    def __call__(self,s,gamma,*,derivative=False):
        data=coded(s[self.indices],gamma,derivative=derivative)
        if not derivative:
            return data
        y,d=data
        return y,d[:,self.undo]

    def direct(self,s,gamma):
        return s[self.active]@load_transfer(s,self.active,gamma)


def system():
    # No object index, fabrication realization or observed wave used in the design.
    c=archive()
    return [(Fixture(12,f,fft_workers=1).background_S,load_states(c,f)) for f in FIT_FREQS]


def score(wire,public,noise):
    result=np.empty((len(noise),len(public)))
    for idx,(s,gamma) in enumerate(public):
        _,d=wire(s,gamma,derivative=True)
        assert d.shape==(240,136)
        e=np.linalg.eigvalsh(d.conj().T@d)
        if e.min() < -1.e-11:
            raise ArithmeticError("Non-PSD network Fisher")
        result[:,idx]=2*(1/(PRIOR**-2+e[None]/noise[:,None]**2)).sum(axis=1)
    return result


def validate(wire,public,noise):
    """Check all four frequencies against an unpermuted boundary solve."""
    rng=np.random.default_rng(712121826)
    delta=network_from_coordinates(rng.normal(size=272))
    delta/=np.linalg.norm(delta)
    checks=[]
    a,b=ACTIVE_UPPER
    for freq,(s,gamma) in zip(FIT_FREQS,public):
        y,d=wire(s,gamma,derivative=True)
        direct=wire.direct(s,gamma)
        L=load_transfer(s,wire.active,gamma)
        response=(L.swapaxes(1,2)@delta@L)[:,a,b].ravel()
        tangent=d@delta[UPPER]
        h=1e-5
        centered=((wire.direct(s+h*delta,gamma)-wire.direct(s-h*delta,gamma))/(2*h))[:,a,b].ravel()
        r=corresponding_real_jac(d)
        tr=2/(np.linalg.eigvalsh(d.conj().T@d)[None,:]/noise[:,None]**2+PRIOR**-2)
        independent=np.array([np.linalg.inv(np.eye(272)/PRIOR**2+(r.T@r)/n**2).trace() for n in noise])
        errors=dict(wave_rel=relative(y,direct),tangent_rel=relative(tangent,response),
                    fd_rel=relative(tangent,centered),real_trace_rel=relative(tr.sum(axis=1),independent))
        assert np.max(list(errors.values()))<2e-8,errors
        checks.append(dict(active=" ".join(map(str,wire.active)),frequency=freq,**errors))
    return checks


def design():
    if (W/"design.json").exists():
        return check_design()
    start,cpu=perf_counter(),process_time()
    noise=np.array([base(snr,K)[1] for snr in SNRS])
    public=system()
    choices=np.array(list(itertools.combinations(range(16),4)))
    table=np.empty((len(choices),2,4))
    for i,active in enumerate(choices):
        table[i]=score(Wiring(active),public,noise)
        if (i+1)%200==0:
            print("A-opt",i+1,round(perf_counter()-start,1),"s",flush=True)
    assert len(choices)==1820 and np.isfinite(table).all()
    original=int(np.flatnonzero((choices==ACTIVE).all(axis=1))[0])
    metrics=table.sum(axis=2)
    best=metrics.argmin(axis=0)
    checks=[]
    for i in np.unique([*best,original,0,199,1819]):
        checks.extend(validate(Wiring(choices[i]),public,noise))
    save_csv(PUBLIC/"checks.csv",checks)
    rows=[]
    selected={}
    for i,snr in enumerate(SNRS):
        winner=int(best[i])
        selected[str(snr)]=choices[winner].tolist()
        ix=np.argsort(metrics[:,i],kind="stable")
        for rank,j in enumerate(ix,1):
            row=dict(snr=snr,rank=rank,source_index=int(j),active=" ".join(map(str,choices[j])),
                     prior_std=PRIOR,sigma=noise[i],trace=metrics[j,i],parent=int(j==original))
            row.update({f"trace_{f:g}GHz":table[j,i,k] for k,f in enumerate(FIT_FREQS)})
            rows.append(row)
    save_csv(PUBLIC/"connections.csv",rows)
    result=dict(active=selected,prior=PRIOR,parent=ACTIVE.tolist(),number=len(choices),codes=K,
                cpu_s=process_time()-cpu,wall_s=perf_counter()-start,
                freeze_sha256=digest(PUBLIC/"FREEZE_ZH.md"),
                table_sha256=digest(PUBLIC/"connections.csv"),checks_sha256=digest(PUBLIC/"checks.csv"),
                archive_sha256=hashlib.sha256(archive().tobytes()).hexdigest())
    write_json(W/"design.json",result)
    write_json(PUBLIC/"design.json",result)
    print(result,flush=True)
    return check_design()


def check_design():
    d=json.loads((W/"design.json").read_text())
    assert d["freeze_sha256"]==digest(PUBLIC/"FREEZE_ZH.md")
    assert d["table_sha256"]==digest(PUBLIC/"connections.csv")
    assert d["checks_sha256"]==digest(PUBLIC/"checks.csv")
    assert d["archive_sha256"]==hashlib.sha256(archive().tobytes()).hexdigest()
    assert json.loads((PUBLIC/"design.json").read_text())==d
    return d


def collect_all():
    """Instrument phase only. Loading error is attached to switch, not spatial port."""
    from collect import Instrument, acquire
    choice=check_design()
    cache={"archive":archive(),"empty_70_24":None,"empty_80_24":None}
    rows=[]
    t,pc=perf_counter(),process_time()
    for target,snr,tag in cases():
        wr=Wiring(choice["active"][str(snr)])
        sim=Instrument(target,snr)
        old=load(study.legal(target,snr,K,"archive"))
        # The same time slot and receiver labels must see the original standardized draw.
        reference=sim.read(cache["archive"],old["sigma"],0)
        check=float(np.max(abs(reference-old["y"])))
        if check>1.e-13:
            raise ArithmeticError("Parent acquisition changed")
        class InstrumentAdapter:
            def read(self,codes,sigma,n):
                assert n==0 and len(codes)==K
                y=[]
                for s,f in zip(sim.s,FIT_FREQS):
                    gamma=load_states(codes,f,sim.tol)
                    z=wr.direct(s,gamma)
                    np.testing.assert_allclose(z,wr(s,gamma),rtol=1e-11,atol=1e-13)
                    y.append(z)
                y=np.array(y)
                noisy=y+sim.thermal*sigma[None,:,None,None]
                self.noise_error=float(abs((noisy-y)/sigma[None,:,None,None]-sim.thermal).max())
                assert self.noise_error<1e-9
                return noisy
        new=InstrumentAdapter()
        packet=acquire(cache,new,snr,K,"archive")
        assert set(packet)==set(old)
        for name in set(old)-{"y"}:
            np.testing.assert_array_equal(packet[name],old[name])
        packet.update(active=wr.active,passive=wr.passive,perm=wr.perm,parent_active=ACTIVE)
        path=W/"legal"/(tag+".npz")
        if path.exists():
            cached=load(path)
            assert set(cached)==set(packet)
            for k,v in cached.items():
                np.testing.assert_array_equal(v,packet[k])
        else:
            write_npz(path,**packet)
        rows.append(dict(target=target,snr=snr,key=tag,active=" ".join(map(str,wr.active)),
                         parent_abs=check,noise_abs=new.noise_error,
                         train_sha256=digest(path),dwell=float(packet["dwell"][0]),
                         overhead_s=float(packet["overhead_s"]),budget_s=int(packet["budget_s"])))
        del sim,old,new
    save_csv(PUBLIC/"observations.csv",rows)
    write_json(W/"acquisition.json",dict(design_sha256=digest(W/"design.json"),
               table_sha256=digest(PUBLIC/"observations.csv"),count=len(rows),
               wall_s=perf_counter()-t,cpu_s=process_time()-pc))
    print("Collected",len(rows),"wire sessions",flush=True)


def check_acquisition():
    choice=check_design()
    info=json.loads((W/"acquisition.json").read_text())
    assert info["design_sha256"]==digest(W/"design.json")
    assert info["table_sha256"]==digest(PUBLIC/"observations.csv")
    observations=study.csv_rows(PUBLIC/"observations.csv")
    expected=list(cases())
    assert len(observations)==len(expected)==info["count"]==24
    for (_,snr,tag),row in zip(expected,observations):
        assert row["key"]==tag
        assert row["train_sha256"]==digest(W/"legal"/(tag+".npz"))
        assert list(map(int,row["active"].split()))==choice["active"][str(snr)]
    return choice


def independent(wire):
    """Independent audit boundary without any reindexing of arrays."""
    def evaluate(s,gamma,*,derivative=False):
        L=load_transfer(s,wire.active,gamma)
        y=s[wire.active]@L
        if not derivative:
            return y
        # Build the full outer product then project onto the symmetric network chart.
        a,b=ACTIVE_UPPER
        u,v=UPPER
        src=L.transpose(0,2,1)
        Q=src[:,a,:,None]*src[:,b,None,:]
        result=Q[:,:,u,v]+Q[:,:,v,u]*(u!=v)
        return y,result.reshape(-1,len(u))
    return evaluate


def solve_all(segments=2):
    """Only the legal interface and nominal load geometry enter this process."""
    import converge
    import reconstruct
    choices=check_acquisition()
    assert reconstruct.coded is coded and converge.coded is coded
    unchanged=reconstruct.coded
    held=archive()
    for i,(target,snr,tag) in enumerate(cases(),1):
        tic=perf_counter()
        packet=load(W/"legal"/(tag+".npz"))
        wr=Wiring(choices["active"][str(snr)])
        np.testing.assert_array_equal(wr.active,packet["active"])
        np.testing.assert_array_equal(held,packet["codes"])
        inputs=packet["codes"],packet["y"],packet["sigma"],held
        p=W/"pred"/(tag+".npz")
        q=W/"audit"/(tag+".npz")
        z=load(p) if p.exists() else None
        if z is not None:
            np.testing.assert_array_equal(z["active"],wr.active)
        try:
            converge.coded=wr
            while z is None or (not z["converged"] and int(z["segments"])<segments):
                old=z
                z=converge.fit(*inputs,resume=old,max_trials=100)
                write_npz(p,active=wr.active,**z)
                if old is not None and z["objective"]>=old["objective"]*(1.-2.e-10):
                    break
            assert reconstruct.coded is unchanged
            converge.coded=independent(wr)
            sha=digest(p)
            if not q.exists() or str(load(q)["sha256"])!=sha:
                v=converge.audit(*inputs,load(p))
                write_npz(q,sha256=sha,active=wr.active,**v)
            a=load(q)
            print(f"{i:2d} {tag} {z['stop']} n={int(z['nfev'])} audit={bool(a['audit_ok'])}"
                  f" independent={bool(a['converged'])} cpu={z['cpu_s']+a['cpu_s']:.2f} s"
                  f" wall={perf_counter()-tic:.2f} s",flush=True)
        finally:
            converge.coded=coded
            assert reconstruct.coded is unchanged


def continue_if_needed():
    """Apply the common trigger, retaining both complete receipts and all costs."""
    import converge
    import refine
    import reconstruct
    wr_cfg=check_acquisition()
    base_predict=refine._pred
    assert reconstruct.coded is coded and converge.coded is coded and refine.coded is coded
    count=0
    for target,snr,tag in cases():
        p=W/"pred"/(tag+".npz")
        q=W/"audit"/(tag+".npz")
        initial=W/"before"/"pred"/p.name
        initial_check=W/"before"/"audit"/p.name
        if initial.exists() and initial_check.exists():
            first,test=load(initial),load(initial_check)
            assert str(test["sha256"])==digest(initial)
        else:
            first,test=load(p),load(q)
            assert str(test["sha256"])==digest(p)
        if not refine.needed(first,test):
            continue
        count+=1
        for path,snapshot in ((p,initial),(q,initial_check)):
            snapshot.parent.mkdir(exist_ok=True,parents=True)
            if not snapshot.exists():
                shutil.copyfile(path,snapshot)
        packet=load(W/"legal"/p.name)
        inputs=packet["codes"],packet["y"],packet["sigma"],archive()
        wr=Wiring(wr_cfg["active"][str(snr)])
        np.testing.assert_array_equal(wr.active,packet["active"])

        def predict(problem,x,models,probes,packet):
            # Keep the built-in original H1/H2 geometry, replacing only training waves.
            result=base_predict(problem,x,models,probes,packet)
            result["train_pred"]=np.stack([wr(s,g) for s,g in zip(result["s_fit"],problem.gamma)])
            return result
        try:
            if "refine_trials" not in load(p):
                converge.coded=wr
                refine._pred=predict
                better=refine.refine(*inputs,first,max_trials=80)
                assert int(better["nfev"])==int(first["nfev"])+1+int(better["refine_trials"])
                write_npz(p,**better)
            if str(load(q)["sha256"])!=digest(p):
                converge.coded=independent(wr)
                check=converge.audit(*inputs,load(p))
                write_npz(q,sha256=digest(p),active=wr.active,**check)
            new,now=load(p),load(q)
            print("Refined",tag,int(new["refine_trials"]),"trials, passed",
                  not refine.needed(new,now),flush=True)
        finally:
            converge.coded=coded
            refine._pred=base_predict
            assert reconstruct.coded is coded
    print("Refinement trigger",count,"of 24",flush=True)


def seal():
    from refine import needed
    selection=check_acquisition()
    files,first_pass={},{}
    outcomes=[]
    trajectory=[]
    for target,snr,tag in cases():
        path={key:W/key/(tag+".npz") for key in TAGS}
        files[tag]={key:digest(p) for key,p in path.items()}
        train=load(path["legal"])
        pred=load(path["pred"])
        audit=load(path["audit"])
        assert sha_match(audit,files[tag])
        if "refine_trials" in pred:
            originals={key:W/"before"/key/(tag+".npz") for key in ("pred","audit")}
            first_pass[tag]={key:digest(p) for key,p in originals.items()}
            old,test=load(originals["pred"]),load(originals["audit"])
            assert needed(old,test) and sha_match(test,first_pass[tag])
            assert int(pred["refine_trials"])<=80
        else:
            old,test=pred,audit
            assert not needed(old,test),"Use the common refinement trigger before sealing"
        selected=selection["active"][str(snr)]
        for z in (train,pred,audit):
            np.testing.assert_array_equal(z["active"],selected)
        np.testing.assert_array_equal(pred["input_held"],archive())
        np.testing.assert_array_equal(pred["input_y"],train["y"])
        np.testing.assert_array_equal(pred["input_codes"],train["codes"])
        np.testing.assert_array_equal(pred["input_sigma"],np.broadcast_to(train["sigma"],(4,K)))
        assert pred["max_resid"]<=1.e-5 and audit["audit_ok"]
        assert len(pred["trace_cost"])==int(pred["nfev"])
        label=dict(target=target,snr=snr,key=tag)
        row=dict(**label,active=" ".join(map(str,selected)))
        pkeys=("stop","segments","simd","converged","nfev","four_trials","objective","kkt",
               "model_step","model_drop_bound","train_rms_sigma","max_resid","mvp","cpu_s",
               "setup_s","fit_s","predict_s")
        row.update({k:pred[k].item() for k in pkeys})
        akeys=("audit_ok","converged","max_resid","objective_rel","kkt","model_step","model_drop_bound",
               "h1_rel","h2_rel","train_rel","s_fit_rel","cpu_s","wall_s")
        row.update({"check_"+k:audit[k].item() for k in akeys})
        row.update(refined=int("refine_trials" in pred),
                   refine_trials=int(pred.get("refine_trials",0)),
                   refine_cpu_s=float(pred.get("refine_cpu_s",0)),
                   initial_stop=str(old["stop"]),initial_nfev=int(old["nfev"]),
                   initial_cpu_s=float(old["cpu_s"]),initial_audit_cpu_s=float(test["cpu_s"]),
                   initial_audit_s=float(test["wall_s"]),initial_converged=bool(old["converged"]),
                   initial_audit_ok=bool(test["audit_ok"]),initial_audit_converged=bool(test["converged"]))
        outcomes.append(row)
        for i in range(int(pred["nfev"])):
            fields={k[6:]:v[i].item() for k,v in pred.items() if k.startswith("trace_") and k!="trace_resid"}
            for j,f in enumerate(FIT_FREQS):
                fields["resid_"+str(f)]=pred["trace_resid"][i,j]
            trajectory.append(dict(**label,evaluation=i+1,**fields))
    save_csv(PUBLIC/"endpoints.csv",outcomes)
    save_csv(PUBLIC/"trajectory.csv",trajectory)
    converged=sum(bool(row["converged"] and row["check_converged"]) for row in outcomes)
    assert len(files)==24
    info=dict(complete=True,num=len(files),converged=converged,files=files,before=first_pass,
              acquisition_sha256=digest(W/"acquisition.json"),design_sha256=digest(W/"design.json"),
              trajectory_sha256=digest(PUBLIC/"trajectory.csv"),endpoints_sha256=digest(PUBLIC/"endpoints.csv"))
    write_json(W/"seal.json",info)
    write_json(PUBLIC/"seal.json",info)
    print("Sealed",len(files),"wire sessions",converged,"certified",flush=True)


def sha_match(audit,hashes):
    return str(audit["sha256"])==hashes["pred"]


def verify():
    check_acquisition()
    info=json.loads((W/"seal.json").read_text())
    assert info==json.loads((PUBLIC/"seal.json").read_text())
    assert info["complete"] and info["num"]==len(info["files"])==24
    assert info["acquisition_sha256"]==digest(W/"acquisition.json")
    assert info["design_sha256"]==digest(W/"design.json")
    assert info["endpoints_sha256"]==digest(PUBLIC/"endpoints.csv")
    assert info["trajectory_sha256"]==digest(PUBLIC/"trajectory.csv")
    for _,_,tag in cases():
        for key in TAGS:
            assert info["files"][tag][key]==digest(W/key/(tag+".npz"))
        for key,value in info["before"].get(tag,{}).items():
            assert value==digest(W/"before"/key/(tag+".npz"))
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("design","collect","solve","refine","seal","verify"))
    a=parser.parse_args()
    if a.mode=="verify":
        info=verify()
        return print("Verified",info["num"],"wire sessions",info["converged"],"certified",flush=True)
    if (W/"seal.json").exists():
        raise RuntimeError("Wiring experiment already sealed")
    if a.mode=="design":design()
    if a.mode=="collect":collect_all()
    if a.mode=="solve":solve_all()
    if a.mode=="refine":continue_if_needed()
    if a.mode=="seal":seal()


if __name__=="__main__":
    main()
