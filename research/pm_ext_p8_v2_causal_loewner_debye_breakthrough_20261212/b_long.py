"""Budget sensitivity on d1 and d2 only, in a separate output tree."""
import b_fit as fit
import b_fit_linear as lin
import b_cone as cone
import b_seal as standard
from b_model import BASE, FREQ, RUN, contract, reserve_gpu
from contextlib import nullcontext
from time import perf_counter, process_time
import argparse
import json
import os
import numpy as np

OUT=RUN/"long"
CASES=("d1","d2")
ARMS=(*fit.METHODS,cone.METHOD)
COUNT=13
SLOTS=[COUNT]*6


def restore(v,method,i):
    if method==cone.METHOD:
        x=v["weights"].reshape(3,-1)[:,lin.IX]
        lo,hi=cone.LO,cone.HI
    else:
        if method in ("const","ind"):
            eps=v["eps"][i].ravel()[lin.IX]
            x=np.stack((eps.real-BASE,eps.imag))
        else:
            theta=v["theta"].reshape(3,-1)[:,lin.IX]
            theta[0]-=BASE
            x=theta
            if method=="multi_JTV":
                strength=v["strengths"].reshape(2,-1)[:,lin.IX]
                x=np.stack((theta[0],*strength,theta[2]))
        x=x/np.array(lin.SCALES[method])[:,None]
        _,lo,hi=lin.model(method,[i])
    first=np.clip(x,lo,hi)
    np.testing.assert_allclose(x,first,rtol=1e-12,atol=1e-12)
    return dict(x=first,cache={})


def reconstruct(method,v,args):
    other={}
    if method=="ind":
        parts=[]
        for i in range(6):
            seed=restore(v,method,i)
            point=fit.stage(method,[i],COUNT,*args,prior=seed)
            parts.append(lin.model(method,[i])[0][0] @ point["x"])
        t=np.asarray(FREQ[:6])
        d=t-t.mean()
        weights=1/6+(FREQ[6]-t.mean())*d/np.dot(d,d)
        raw=weights @ np.asarray(parts)
        parts.append(np.clip(raw.real,-15/16,8.)+1j*np.clip(raw.imag,0.,5.))
        return BASE*(1+lin.expand(np.asarray(parts))),other
    seed=restore(v,method,0)
    with cone.material_coordinates() if method==cone.METHOD else nullcontext():
        point=fit.stage(method,range(6),COUNT,*args,prior=seed)
        c=fit.model(method,range(7))[0]
    x=point["x"]
    eps=BASE*(1+lin.expand(c @ x))
    if method==cone.METHOD:
        w=lin.expand(x)
        theta=np.einsum("ij,jxyz->ixyz",cone.M,w)
        theta[0]+=BASE
        other.update(theta=theta,weights=w)
    elif method.startswith(("debye","multi")):
        y=lin.expand(x)*np.asarray(lin.SCALES[method])[:,None,None,None]
        theta=np.stack((BASE+y[0],y[1:-1].sum(axis=0),y[-1]))
        other["theta"]=theta
        if method=="multi_JTV":
            other["strengths"]=y[1:3]
            other["poles_ps"]=lin.POLES_PS
            other["tau_ps"]=np.divide(np.einsum('i,ijkl->jkl',lin.POLES_PS,y[1:3]),
                                       theta[1],out=np.zeros_like(theta[1]),where=theta[1]>0)
    return eps,other


def extend(case,method,train,probes,device):
    key=f"{case}_{method}"
    output=OUT/"predictions"/f"{key}.npz"
    if output.is_file():
        return
    if (OUT/"sealed.json").exists():
        raise RuntimeError("Supplementary predictions already sealed")
    trace=OUT/"trace"
    print("start",key,flush=True)
    wall,cpu=perf_counter(),process_time()
    with np.load(RUN/"legal"/"design.npz",allow_pickle=False) as a:
        gamma=a["gamma"]
    with np.load(RUN/"legal"/f"{case}.npz",allow_pickle=False) as a:
        data,std=a["coded_70"],float(a["coded_sigma_70"])
    for ff in train:
        ff.ledger.clear()
    source=(cone.OUT if method==cone.METHOD else RUN)/"predictions"/f"{key}.npz"
    path=trace/f"{key}.jsonl"
    if path.exists():
        path.replace(trace/f"{key}.interrupted{os.getpid()}.jsonl")
    logs=[]
    with path.open("w") as stream,np.load(source,allow_pickle=False) as v:
        eps,other=reconstruct(method,v,(train,gamma,data,std,logs,stream))
    slots=[sum(i in z["frequency_indices"] for z in logs) for i in range(6)]
    assert slots==SLOTS
    times=dict(wall_s=perf_counter()-wall,cpu_s=process_time()-cpu)
    wall,cpu=perf_counter(),process_time()
    results,checks=fit.predict(eps,gamma,method=="ind",probes=probes)
    times.update(prediction_s=perf_counter()-wall,prediction_cpu_s=process_time()-cpu)
    info=dict(object_id=case,method=method,stop="frequency_candidate_cap",device=device,
              phase="budget_sensitivity_104_plus_78",attempted_frequency_slots=sum(slots),
              cumulative_frequency_slots=104+sum(slots),slots=slots,
              initial_cost=sum(z["cost"] for z in logs if z["trial"]==0),
              final_cost=sum(z["best_cost"] for z in logs if z["trial"]==COUNT-1),
              candidates=len(logs),accepted=sum(z["accepted"] for z in logs),
              failed=sum("error" in z for z in logs),
              projected_fallbacks=sum(z.get("projected_fallback",False) for z in logs),
              train_ledgers=[dict(ff.ledger) for ff in train],prediction_checks=checks,**times)
    contract.write_json(trace/f"{key}.json",info)
    contract.write_npz(output,eps=eps,**results,**other,**times)
    print("done",key,times,"accepted",info["accepted"],"failures",info["failed"],flush=True)


class AuditPaths:
    """Give the primary check functions their original observations and new logs."""
    def __truediv__(self,key):
        if key=="legal":
            return RUN/"legal"
        if key=="trace":
            return OUT/"trace"
        raise ValueError(key)


def seal():
    # No change to the original scripts or on-disk runs. Restrict all path and
    # budget overrides to this local process, for the duration of the replay.
    original=standard.RUN,standard.SLOTS,cone.OUT,fit.SLOTS
    names,checks=[],[]
    try:
        standard.RUN,standard.SLOTS,cone.OUT,fit.SLOTS=AuditPaths(),SLOTS,OUT,SLOTS
        for case in CASES:
            for method in ARMS:
                key=f"{case}_{method}"
                name=f"predictions/{key}.npz"
                item=(cone.inspect(case,OUT/name) if method==cone.METHOD
                      else standard.inspect(case,method,OUT/name))
                info=json.loads((OUT/"trace"/f"{key}.json").read_text())
                if not (info["initial_cost"]>=info["final_cost"]==item["train_selected"]):
                    raise ArithmeticError(f"{key}: invalid cost ordering")
                if info["cumulative_frequency_slots"]!=182:
                    raise ArithmeticError(f"{key}: invalid cumulative slots")
                item.update(initial_cost=info["initial_cost"],cumulative_frequency_slots=182)
                checks.append(item)
                names.append(name)
    finally:
        standard.RUN,standard.SLOTS,cone.OUT,fit.SLOTS=original
    path=OUT/"sealed.json"
    if path.exists():
        prior=json.loads(path.read_text())
        if prior["files"]!=names or prior.get("complete") is not True:
            raise ValueError("Existing seal incompatible with expected inventory")
    else:
        contract.write_json(path,dict(complete=True,files=names,audits=checks,
                                       phase="budget_sensitivity_104_plus_78"))
    print(f"{len(checks)} budget predictions, max replay gap "
          f"{max(q['train_relative_gap'] for q in checks):.3g}, max VIE residual "
          f"{max(max(q['max_train_vie'],q['max_prediction_vie']) for q in checks):.3g}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    parser.add_argument("--seal-only",action="store_true")
    opt=parser.parse_args()
    if any(json.loads((p/"sealed.json").read_text())["complete"] is not True for p in (RUN,cone.OUT)):
        raise RuntimeError("Parent batches not yet sealed")
    jobs=[(case,ARMS[(j+i)%len(ARMS)]) for j in range(len(ARMS)) for i,case in enumerate(CASES)]
    todo=[(k,m) for k,m in jobs if not (OUT/"predictions"/f"{k}_{m}.npz").exists()]
    if todo and not opt.seal_only:
        wait=perf_counter()
        if opt.device=="mps":
            reserve_gpu()
        start,clock=perf_counter(),process_time()
        train,probes=fit.fixtures(opt.device,False),fit.fixtures(opt.device,True)
        metrics=dict(device=opt.device,jobs=todo,gpu_lock_wait_s=start-wait,
                     setup_s=perf_counter()-start,setup_cpu_s=process_time()-clock,
                     setup_ledgers=[dict(f.ledger) for f in train+probes])
        trace=OUT/"trace"
        trace.mkdir(parents=True,exist_ok=True)
        filename=trace/f"batch_{os.getpid()}.json"
        contract.write_json(filename,metrics)
        try:
            for pair in todo:
                extend(*pair,train,probes,opt.device)
        finally:
            metrics.update(batch_wall_s=perf_counter()-start,batch_cpu_s=process_time()-clock)
            contract.write_json(filename,metrics)
        print("batch_wall_s",metrics["batch_wall_s"],flush=True)
    seal()


if __name__=="__main__":
    main()
