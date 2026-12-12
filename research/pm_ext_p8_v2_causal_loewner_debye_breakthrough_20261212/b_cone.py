"""Separate frozen spectral prior arm. Run after b_fit.py and b_seal.py."""
import b_fit as primary
import b_fit_linear as linear
from b_model import BASE, CASES, EPS0, FREQ, RUN, cole_cole, contract, debye, reserve_gpu

import argparse
from contextlib import contextmanager
import json
import os
from time import perf_counter, process_time
import numpy as np

OUT = RUN / "cone"
METHOD = "cone_JTV"
M = np.array([[-15., 0., 8.], [1.5, 40., 44.], [.035, .55, 1.32]])
TAUS = 1e-12*np.array([13., 10., 14.])
ALPHA = np.array([0., .05, 0.])
LO = np.zeros((3,1))
HI = np.array([[1.],[1.5],[1.5]])
PRIMARY_PROX = linear.boxed_prox
N = primary.N


def spectrum(method, ids):
    if method != METHOD:
        raise ValueError(method)
    w = 2*np.pi*1e9*np.asarray([FREQ[i] for i in ids])[:,None]
    relaxation = 1./(1.+(-1j*w*TAUS)**(1.-ALPHA))
    return (M[0]+relaxation*M[1]+1j*M[2]/(w*EPS0))/BASE, LO, HI


def nonnegative_prox(q, cost, beta, lo, hi):
    """The primary solver's first component can be signed, here all three are positive."""
    return PRIMARY_PROX(np.maximum(q,0.),cost,beta,lo,hi)


@contextmanager
def material_coordinates():
    """Install only two callbacks in this dedicated supplementary process."""
    old_model, old_prox = primary.model, linear.boxed_prox
    try:
        primary.model = spectrum
        linear.boxed_prox = nonnegative_prox
        yield
    finally:
        primary.model,linear.boxed_prox = old_model,old_prox


def reconstruct(train,gamma,data,std,logs,stream):
    point = None
    with material_coordinates():
        for count, cap in primary.STAGES:
            point = primary.stage(METHOD,range(count),cap,train,gamma,data,std,logs,stream,prior=point)
    weights = linear.expand(point["x"])
    theta = np.einsum("ij,jxyz->ixyz",M,weights)
    theta[0] += BASE
    c = spectrum(METHOD,range(7))[0]
    eps = BASE*(1+linear.expand(c @ point["x"]))
    return eps,theta,weights


def check_spectrum(weights,theta,eps):
    if np.min(weights) < -1e-12 or np.any(weights.reshape(3,-1)>HI+1e-12):
        raise ArithmeticError("Not in weight box")
    np.testing.assert_allclose(theta.reshape(3,-1),np.array([[BASE],[0.],[0.]])+M@weights.reshape(3,-1),
                               rtol=1e-10,atol=1e-10)
    col = [M[:,i,None,None,None]*weights[i] for i in range(3)]
    target = np.array([BASE+debye(col[0],f,TAUS[0])+cole_cole(col[1],f,TAUS[1],ALPHA[1])
                       +debye(col[2],f,TAUS[2]) for f in FREQ])
    np.testing.assert_allclose(eps,target,rtol=1e-10,atol=1e-10)
    if np.min(eps.real)<1.-1e-10 or np.min(eps.imag)<-1e-10:
        raise ArithmeticError("Nonpassive material")


def check_operators():
    if np.linalg.matrix_rank(M)!=3:
        raise ArithmeticError("Three-column map is singular")
    rng=np.random.default_rng(812215)
    x=rng.uniform(size=(3,linear.SIZE))*HI
    weights=linear.expand(x)
    c=spectrum(METHOD,range(7))[0]
    theta=linear.expand(M@x)
    theta[0]+=BASE
    eps=BASE*(1+linear.expand(c@x))
    check_spectrum(weights,theta,eps)
    q=2.*rng.normal(size=x.shape)
    cost=linear.GROUP/(2*linear.RHO_X)
    z=nonnegative_prox(q,cost,linear.BETAS,LO,HI)
    g=z-q+cost*z/np.maximum(linear.BETAS,np.linalg.norm(z,axis=0))
    gap=float(np.max(np.abs(np.clip(z-g,LO,HI)-z)))
    if np.any(z[q<=0]!=0) or gap>3e-6:
        raise ArithmeticError(f"Proximal box residual {gap:g}")
    return dict(determinant=float(np.linalg.det(M)),prox_stationarity=gap)


def fit(case,train,probes,device):
    key=f"{case}_{METHOD}"
    dest=OUT/"predictions"/f"{key}.npz"
    trace=OUT/"trace"
    if dest.exists():
        return
    if (OUT/"sealed.json").exists():
        raise RuntimeError("Supplementary predictions already sealed")
    print("start",key,flush=True)
    start,clock=perf_counter(),process_time()
    with np.load(RUN/"legal"/"design.npz",allow_pickle=False) as conf:
        gamma=conf["gamma"]
    with np.load(RUN/"legal"/f"{case}.npz",allow_pickle=False) as obs:
        data,std=obs["coded_70"],float(obs["coded_sigma_70"])
    assert data.shape==(6,24,4,4) and gamma.shape==(7,24,12) and std>0
    for fixture in train:
        fixture.ledger.clear()
    logs=[]
    path=trace/f"{key}.jsonl"
    if path.exists():
        path.replace(trace/f"{key}.interrupted{os.getpid()}.jsonl")
    with path.open("w") as stream:
        eps,theta,weights=reconstruct(train,gamma,data,std,logs,stream)
    slots=[sum(i in z["frequency_indices"] for z in logs) for i in range(6)]
    if slots!=primary.SLOTS:
        raise ArithmeticError(f"{key}: budget mismatch")
    times=dict(wall_s=perf_counter()-start,cpu_s=process_time()-clock)
    start,clock=perf_counter(),process_time()
    results,checks=primary.predict(eps,gamma,False,probes)
    times.update(prediction_s=perf_counter()-start,prediction_cpu_s=process_time()-clock)
    info=dict(object_id=case,method=METHOD,stop="frequency_candidate_cap",device=device,
              attempted_frequency_slots=sum(slots),slots=slots,final_cost=logs[-1]["best_cost"],
              candidates=len(logs),accepted=sum(z["accepted"] for z in logs),
              failed=sum("error" in z for z in logs),
              projected_fallbacks=sum(z.get("projected_fallback",False) for z in logs),
              train_ledgers=[dict(ff.ledger) for ff in train],prediction_checks=checks,**times)
    contract.write_json(trace/f"{key}.json",info)
    contract.write_npz(dest,eps=eps,theta=theta,weights=weights,**results,**times)
    print("done",key,times,"accepted",info["accepted"],"failures",info["failed"],flush=True)


def inspect(case,path):
    key=f"{case}_{METHOD}"
    trace=OUT/"trace"
    logs=[json.loads(l) for l in (trace/f"{key}.jsonl").read_text().splitlines()]
    meta=json.loads((trace/f"{key}.json").read_text())
    shapes={"eps":(7,N,N,N),"theta":(3,N,N,N),"weights":(3,N,N,N),
            "coded":(6,24,4,4),"h1":(6,24,2,4),"h2":(24,4,4),"h12":(24,2,4)}
    with np.load(path,allow_pickle=False) as a:
        for name,shape in shapes.items():
            if a[name].shape!=shape or not np.isfinite(a[name]).all():
                raise ValueError(f"{key}: invalid {name}")
        for name in ("wall_s","cpu_s","prediction_s","prediction_cpu_s"):
            if not np.isfinite(a[name]) or a[name]<=0:
                raise ValueError(f"{key}: invalid cost {name}")
        eps,coded,weights,theta=(a[k] for k in ("eps","coded","weights","theta"))
    check_spectrum(weights,theta,eps)
    x=weights.reshape(3,-1)[:,linear.IX]
    np.testing.assert_allclose(weights,linear.expand(x),atol=1e-10)
    slots=[sum(i in z["frequency_indices"] for z in logs) for i in range(6)]
    if meta["stop"]!="frequency_candidate_cap" or slots!=primary.SLOTS:
        raise ValueError(f"{key}: budget mismatch {slots}")
    groups={}
    for z in logs:
        label=tuple(z["frequency_indices"])
        if z["accepted"]:
            if len(z["audits"])!=len(label) or z["cost"]>=groups.get(label,np.inf):
                raise ValueError(f"{key}: inconsistent accepted state")
            groups[label]=z["cost"]
        if groups[label]!=z["best_cost"]:
            raise ValueError(f"{key}: invalid incumbent")
    residuals=[q["max_original_residual"] for z in logs for q in z["audits"]]
    pred=[z["audit"]["max_original_residual"] for z in meta["prediction_checks"]]
    if max(residuals+pred)>3e-6 or not np.all(np.isfinite(residuals+pred)):
        raise ArithmeticError(f"{key}: failed VIE audit")
    with np.load(RUN/"legal"/f"{case}.npz",allow_pickle=False) as obs:
        delta=contract.take_upper(coded-obs["coded_70"])/float(obs["coded_sigma_70"])
    total=float(np.vdot(delta,delta).real)+linear.penalty(METHOD,x,spectrum(METHOD,range(6))[0])
    selected=groups[tuple(range(6))]
    rel=abs(total-selected)/max(1.,selected)
    if not np.isfinite(total) or rel>1e-3:
        raise ArithmeticError(f"{key}: training replay {total} versus selected {selected}")
    return dict(key=key,train_replayed=total,train_selected=selected,train_relative_gap=rel,
                max_train_vie=max(residuals),max_prediction_vie=max(pred),slots=slots,
                failed_trials=meta["failed"],accepted=meta["accepted"])


def seal():
    names,checks=[],[]
    for case in CASES:
        name=f"predictions/{case}_{METHOD}.npz"
        checks.append(inspect(case,OUT/name))
        names.append(name)
    path=OUT/"sealed.json"
    if path.exists():
        prior=json.loads(path.read_text())
        if prior["files"]!=names or prior.get("complete") is not True:
            raise ValueError("Existing seal incompatible with expected inventory")
    else:
        contract.write_json(path,dict(complete=True,files=names,audits=checks))
    print(f"{len(checks)} supplementary predictions, max replay gap "
          f"{max(q['train_relative_gap'] for q in checks):.3g}, max VIE residual "
          f"{max(max(q['max_train_vie'],q['max_prediction_vie']) for q in checks):.3g}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--seal-only",action="store_true")
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    opt=parser.parse_args()
    status=check_operators()
    print("operator checks",status,flush=True)
    if opt.check_only:
        return
    if json.loads((RUN/"sealed.json").read_text())["complete"] is not True:
        raise RuntimeError("Primary run incomplete")
    todo=[case for case in CASES if not (OUT/"predictions"/f"{case}_{METHOD}.npz").exists()]
    if todo and not opt.seal_only:
        wait=perf_counter()
        if opt.device=="mps":
            reserve_gpu()
        start,clock=perf_counter(),process_time()
        train,probes=primary.fixtures(opt.device,False),primary.fixtures(opt.device,True)
        metrics=dict(device=opt.device,jobs=todo,gpu_lock_wait_s=start-wait,
                     setup_s=perf_counter()-start,setup_cpu_s=process_time()-clock,
                     setup_ledgers=[dict(f.ledger) for f in train+probes],checks=status)
        trace=OUT/"trace"
        trace.mkdir(parents=True,exist_ok=True)
        filename=trace/f"batch_{os.getpid()}.json"
        contract.write_json(filename,metrics)
        try:
            for case in todo:
                fit(case,train,probes,opt.device)
        finally:
            metrics.update(batch_wall_s=perf_counter()-start,batch_cpu_s=process_time()-clock)
            contract.write_json(filename,metrics)
        print("batch_wall_s",metrics["batch_wall_s"],flush=True)
    seal()


if __name__=="__main__":
    main()
