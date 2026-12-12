"""Seal the paired estimates using legal observations and prediction audits."""
from b_fit import (BASE, CASES, FREQ, IX, METHODS, N, POLES_PS, RUN, SCALES, SIZE, SLOTS,
                   contract, debye, model, penalty)
import json
import numpy as np


def inspect(case, method, path):
    key = f"{case}_{method}"
    trace = RUN / "trace"
    logs = [json.loads(l) for l in (trace / f"{key}.jsonl").read_text().splitlines()]
    meta = json.loads((trace / f"{key}.json").read_text())
    shapes = {"eps":(7,N,N,N), "coded":(6,24,4,4), "h1":(6,24,2,4),
              "h2":(24,4,4), "h12":(24,2,4)}
    if method.startswith(("debye","multi")):
        shapes["theta"]=(3,N,N,N)
    if method == "multi_JTV":
        shapes.update(strengths=(2,N,N,N),tau_ps=(N,N,N),poles_ps=(2,))
    if method == "ind":
        shapes["h2_flat"]=(24,4,4)
    with np.load(path,allow_pickle=False) as a:
        for name,shape in shapes.items():
            if a[name].shape != shape or not np.isfinite(a[name]).all():
                raise ValueError(f"{key}: invalid {name}")
        for name in ("wall_s","cpu_s","prediction_s","prediction_cpu_s"):
            if not np.isfinite(a[name]) or a[name] <= 0:
                raise ValueError(f"{key}: invalid cost {name}")
        eps,coded = a["eps"],a["coded"]
        if method.startswith(("debye","multi")):
            theta=a["theta"]
            e_inf,total,sigma=theta
            if method=="multi_JTV":
                strengths=a["strengths"]
                np.testing.assert_allclose(strengths.sum(axis=0),total,atol=1e-11)
                np.testing.assert_allclose(a["poles_ps"],POLES_PS)
                np.testing.assert_allclose(a["tau_ps"]*total,np.einsum("i,ijkl->jkl",POLES_PS,strengths),
                                           rtol=1e-9,atol=1e-10)
                replay=[debye((e_inf,strengths[0],sigma),f,POLES_PS[0]*1e-12)
                        +debye((0.*e_inf,strengths[1],0.*sigma),f,POLES_PS[1]*1e-12) for f in FREQ]
            else:
                strengths=total[None]
                replay=[debye(theta,f) for f in FREQ]
            np.testing.assert_allclose(eps,replay,atol=1e-9,rtol=1e-10)
            physical=np.stack([e_inf-BASE,*strengths,sigma])
        else:
            if method=="const":
                np.testing.assert_allclose(eps,np.broadcast_to(eps[0],eps.shape))
            else:
                t=np.array(FREQ[:6])
                d=np.column_stack((np.ones_like(t),t))
                line=np.linalg.lstsq(d,eps[:6].reshape(6,-1),rcond=None)[0]
                raw=line[0]+FREQ[6]*line[1]
                pred=np.clip(raw.real,1.,BASE*9)+1j*np.clip(raw.imag,0.,BASE*5)
                np.testing.assert_allclose(eps[6].ravel(),pred,rtol=1e-9,atol=1e-9)
            physical=np.stack([eps[:6].real-BASE,eps[:6].imag],axis=1)
            if method=="const":
                physical=physical[0]
        if eps.imag.min() < -1e-10 or eps.real.min() < 1.-1e-10:
            raise ValueError(f"{key}: material outside passive box")
    inactive=np.ones(N**3,dtype=bool)
    inactive[IX]=False
    np.testing.assert_allclose(physical.reshape(-1,N**3)[:,inactive],0.,atol=1e-10)
    slots=[sum(i in z["frequency_indices"] for z in logs) for i in range(6)]
    if meta["stop"]!="frequency_candidate_cap" or slots!=SLOTS:
        raise ValueError(f"{key}: work slots {slots}")
    groups={}
    for z in logs:
        label=tuple(z["frequency_indices"])
        if z["accepted"]:
            if len(z["audits"]) != len(label) or z["cost"] >= groups.get(label,np.inf):
                raise ValueError(f"{key}: incomplete or inconsistent candidate audit")
            groups[label]=z["cost"]
        if groups[label]!=z["best_cost"]:
            raise ValueError(f"{key}: invalid incumbent")
    residuals=[q["max_original_residual"] for z in logs for q in z["audits"]]
    pred=[z["audit"]["max_original_residual"] for z in meta["prediction_checks"]]
    if max(residuals+pred)>3e-6 or not np.all(np.isfinite(residuals+pred)):
        raise ArithmeticError(f"{key}: failed VIE audit")
    with np.load(RUN/"legal"/f"{case}.npz",allow_pickle=False) as legal:
        delta=contract.take_upper(coded-legal["coded_70"])/float(legal["coded_sigma_70"])
    total=float(np.vdot(delta,delta).real)
    units=np.asarray(SCALES[method])
    for indices in ([[i] for i in range(6)] if method=="ind" else [list(range(6))]):
        c,lo,hi=model(method,indices)
        y=physical[indices[0]] if method=="ind" else physical
        x=y.reshape(len(units),-1)[:,IX]/units[:,None]
        if np.any(x<lo-1e-10) or np.any(x>hi+1e-10):
            raise ValueError(f"{key}: not feasible")
        total+=penalty(method,x,c)
    selected=sum(groups.values()) if method=="ind" else groups[tuple(range(6))]
    rel=abs(total-selected)/max(1.,selected)
    if not np.isfinite(total) or rel>1e-3:
        raise ArithmeticError(f"{key}: training replay {total} versus selected {selected}")
    return dict(key=key,train_replayed=total,train_selected=selected,train_relative_gap=rel,
                max_train_vie=max(residuals),max_prediction_vie=max(pred),slots=slots,
                failed_trials=meta["failed"],accepted=meta["accepted"])


def main():
    names,checks=[],[]
    for case in CASES:
        for method in METHODS:
            relative=f"predictions/{case}_{method}.npz"
            checks.append(inspect(case,method,RUN/relative))
            names.append(relative)
    path=RUN/"sealed.json"
    if path.exists():
        prior=json.loads(path.read_text())
        if prior["files"]!=names or prior.get("complete") is not True:
            raise ValueError("Existing seal incompatible with expected inventory")
    else:
        contract.write_json(path,dict(complete=True,files=names,audits=checks))
    print(f"{len(checks)} predictions, max replay gap {max(q['train_relative_gap'] for q in checks):.3g}, "
          f"max VIE residual {max(max(q['max_train_vie'], q['max_prediction_vie']) for q in checks):.3g}")


if __name__=="__main__":
    main()
