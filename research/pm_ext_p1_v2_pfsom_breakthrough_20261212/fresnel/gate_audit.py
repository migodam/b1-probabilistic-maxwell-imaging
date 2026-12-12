"""Offline proof-bound evaluation. No field solves or target labels."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
from functools import lru_cache
import numpy as np
from score import (EV, OUT, PROTOCOLS, CASES, TARGETS, check_seals, read_json, read_npz, write_csv)


@lru_cache(maxsize=1)
def spectral_cap():
    """Exact unrestricted- and restricted-prior variances, independent of all measured data."""
    n,q=24,6
    i=np.arange(n)
    W=np.cos(np.pi*(i[:,None]+.5)*i/n)*np.sqrt(2/n)
    W[:,0]=1/np.sqrt(n)
    a=4*np.sin(np.pi*i/(2*n))**2
    eig=(5e-5+.001*(a[:,None,None]+a[None,:,None]+a[None,None,:]))/n**3
    out=[]
    for j in range(4):
        rows=[W,W,W]
        if j:
            rows[j-1]=np.diff(W,axis=0)
        power=[u*u for u in rows]
        v=np.einsum("ijk,ai,bj,ck->abc",1/eig,*power,optimize=True)
        low=np.einsum("ijk,ai,bj,ck->abc",1/eig[:q,:q,:q],
                      *[h[:,:q] for h in power],optimize=True)
        assert np.min(v-low)>0
        out.append((rows,v,low))
    return out


def verify_gates(extra):
    lam=extra["prior_eigenvalues"]
    H=np.diag(lam)+extra["data_restricted"]
    delta=np.diag(1/lam)-np.linalg.solve(H,np.eye(216))
    records=[]
    all_caps=[]
    eta2=float(extra["eta2"])
    d=extra["whitened_eigenvalues"]
    effective=float(np.sum(d/(1+d)))
    for j,(rows,v,low) in enumerate(spectral_cap()):
        g=extra[f"gate_{j}"]
        cap=low/(eta2*v*(v-low))
        assert np.all(g>=0) and np.all(g<=cap*(1+1e-6))
        floor=d.min()*(1-low/v)/(1+d.min()*(1-low/v))
        assert np.all(g/cap>=floor-1.e-8)
        a=np.linspace(0,v.size-1,41,dtype=int)
        ii=np.unravel_index(a,v.shape)
        r,s,t=(m[k,:6] for m,k in zip(rows,ii))
        u=np.einsum("ia,ib,ic->iabc",r,s,t).reshape(len(a),-1)
        cut=((u@delta)*u).sum(axis=1)
        check=cut/(eta2*v[ii]*(v[ii]-cut))
        discrepancy=np.linalg.norm(check-g[ii])/max(np.linalg.norm(g[ii]),1e-40)
        assert discrepancy<1e-6
        def quant(z):
            return np.quantile(z,[0,.5,1])
        info=dict(row=["amplitude","dx","dy","dz"][j],n=g.size,eta2=eta2,checked=len(a),
                  direct_inverse_rel=discrepancy,k_min=d.min(),effective_trace=effective,
                  proven_saturation_floor=floor.min(),worst_gap_to_floor=(g/cap-floor).min())
        for label,val in dict(g=g,cap=cap,captured_prior=low/v,saturation=g/cap).items():
            for key,num in zip(["min","median","max"],quant(val)):
                info[f"{label}_{key}"]=num
        records.append(info)
        all_caps.append(cap)
    return records,all_caps


def metrics(x,gates,caps):
    z=x.astype(float)
    cols=[z]+[np.diff(z,axis=j) for j in range(3)]
    orig=soft=maxdist=bound=orig_edge=soft_edge=0.
    for j,(col,g,c) in enumerate(zip(cols,gates,caps)):
        scale=(5.e-5 if j==0 else .001)/(2*z.size)
        t=col**2
        base=scale*t.sum()
        reg=scale*(2*t/(1+np.sqrt(1+g*t))).sum()
        orig+=base
        soft+=reg
        if j:
            orig_edge+=base
            soft_edge+=reg
        maxdist+=scale*(t-2*t/(1+np.sqrt(1+c*t))).sum()
        bound+=scale*.25*(c*t*t).sum()
    assert -1.e-14<=orig-soft<=maxdist+1.e-14 and maxdist<=bound+1.e-14
    return dict(prior=orig,root=soft,change=orig-soft,edge_contribution=orig_edge-soft_edge,
                relative=(orig-soft)/max(orig,1.e-40),
                infinite_information_cap=maxdist/max(orig,1.e-40),
                linear_bound=bound/max(orig,1.e-40))


def main():
    check_seals()
    rows,path=[],[]
    for protocol in PROTOCOLS:
        for case in CASES:
            b=OUT/protocol/case
            base=dict(protocol=protocol,target=TARGETS[case])
            if not (b/"root/profile.npz").is_file():
                continue
            aux=read_npz(b/"root/profile.npz")
            stats,caps=verify_gates(aux)
            rows.extend(dict(**base,**item) for item in stats)
            gates=[aux[f"gate_{j}"] for j in range(4)]
            for arm in ("dbim","root"):
                detail=read_json(b/arm/"fit.json")
                if not detail["log"]:
                    continue
                grid=read_npz(b/arm/"path.npz")["x"]
                for j,(x,r) in enumerate(zip(grid,detail["log"])):
                    data=.5*r["meta"]["weighted_fit_relative_l2"]**2
                    met=metrics(x,gates,caps)
                    prior=met["root" if arm=="root" else "prior"]
                    observed=r["meta"]["fit_objective"]
                    gap=abs(observed-data-prior)
                    assert gap<1.e-7
                    path.append(dict(**base,method=arm,step=j,selected=j==detail["selected_step"],
                         data=data,**met,objective_replay_gap=gap,change_over_data=met["change"]/max(data,1.e-40)))
    write_csv(EV/"gate_bounds.csv",rows)
    write_csv(EV/"gate_path.csv",path)
    print("Verified",len(rows),"gate distributions and",len(path),"prior/objective evaluations.")


if __name__=="__main__":main()
