"""Offline exact-volume, PEC wave and pole checks. Never choose from held-out data."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from math import lcm

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cavity"))
from model import FREQ, H0, M, Q, NOISE, basis, matrices, measure, np, norm

ROOT=HERE.parents[2]/".artifacts"/HERE.parent.name/"resonance"
K=114
THRESHOLD=.30

def require(ok,reason):
    if not ok: raise ValueError(reason)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_csv(path):
    with path.open(newline="",encoding="utf-8") as f: return list(csv.DictReader(f))

def ratio(a,b):
    return float(a/b) if b>0 else float("nan")

def projection(xs,n,m):
    """Exact piecewise-constant voxel overlap using integer one-dimensional endpoints."""
    common=lcm(n,m)
    i,j=np.arange(n)[:,None],np.arange(m)[None,:]
    length=np.maximum(0,np.minimum((i+1)*(common//n),(j+1)*(common//m))
                      -np.maximum(i*(common//n),j*(common//m)))
    require(np.all(length.sum(0)==common//m) and np.all(length.sum(1)==common//n),
            "overlap partition error")
    P=length/(common//m)
    def avg(u):
        return np.einsum("abc,ai,bj,ck->ijk",u.reshape((n,)*3),P,P,P,optimize=True).ravel()
    xs=np.asarray(xs,dtype=float).ravel()
    inside=(xs>=THRESHOLD)
    v=avg(xs)
    occ=avg(inside.astype(float))
    occ=np.clip(occ,0.,1.)
    require(abs(v.mean()-xs.mean())<2e-12 and abs(occ.mean()-inside.mean())<2e-12,
            "geometric volume is not conserved")
    second=np.mean(xs**2)
    inner=np.mean(xs**2*inside)
    require(second>0 and inner>0 and 0<occ.sum(),"empty reference")
    floor2=max(0.,1.-np.mean(v*v)/second)
    hits=np.cumsum(np.sort(occ)[::-1])
    ceiling=np.max(hits/(occ.sum()+np.arange(1,len(occ)+1)-hits))
    return v,occ,avg(xs*inside),second,inner,floor2,ceiling

def material(x,proj):
    v,occ,inner_v,second,inner,floor2,ceiling=proj
    J=(x>=THRESHOLD)
    I=(v>=THRESHOLD)
    err=x-v
    rel=ratio(norm(err),norm(v))
    fine=np.sqrt(floor2+np.mean(err**2)/second)
    inside=np.sqrt(max(0.,1.+np.mean(x*x*occ-2*x*inner_v)/inner))
    background=np.sqrt(ratio(np.mean(x*x*(1-occ)),np.mean(1-occ)))
    hit=occ[J].sum()
    iou=ratio(hit,occ.sum()+J.sum()-hit)
    require(fine+1e-11>=np.sqrt(floor2) and iou<=ceiling+1e-10,"voxel bound violated")
    return dict(fine_rel=fine,fine_iou=iou,fine_inside=inside,fine_background=background,
        fine_vol=J.sum()/occ.sum(),floor=np.sqrt(floor2),ceiling=ceiling,
        rel=rel,iou=ratio((I&J).sum(),(I|J).sum()),inside=ratio(norm(err[I]),norm(v[I])),
        outside=ratio(norm(err[~I]),np.sqrt((~I).sum())),vol=ratio(J.sum(),I.sum()),
        peak=x.max(),true_peak=v.max())

def pole(lam,V):
    """Nearest positive-frequency root of the original loaded quadratic pencil."""
    k=len(lam)
    I=np.eye(k)
    C=(1+1j/Q)*I+V
    C[:M,:M]+=1j*H0*np.eye(M)
    D=np.diag(lam)
    lower=np.linalg.solve(C,np.hstack((D,-.006j*V)))
    pencil=np.vstack((np.hstack((np.zeros_like(I),I)),lower))
    z,Z=np.linalg.eig(pencil)
    valid=np.flatnonzero(z.real>.01)
    require(len(valid)>0,"no nonstatic roots")
    j=valid[np.argmin(np.abs(z[valid]-FREQ[-1]))]
    p,u=z[j],Z[:k,j]
    residual=norm((p*p*C+.006j*p*V-D)@u)/norm(u)
    require(residual<1e-8 and p.imag<0,"nearest pole failed the original pencil")
    return dict(re=p.real,im=p.imag,distance=abs(p-FREQ[-1]),halfwidth=-p.imag,
                detuning=(FREQ[-1]-p.real)/(-p.imag),residual=residual,
                coupling=norm(u[:M])**2/norm(u)**2)

def waves(predicted,reference,n):
    S,H=predicted
    a=str(n)
    values={}
    for key,y,field,z,b,sl in (("fit",S,"S","sn","b",slice(None,-1)),
                              ("H1",H,"H","hn","hb",slice(None,-1)),
                              ("H2",S,"S","sn","b",-1)):
        u=y[sl]
        t=reference[field+a][sl]
        noisy=reference[z+a][sl]
        blank=reference[b+a][sl]
        require(u.shape==t.shape==noisy.shape==blank.shape,"incompatible wave arrays")
        ec=norm(u-t)
        en=norm(u-noisy)
        values.update({key:ratio(ec,norm(t-blank)),key+"n":ratio(en,norm(noisy-blank)),
                       key+"tot":ratio(en,norm(noisy)),key+"clean_tot":ratio(ec,norm(t)),
                       key+"sigma":en/np.sqrt(u.size)/NOISE})
    return values

def read_seal(run):
    receipt=json.loads((run/"sealed.json").read_text())
    require(isinstance(receipt,dict) and receipt,"empty or malformed prediction seal")
    jobs=[]
    for key,value in sorted(receipt.items()):
        path=run/key
        require(path.resolve().is_relative_to(run.resolve()),"invalid receipt path")
        require(path.is_file() and digest(path)==value,"invalid seal for "+key)
        if key.endswith(".npz"):
            m=re.fullmatch(r"fits/(t[0-9]{2})_([^_/]+)\.npz",key)
            require(m is not None,"unrecognized endpoint "+key)
            jobs.append((m.group(1),m.group(2),path))
    require(jobs,"receipt contains no fitted material")
    return receipt,jobs

def check_decision(run,folder,path,receipt):
    """Check the legal observation, clock and minimum before reading offline labels."""
    target,method=path.stem.split("_",1)
    legal=folder/"legal"/(target+".npz")
    trace=path.with_suffix(".csv")
    history_digest=digest(trace)
    records=read_csv(trace)
    require(records,"empty trajectory "+str(trace))
    t,c,l=(np.array([float(r[k]) for r in records]) for k in ("sec","cpu","train"))
    with np.load(path) as z:
        require({"x","V","idx","sha","budget"}<=set(z.files),"incomplete endpoint "+str(path))
        idx=int(z["idx"].item())
        budget=float(z["budget"].item())
        training_sha=z["sha"].item()
        if isinstance(training_sha,bytes): training_sha=training_sha.decode()
        require(digest(legal)==training_sha,"different training packet "+target)
        require(0<=idx<len(records) and idx==z["idx"].item(),"invalid selected index")
        require(z["V"].shape==(K,K),"wrong material moment dimensions")
    require(np.all(np.isfinite(t)) and np.all(t>=0) and np.all(np.isfinite(c))
            and np.all(c>=0) and budget>=0,"invalid time receipt")
    good=(t<=budget)&np.isfinite(l)&(l>=0)
    require(good[idx] and l[idx]==l[good].min(),"not the best in-budget original-wave error "+str(path))
    if records[idx].get("residual","")!="":
        require(0<=float(records[idx]["residual"])<1e-8,"uncertified training endpoint")
    return dict(target=target,method=method,selected=idx,selected_s=t[idx],budget=budget,
                audits=len(t),wall=t[-1],cpu=c[-1],train=l[idx],
                stop="timeout" if t[-1]>budget else records[-1].get("reason",""),
                history_sealed=int(trace.relative_to(run).as_posix() in receipt),
                history_sha256=history_digest,legal_sha256=training_sha,prediction_sha256=receipt[path.relative_to(run).as_posix()])

def read_prediction(path):
    with np.load(path) as z:
        x=np.asarray(z["x"]).ravel()
        V=np.asarray(z["V"])
        require(np.isrealobj(x) and x.size and np.isfinite(x).all(),"invalid real image")
        m=round(x.size**(1/3))
        require(m**3==x.size,"image is not cubic")
        require(np.isfinite(V).all() and norm(V.imag)<1e-10*(1+norm(V)),"invalid V")
        require(norm(V-V.T)<1e-8*(1+norm(V)),"asymmetric V")
        return x.astype(float),m,V.real.astype(float)

def run_grade(run,cohort):
    folder=ROOT/cohort
    receipt,jobs=read_seal(run)
    decisions={path:check_decision(run,folder,path,receipt) for _,_,path in jobs}
    # Re-solve the sealed V independently. No shape, level or prior reference enters here.
    lam=basis(2,(K-26)//2)[1]
    require(len(lam)==K,"wrong cutoff")
    blank=measure(FREQ,lam,np.zeros((K,K)))[0]
    predictions={}
    for target,method,path in jobs:
        x,m,V=read_prediction(path)
        S,H,cert=measure(FREQ,lam,V)
        require(max(cert["residual"],cert["recovery"])<1e-8,"physical replay failure")
        with np.load(folder/"legal"/(target+".npz")) as z:
            require(z.files==["data"] and z["data"].shape==S[:-1].shape,"bad training packet")
            obs=z["data"]
        train=ratio(norm(S[:-1]-obs),norm(obs-blank[:-1]))
        gap=abs(train-decisions[path]["train"])
        require(gap<1e-8,"V gives a different original-wave training score "+str(path))
        predictions[path]=(S,H,cert,gap,pole(lam,V))

    manifest=folder/"manifest.csv"
    ledger={r["target"]:r for r in read_csv(manifest)} if manifest.exists() else {}
    result=[]
    cache={}
    previous=None
    for target,method,path in jobs:
        if target!=previous:
            reference=folder/"offline"/(target+".npz")
            if ledger:
                rec=ledger[target]
                require(digest(reference)==rec["offline_sha256"]
                        and rec["legal_sha256"]==decisions[path]["legal_sha256"],"archive digest mismatch")
            with np.load(reference) as data:
                w=dict(data)
            with np.load(folder/"legal"/(target+".npz")) as z:
                require(np.array_equal(w["sn32"][:-1],z["data"]),"wrong hidden reference pair")
            for n in (32,24):
                a=str(n)
                require(len(w["xs"+a].ravel())==n**3 and w["V"+a].shape==(K,K),"wrong truth dimensions")
                s,h,truth_audit=measure(FREQ,lam,w["V"+a])
                require(norm(s-w["S"+a])<1e-8 and norm(h-w["H"+a])<1e-8,
                        "hidden material moment does not reproduce archived clean waves")
            previous=target
            cache={}
            truth={n:pole(lam,w["V"+str(n)]) for n in (32,24)}
        x,m,V=read_prediction(path)
        S,H,cert,gap,pr=predictions[path]
        for n in (32,24):
            if (n,m) not in cache: cache[n,m]=projection(w["xs"+str(n)],n,m)
            mat=material(x,cache[n,m])
            errors=waves((S,H),w,n)
            if n==32:
                require(abs(errors["fitn"]-decisions[path]["train"])<1e-8,
                        "mismatch in the archived primary training score")
            hold=max(errors["H1"],errors["H2"])<.30
            tr=truth[n]
            V0=w["V"+str(n)]
            result.append(dict(cohort=cohort,case=str(w["case"]),family=str(w["family"]),eps=int(w["eps"]),
                  reference=n,mesh=m,**decisions[path],fitn_gap=gap,**cert,**mat,**errors,
                  pass_fine=int(mat["fine_rel"]<.50 and mat["fine_iou"]>.50 and hold),
                  pass_projected=int(mat["rel"]<.50 and mat["iou"]>.50 and hold),
                  V_rel=ratio(norm(V-V0),norm(V0)),V_grid_rel=ratio(norm(w["V24"]-w["V32"]),norm(w["V32"])),
                  **{"true_pole_"+k:v for k,v in tr.items()},**{"pred_pole_"+k:v for k,v in pr.items()},
                  pole_gap=np.hypot(tr["re"]-pr["re"],tr["im"]-pr["im"])))
    require(len(result)==2*len(jobs),"missing scores")
    require(read_seal(run)[0]==receipt,"receipt changed during scoring")
    for _,_,path in jobs:
        require(digest(path.with_suffix(".csv"))==decisions[path]["history_sha256"],"trajectory changed during scoring")
    temp=run/"scores.tmp.csv"
    with temp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    temp.replace(run/"scores.csv")
    print(cohort,len(jobs),"sealed endpoints,",len(result),"scores, maximum replay error",
          max(r["fitn_gap"] for r in result),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True)
    parser.add_argument("--cohort",choices=("fixed","fresh"),required=True)
    args=parser.parse_args()
    run=ROOT/args.run
    require(run.resolve().is_relative_to(ROOT.resolve()) and run.resolve()!=ROOT.resolve(),"invalid run folder")
    run_grade(run,args.cohort)
