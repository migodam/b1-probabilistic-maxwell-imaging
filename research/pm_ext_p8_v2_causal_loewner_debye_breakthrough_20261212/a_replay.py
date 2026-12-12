"""Independent replay of selected modal strengths and selection logic, no labels."""
from pathlib import Path
import os,json
for e in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[e]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/".artifacts"/HERE.name/"a"

def cauchy_hsv(p,R):
    # Complex diagonal realization, independent of real Lyapunov solver.
    poles=[p,p.conjugate()] if p.imag else [p]
    Rlist=[R,R.conj()] if p.imag else [R]
    I=np.eye(len(R))
    P=np.block([[-I/(a+b.conjugate()) for b in poles] for a in poles])
    Z=np.block([[-(Rlist[i].conj().T@Rlist[j])/(a.conjugate()+b)
                 for j,b in enumerate(poles)] for i,a in enumerate(poles)])
    return float(np.sqrt(max(0,np.linalg.eigvals(P@Z).real.max())))


high_precision=[]


def mp_hsv(p,R):
    # Repeat the potentially ill-conditioned complex Gramian product to 70 digits.
    import mpmath as mp
    with mp.workdps(70):
        z=mp.mpc(complex(p))
        n=len(R)
        poles=[z,mp.conj(z)] if p.imag else [z]
        mats=[mp.matrix(R.tolist())]
        if p.imag:
            mats.append(mp.matrix(R.conj().tolist()))
        dim=n*len(poles)
        P,Z=mp.zeros(dim,dim),mp.zeros(dim,dim)
        for i,a in enumerate(poles):
            for j,b in enumerate(poles):
                block=(slice(i*n,(i+1)*n),slice(j*n,(j+1)*n))
                P[block]=-mp.eye(n)/(a+mp.conj(b))
                Z[block]=-(mats[i].H*mats[j])/(mp.conj(a)+b)
        vals=mp.eig(P*Z,left=False,right=False)
        return float(mp.sqrt(max(mp.re(v) for v in vals)))


def impulse_hsv(p,R):
    # Real time-domain Hankel kernel using orthonormalized decaying cos/sin.
    a,b=-p.real,p.imag
    if not b:
        return float(np.linalg.norm(R,2)/(2*a))
    D=a*a+b*b
    G=np.array([[1/(4*a)+a/(4*D), b/(4*D)],[b/(4*D), b*b/(4*a*D)]])
    L=np.kron(np.linalg.cholesky(G),np.eye(len(R)))
    M=2*np.block([[R.real,-R.imag],[-R.imag,-R.real]])
    return float(np.linalg.norm(L.T@M@L,2))


def modal(z,name,row,scale):
    n=int(z["n"])
    c=z[name+"_coeff"]
    s=1j*(z["frequency_hz"][:,None]/1e9)
    y=c[0]+s*c[1]+c[2]/s
    assert len(c)==row["order"]+3
    j=3
    err=0.
    naive=0.
    for p,m in zip(z[name+"_poles"],row["modes"],strict=True):
        assert p.real<0
        r=c[j].astype(complex)
        j+=1
        if p.imag:
            r+=1j*c[j]
            y+=r.conj()/(s-p.conjugate())
            j+=1
        y+=r/(s-p)
        i1,i2=np.triu_indices(n)
        R=np.empty((n,n),complex)
        R[i1,i2]=R[i2,i1]=r
        complex_h=cauchy_hsv(p,R)/scale
        relative=impulse_hsv(p,R)/scale
        naive=max(naive,abs(complex_h-m["hnorm"])/max(1e-14,m["hnorm"]))
        err=max(err,abs(relative-m["hnorm"])/max(1e-14,m["hnorm"]))
        if max(abs(relative-m["hnorm"]),abs(complex_h-m["hnorm"]))>1e-6*m["hnorm"]:
            high=mp_hsv(p,R)/scale
            high_precision.append((Path(z.zip.filename).stem,name,m["i"],high,
                abs(relative-high)/high,abs(complex_h-high)/high,abs(m["hnorm"]-high)/high))
            assert abs(relative-high)<1e-9*high
        q=abs(p)/(-2*p.real)
        narrow=.45<=p.imag<=4.05 and (q>80 or -p.real<.0125)
        reject=relative<(.005 if narrow else .00025) or q>400
        assert bool(reject)==bool(m["reject"])
    assert j==len(c)
    pred=z[name+"_q"][:,*np.triu_indices(n)]
    delta=np.linalg.norm(y-pred)/max(np.linalg.norm(pred),1e-16)
    assert delta<1e-7
    if err>=1e-6:
        print("Caution",Path(z.zip.filename).stem,name,delta,err,flush=True)
    return float(delta),err,naive


def best(bank,ic,screen):
    return min((r for r in bank if not screen or r["admitted"]),key=lambda r:r[ic])


def selection(d,method):
    candidates=[r for r in d["candidates"] if not r["failure"]]
    for r in candidates:
        k,N=r["k"],d["N"]
        assert abs(r["aicc"]-r["sse"]-2*k*N/(N-k-1))<1e-8*(1+abs(r["sse"]))
        assert abs(r["bic"]-r["sse"]-k*np.log(N))<1e-8*(1+abs(r["sse"]))
        assert bool(r["admitted"])==(not any(m["reject"] for m in r["modes"]))
    first=[r for r in candidates if not r["pruned"] and r["order"]<=8]
    extend=not first or best(first,"aicc",False)["sse"]>2*d["N"]
    assert extend==d["expanded"]
    pre=[r for r in candidates if not r["pruned"] and r["order"]<=(16 if extend else 8)]
    if method in ("v1","hsv_only","bic_only"):
        entry=best(pre,"bic" if method=="bic_only" else "aicc",method=="hsv_only")
    else:
        entry=best(candidates,"bic",True)
    assert entry["index"]==d["selected"][method] and entry["certified"]
    return entry


def replay():
    high_precision.clear()
    manifest=json.loads((BASE/"sealed.json").read_text())
    names=["v1","minimal","robust","hsv_only","bic_only"]
    checks=np.zeros(3)
    entries=[]
    total=0
    for key in manifest["ids"]:
        with np.load(BASE/"predictions"/(key+".npz"),allow_pickle=False) as z:
            meta=json.loads((BASE/"predictions"/(key+".json")).read_text())
            assert meta["id"]==key
            assert np.flatnonzero(z["dropped"]).tolist()==meta["dropped_bins"]
            assert np.flatnonzero(z["phase_rad"]).tolist()==meta["rephased_bins"]
            assert int(z["shift_bins"])==meta["shift"]
            for method in names:
                d=(meta["robust_fit"] or meta["fit"]) if method=="robust" else meta["fit"]
                name="minimal" if method=="robust" else method
                row=selection(d,name)
                detail=modal(z,method,row,d["scale"])
                checks=np.maximum(checks,detail)
                entries.append((key,method,*detail))
                total+=1
    assert total==manifest["N"]*len(names)
    out=dict(observations=manifest["N"],models=total,
             max_relative_q=checks[0],max_relative_hsv=checks[1],naive_complex_max=checks[2],
             precision_replayed_modes=len(high_precision),
             max_impulse_vs_mp=max((x[4] for x in high_precision),default=0),
             max_cauchy_vs_mp=max((x[5] for x in high_precision),default=0),
             max_original_vs_mp=max((x[6] for x in high_precision),default=0),
             impulse_exceed_rel_1e_minus6=sum(x[3]>1e-6 for x in entries),
             naive_exceed_rel_1e_minus6=sum(x[4]>1e-6 for x in entries),
             scope="all raw/registered selections and direct partial-fraction + real impulse-kernel + complex Cauchy Gramian replay")
    print(out)
    import csv
    with (HERE/"evidence"/"a_fit_mp.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["id","method","group","hnorm_70digits","rel_impulse","rel_cauchy","rel_original"])
        writer.writerows(high_precision)
    with (HERE/"evidence"/"a_fit_replay.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["id","method","rel_q","rel_hsv_impulse","rel_hsv_complex"])
        writer.writerows(entries)
    (HERE/"evidence"/"a_fit_replay.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    replay()
