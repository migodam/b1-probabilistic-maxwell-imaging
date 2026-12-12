"""Sealed endpoint replay using independent complex128 CPU linear solves."""
import os
for key in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
            "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import json
from time import perf_counter, process_time
import traceback
import numpy as np
from scipy.fft import fftn, next_fast_len
from scipy.sparse.linalg import bicgstab, gmres, LinearOperator
from b_model import BASE, CASES, FREQ, HERE, RUN, CPUFixture, contract
from subcell import prolong, restrict

METHODS = ("const","ind","debye_L2","debye_JTV","multi_JTV")
OUT = RUN/"readout"
GROUPS = ("coded","h1","h2","h12")


def inventory():
    """Read both manifests, then require all 48 files before opening any submitted arrays."""
    batches = [(RUN,METHODS),(RUN/"cone",("cone_JTV",))]
    if not all((root/"sealed.json").is_file() for root,_ in batches):
        raise RuntimeError("Require b/sealed.json and b/cone/sealed.json")
    paths = {}
    for root,methods in batches:
        manifest = json.loads((root/"sealed.json").read_text())
        expected = {f"predictions/{case}_{method}.npz" for case in CASES for method in methods}
        names = manifest["files"]
        if manifest.get("complete") is not True or len(names)!=len(expected) or set(names)!=expected:
            raise RuntimeError(f"Incomplete or incompatible inventory at {root}")
        for case in CASES:
            for method in methods:
                key = f"{case}_{method}"
                name = root/"predictions"/f"{key}.npz"
                if not name.is_file():
                    raise FileNotFoundError(name)
                paths[key] = name
    return paths


class CPU128(CPUFixture):
    """Same Galerkin stencil as the MPS original-equation audit, independent iterative solve."""

    def __init__(self,n,f):
        super().__init__(n,f,held=True,fine=True,fft_workers=1)
        self._B = self._B128
        self._kernel = fftn(self._stencil.astype(np.complex128),axes=(-3,-2,-1),workers=1)

    def reduced(self, chi):
        """Exact support restriction. An FFT on the reduced bounding box has no periodic images."""
        points = np.nonzero(chi)
        box = tuple(slice(int(a.min()),int(a.max())+1) for a in points)
        shape = tuple(s.stop-s.start for s in box)
        pads = tuple(next_fast_len(2*n-1) for n in shape)
        if np.prod(pads) >= self.pad**3:
            return np.s_[:,:,:], self._kernel
        if self._cached_crop is None or self._cached_crop[0]!=shape:
            axis = [np.arange(1-n,n) for n in shape]
            old = np.ix_(*(a%self.pad for a in axis))
            new = np.ix_(*(a%p for a,p in zip(axis,pads)))
            grid = np.zeros((6,)+pads,complex)
            grid[(slice(None),)+new] = self._stencil[(slice(None),)+old]
            self._cached_crop = shape, fftn(grid,axes=(-3,-2,-1),workers=1,overwrite_x=True)
        return box,self._cached_crop[1]

    def _field_solutions(self,x,source,initial,*,matched=False):
        if matched or initial is not None:
            raise ValueError("This independent replay starts with the diagonal open-field estimate")
        chi = np.asarray(x,dtype=np.complex128).reshape(self.shape)
        box,kernel = self.reduced(chi)
        inside = (slice(None),)+box
        contrast = np.ascontiguousarray(chi[box])
        shape = (3,)+contrast.shape
        size = int(np.prod(shape))
        diag = 1.-self.self_term*contrast
        count = len(source)
        fields = np.empty_like(source,dtype=np.complex128)
        residuals = np.empty(count)
        self.ledger["forward_solve_rhs"] += count
        self.ledger["original_audit_rhs"] += count

        def multiply(v):
            current = contrast*v.reshape(shape)
            result = self._apply_green(current[None,...],kernel=kernel)[0]
            return v-result.ravel()

        op = LinearOperator((size,size),dtype=complex,matvec=multiply)
        pre = LinearOperator((size,size),dtype=complex,matvec=lambda r:(r.reshape(shape)/diag).ravel())
        for j,b in enumerate(source):
            rhs = np.ascontiguousarray(b[inside]).reshape(-1)
            sol,info = bicgstab(op,rhs,x0=pre@rhs,M=pre,maxiter=55,rtol=1e-9,atol=0.)
            if (info!=0 or not np.isfinite(sol).all() or
                    np.linalg.norm(op@sol-rhs)>2e-8*np.linalg.norm(rhs)):
                self.ledger["gmres_rhs"] += 1
                guess=sol if np.isfinite(sol).all() and np.linalg.norm(op@sol-rhs)<np.linalg.norm(rhs) else pre@rhs
                sol,_ = gmres(op,rhs,x0=guess,M=pre,restart=40,maxiter=12,rtol=1e-9,atol=0.)
            # Outside the bounding box chi=0. The full-grid product determines that
            # field exactly and is independent of all exterior field values.
            polarization = np.zeros_like(b)
            polarization[inside] = contrast*sol.reshape(shape)
            full = b+self._apply_green(polarization[None,...])[0]
            residuals[j] = np.linalg.norm(full[inside].ravel()-sol)/np.linalg.norm(b)
            full[inside] = sol.reshape(shape)
            fields[j] = full
        if not np.isfinite(residuals).all() or residuals.max()>3e-6:
            raise ArithmeticError(f"CPU complex128 original residual {residuals.max():.3g}")
        return fields,residuals


def relative(x,y):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-30))


def full_load(s,g):
    """Load through all sixteen equations. Also verify the contract's Schur solve."""
    active = np.asarray(contract.ACTIVE)
    passive = np.setdiff1d(np.arange(16),active)
    loop = np.zeros((len(g),16),complex)
    loop[:,passive] = g
    drive = np.linalg.solve(np.eye(16)-loop[:,:,None]*s[:16,:16],np.eye(16)[:,active])
    w,h = s[active,:16]@drive,s[16:,:16]@drive
    gap = max(relative(w,contract.coded(s[:16,:16],g)),
              relative(h,contract.held_probe_response(s,g)))
    if gap>1e-11 or not np.isfinite(gap):
        raise ArithmeticError(f"Direct and Schur loads disagree by {gap}")
    return w,h,gap


def compute(fixture,eps,gamma):
    t,c=perf_counter(),process_time()
    fixture.ledger.clear()
    s,_,_,residual=fixture.evaluate(eps/BASE-1.)
    w,h,gap=full_load(s,gamma)
    audit=dict(frequency=fixture.freq,n=fixture.n,**fixture.last_audit,
               max_gamma=float(abs(gamma).max()),max_coded_norm=float(np.linalg.norm(w,2,axis=(1,2)).max()),
               loading_relative=gap,ledger=dict(fixture.ledger),
               wall_s=perf_counter()-t,cpu_s=process_time()-c)
    if (not np.isfinite(s).all() or residual>3e-6 or audit["max_gamma"]>=1 or
            audit["main_min_hermitian_z"]< -1e-6 or audit["main_spectral_norm_s"]>1+1e-6 or
            audit["max_coded_norm"]>1+1e-6):
        raise ArithmeticError(audit)
    return s,w,h,audit


def material(archive):
    eps = archive["eps"]
    if eps.shape!=(7,16,16,16) or not np.isfinite(eps).all() or eps.imag.min()< -1e-10:
        raise ValueError("Invalid submitted spectrum")
    return eps


def compare(reference,replay):
    result={}
    for name in GROUPS:
        a,b = reference[name],replay[name]
        if a.shape!=b.shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid submitted waves: {name}")
        delta = a-b
        packed = contract.take_upper(delta) if name in ("coded","h2") else delta.ravel()
        result[name+"_relative"]=relative(b,a)
        result[name+"_abs_peak"]=float(abs(delta).max())
        result[name+"_rms"]=float(np.linalg.norm(packed)/np.sqrt(packed.size))
    return result


def replay16(path,target,fixtures,gamma):
    t,c=perf_counter(),process_time()
    with np.load(path,allow_pickle=False) as original:
        eps = material(original)
        states,w,h,audit=zip(*(compute(fixture,e,g) for fixture,e,g in zip(fixtures,eps,gamma,strict=True)))
        replay=dict(coded=np.stack(w[:-1]),h1=np.stack(h[:-1]),h2=w[-1],h12=h[-1])
        differences=compare(original,replay)
    contract.write_npz(target,replay_s=np.stack(states),
                       **{"replay_"+k:v for k,v in replay.items()},
                       replay_audit=json.dumps(audit,allow_nan=False),
                       differences=json.dumps(differences,allow_nan=False),
                       replay_wall_s=perf_counter()-t,replay_cpu_s=process_time()-c,
                       replay_max_residual=max(a["max_original_residual"] for a in audit))


def readout32(path,checkpoint,target,fixture,gamma):
    t,c=perf_counter(),process_time()
    with np.load(path,allow_pickle=False) as original:
        eps=material(original)
        sub=prolong(eps)
        discrepancy=np.abs(restrict(sub)-eps)
        if sub.shape!=(7,32,32,32) or not np.isfinite(sub).all() or sub.imag.min() < -1e-10:
            raise ValueError("Invalid prolongation")
    expand_wall_s=perf_counter()-t
    s,w,h,audit=compute(fixture,sub[-1],gamma[-1])
    with np.load(checkpoint,allow_pickle=False) as saved:
        arrays={k:saved[k] for k in saved.files}
    contract.write_npz(target,**arrays,s=s,h2=w,h12=h,
                       audit=json.dumps(audit,allow_nan=False),max_residual=audit["max_original_residual"],
                       wall_s=perf_counter()-t,cpu_s=process_time()-c,expand_wall_s=expand_wall_s,
                       parent_abs_peak=discrepancy.max(),parent_rms=np.sqrt(np.mean(discrepancy**2)))


def record(name,fields):
    with (OUT/f"{name}.jsonl").open("a") as stream:
        stream.write(json.dumps(fields,allow_nan=False)+"\n")


def save_csv(name,rows):
    path=HERE/"evidence"/f"b_check_replay{name}.csv"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(paths,gamma):
    t,c=perf_counter(),process_time()
    rows,checks=[],[]
    for name,origin in paths.items():
        target = OUT/(name+".npz")
        case,method=name.split("_",1)
        with np.load(target,allow_pickle=False) as data:
            row = {k:float(data[k]) for k in ("replay_wall_s","replay_cpu_s","replay_max_residual",
                         "wall_s","cpu_s","max_residual","expand_wall_s","parent_abs_peak","parent_rms")}
            audits=json.loads(str(data["replay_audit"]))+[json.loads(str(data["audit"]))]
            states=list(data["replay_s"])+[data["s"]]
            for i,(s,a) in enumerate(zip(states,audits,strict=True)):
                f=FREQ[min(i,6)]
                n=16 if i<7 else 32
                if a["frequency"]!=f or a["n"]!=n or a["max_original_residual"]>3e-6:
                    raise ArithmeticError((name,n,f))
                w,h,_=full_load(s,gamma[min(i,6)])
                pair=(data["replay_coded"][i],data["replay_h1"][i]) if i<6 else (
                      (data["replay_h2"],data["replay_h12"]) if i==6 else (data["h2"],data["h12"]))
                np.testing.assert_allclose(w,pair[0],atol=1e-13,rtol=1e-12)
                np.testing.assert_allclose(h,pair[1],atol=1e-13,rtol=1e-12)
                ledger=a["ledger"]
                checks.append(dict(case=case,method=method,n=n,f=f,
                         **{k:a[k] for k in ("max_original_residual","impedance_reciprocity",
                            "main_min_hermitian_z","main_spectral_norm_s","max_coded_norm","max_gamma",
                            "loading_relative","wall_s","cpu_s")},
                         **{k:ledger.get(k,0) for k in ("forward_solve_rhs","original_audit_rhs",
                                                      "green_apply_rhs","gmres_rhs")}))
            with np.load(origin,allow_pickle=False) as reference:
                diffs=compare(reference,{k:data["replay_"+k] for k in GROUPS})
            recorded=json.loads(str(data["differences"]))
            for k,v in diffs.items():
                np.testing.assert_allclose(v,recorded[k],atol=1e-14,rtol=1e-12)
            rows.append(dict(case=case,method=method,**row,**diffs))
    assert len(checks)==8*len(paths)
    save_csv("",rows)
    save_csv("_physics",checks)
    peaks={k:max(r[k] for r in rows) for k in diffs}
    summary={}
    for n in (16,32):
        part=[row for row in checks if row["n"]==n]
        costs=["replay_wall_s","replay_cpu_s"] if n==16 else ["wall_s","cpu_s"]
        summary[str(n)]=dict(calls=len(part),min_z=min(a["main_min_hermitian_z"] for a in part),
            **{k:sum(r[k] for r in rows) for k in costs},
            **{k:sum(a[k] for a in part) for k in ("forward_solve_rhs","original_audit_rhs",
                                                   "green_apply_rhs","gmres_rhs")},
            **{k:max(a[k] for a in part) for k in ("max_original_residual","impedance_reciprocity",
                "main_spectral_norm_s","max_coded_norm","max_gamma","loading_relative")})
    costs={k:[json.loads(line) for line in (OUT/f"{k}.jsonl").read_text().splitlines()]
           for k in ("runs","setups") if (OUT/f"{k}.jsonl").is_file()}
    report=dict(complete=True,files=[n+".npz" for n in paths],max_difference=peaks,
                physics=summary,wall_score_s=perf_counter()-t,cpu_score_s=process_time()-c,**costs)
    contract.write_json(HERE/"evidence/b_check_replay.json",report)
    contract.write_json(OUT/"complete.json",report)
    print("Complete",len(rows),"endpoints",peaks,summary,flush=True)


def main():
    paths=inventory()
    with np.load(RUN/"legal/design.npz",allow_pickle=False) as design:
        gamma=design["gamma"]
    if gamma.shape!=(7,24,12) or abs(gamma).max()>=1. or not np.isfinite(gamma).all():
        raise ValueError("Invalid nominal switch array")
    OUT.mkdir(parents=True,exist_ok=True)
    t0,c0=perf_counter(),process_time()
    finished={16:0,32:0}
    faults=[]
    try:
        for n in (16,32):
            fixtures=None
            for name,origin in paths.items():
                target=OUT/(name+".npz")
                stage=OUT/"checkpoints"/(name+".npz")
                if target.exists() or (n==16 and stage.exists()) or (n==32 and not stage.exists()):
                    continue
                if fixtures is None:
                    t,c=perf_counter(),process_time()
                    fixtures = [CPU128(n,f) for f in (FREQ if n==16 else FREQ[-1:])]
                    record("setups",dict(n=n,wall_s=perf_counter()-t,cpu_s=process_time()-c))
                t,c=perf_counter(),process_time()
                try:
                    if n==16:
                        replay16(origin,stage,fixtures,gamma)
                    else:
                        readout32(origin,stage,target,fixtures[0],gamma)
                        # Do not retain duplicate checkpoints once reproduced in the final archive.
                        with np.load(stage,allow_pickle=False) as a,np.load(target,allow_pickle=False) as b:
                            for k in a.files:
                                np.testing.assert_array_equal(a[k],b[k])
                        stage.unlink()
                    finished[n]+=1
                    print(f"{name} {n}^3 {perf_counter()-t:.3f} s",flush=True)
                except Exception:
                    faults.append((name,n))
                    record("failures",dict(key=name,n=n,error=traceback.format_exc(),
                             wall_s=perf_counter()-t,cpu_s=process_time()-c))
                    print("Failure retained",name,n,flush=True)
            del fixtures
    finally:
        record("runs",dict(new=finished,failures=faults,wall_s=perf_counter()-t0,cpu_s=process_time()-c0))
    if faults:
        raise RuntimeError(f"Incomplete replay, see {OUT}/failures.jsonl")
    summarize(paths,gamma)


if __name__=="__main__":
    main()
