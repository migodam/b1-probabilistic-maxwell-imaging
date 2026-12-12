"""Offline fine-grid data only. One physical system per atomic checkpoint.

Run multiple CPU workers in the same output directory. Task locks allow
surviving workers to resume on incomplete systems after interruption.
"""
import sys
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P2 = ROOT/"research/pm_ext_p2_fixedpoint_spectral_20261212/acquisition"
OUTPUT = ROOT/".artifacts"/HERE.parent.name/HERE.name
sys.path.insert(0, str(P2))
import fine  # Sets BLAS/OMP thread limits before NumPy import.
from fine import (FIT_FREQS, FREQUENCIES, TARGETS, contrast, write_json, write_npz)
from block import BlockFixture
from scipy.fft import fftn
import scipy
import numpy as np

import argparse
from collections import Counter
import fcntl
import json
import platform
import resource
from time import perf_counter, process_time
import traceback

NAMES = tuple(f"{kind}_e{eps:02d}" for kind in ("shell","hollow","gap")
              for eps in (6,9,12))
LEGACY = {"shell_e09":"eccentric_core_shell_high","hollow_e09":"hollow_cube_high"}
NEW = ("gap_e06","shell_e06","hollow_e06","gap_e09","gap_e12","shell_e12","hollow_e12")
assert set(NAMES) == set(NEW) | set(LEGACY)
FAMILY = {"shell":"eccentric_core_shell","hollow":"hollow_cube","gap":"unequal_spheres"}
SUBS = np.array(list(np.ndindex(4,4,4)),dtype=float)/4 - 3/8

def parts(name):
    family,eps = name.split("_e")
    assert name in NAMES
    return family,int(eps)-1

def density(points,h,kind):
    """Per-cell samples before scaling by peak contrast. Keep both gap densities."""
    fractions = np.zeros((2 if kind=="gap" else 1, len(points)))
    if kind=="gap":
        origin=np.array([-.006,.013,-.007])
        axis=np.array([1.,.17,.12])
        axis/=np.linalg.norm(axis)
        radii=(.246,.188)
        centers=(origin-(radii[0]+.018)*axis, origin+(radii[1]+.018)*axis)
    for off in SUBS:
        p=points+h*off
        if kind=="gap":
            for j in range(2):
                v=p-centers[j]
                fractions[j] += np.einsum("ij,ij->i",v,v) < radii[j]**2
        else:
            old=contrast(p,FAMILY[kind])
            if kind=="shell":
                fractions[0]+=np.where(old==4.4, 1., np.where(old==1.5,5/8,0.))
            else:
                fractions[0]+=old>0.
    assert np.max(fractions.sum(axis=0))==len(SUBS)
    return fractions/len(SUBS)

def gap_interaction(model,fields,pieces,peak):
    """Separate each sphere's contribution to total field in the other one."""
    t=perf_counter()
    before=model.ledger['green_apply_rhs']
    exact=fftn(model._stencil.astype(np.complex128),axes=(-3,-2,-1),workers=1)
    result={}
    for sender in (0,1):
        receiver=1-sender
        src=model.alpha*peak*pieces[sender].reshape(model.shape)
        test=np.sqrt(pieces[receiver]).reshape(model.shape)
        received=np.empty(model.ports)
        incident=np.empty(model.ports)
        for i in range(0,model.ports,model.batch):
            sl=slice(i,i+model.batch)
            y=model._apply_green(src*fields[sl],kernel=exact)
            received[sl]=model._norms(y*test)
            incident[sl]=model._norms(model._B[sl]*test)
        key=f"sphere{sender+1}_to_{receiver+1}"
        result[key]=float(np.linalg.norm(received)/np.linalg.norm(incident))
        result[key+"_by_rhs"]=(received/incident).tolist()
        result[key+"_16"]=float(np.linalg.norm(received[:16])/np.linalg.norm(incident[:16]))
    result["shared_cells"]=int(np.count_nonzero(np.prod(pieces,axis=0)))
    result["seconds"]=perf_counter()-t
    result["green_rhs"]=model.ledger['green_apply_rhs']-before
    return result

def folder(base,n):
    return base if n==24 else base/"ref32"

def filename(base,n,name,f):
    return folder(base,n)/"checkpoints"/f"{name}_{f:.2f}.npz"

def read_checkpoint(base,n,name,f):
    with np.load(filename(base,n,name,f)) as a:
        rec=json.loads(str(a["receipt"]))
        assert (rec["frequency"],rec["n_truth"],rec["name"])==(f,n,name)
        assert rec["max_original_residual"] < 1e-5
        assert a["s"].shape==a["blank"].shape==(18,18)
        assert np.isfinite(a["s"]).all() and np.isfinite(a["blank"]).all()
        return a["x"],a["s"],a["blank"],rec

def cpu_model():
    path=Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":",1)[1].strip()
    return platform.processor()

def solve(model,base,name,n,f,item,args):
    started,cpu=perf_counter(),process_time()
    print("Start",n,name,f,flush=True)
    if model is None or model.n!=n or model.freq!=f:
        model=BlockFixture(n,f,fine=True,held=True,fft_workers=1)
        reused=False
    else:
        model.ledger=Counter(fixture_setup_wall_s=0.)
        reused=True
    kind,peak=parts(name)
    fractions=density(model.points,model.h,kind)
    x=(peak*fractions.sum(axis=0)).reshape(model.shape)
    model.restart_override=min(args.restart, (3*int(np.count_nonzero(x))-1)//model.ports-1)
    assert model.restart_override>0
    try:
        s,_,cache,residual=model.evaluate(x.ravel())
        if not np.isfinite(s).all() or not np.isfinite(residual) or residual >= 1e-5:
            raise ArithmeticError(f"Original VIE residual {residual}")
        coupling=gap_interaction(model,cache["fields"],fractions,peak) if kind=="gap" else {}
        receipt={"frequency":f,"name":name,"n_truth":n,"device":"cpu",
                 "cpu_model":cpu_model(),"backend":getattr(model,"backend",{}),
                 "numpy":np.__version__,"scipy":scipy.__version__,"reused_fixture":reused,
                 "peak_rss_bytes":int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=="darwin" else 1024),
                 "max_singular_S16":float(np.linalg.svd(s[:16,:16],compute_uv=False)[0]),
                 **model.last_audit,"gap_interaction":coupling,"ledger":dict(model.ledger),
                 "wall_s":perf_counter()-started,"cpu_s":process_time()-cpu}
        write_npz(item,x=x,s=s,blank=model.background_S,receipt=json.dumps(receipt,allow_nan=False))
        print("Done",n,name,f,"residual",residual,"wall_s",receipt["wall_s"],
              "MVP",model.ledger["green_apply_rhs"],flush=True)
    except Exception as exc:
        record={"name":name,"n":n,"frequency":f,"device":"cpu","wall_s":perf_counter()-started,
                "cpu_s":process_time()-cpu,"ledger":dict(model.ledger),"reason":str(exc),"trace":traceback.format_exc()}
        write_json(item.with_suffix(f".{os.getpid()}.failed.json"),record)
        raise
    return model

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n",type=int,nargs="+",choices=[24,32],default=[24,32])
    p.add_argument("--names",nargs="+",choices=NEW,default=NEW)
    p.add_argument("--freq",type=float,nargs="+",choices=FREQUENCIES,default=[4.2,3.6,3.,2.4,4.6])
    p.add_argument("--dest",type=Path,default=OUTPUT)
    p.add_argument("--restart",type=int,default=166)
    args=p.parse_args()
    failures=0
    model=None
    for n in args.n:
        for f in args.freq:
            for name in args.names:
                item=filename(args.dest,n,name,f)
                if item.exists():
                    read_checkpoint(args.dest,n,name,f)
                    continue
                item.parent.mkdir(parents=True,exist_ok=True)
                with item.with_suffix(".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if item.exists(): continue
                    try:
                        model=solve(model,args.dest,name,n,f,item,args)
                    except Exception:
                        failures+=1
                        traceback.print_exc()
                        model=None
    print("Worker completed with",failures,"failures",flush=True)
    if failures: raise SystemExit(1)

if __name__=="__main__":
    main()
