"""Offline conversion of certified full-wave references to the frozen views.

The only online inputs are legal/design.npz and legal/<name>.npz.
The latter is available once all four fit frequencies have arrived.
"""
from collect import (ROOT, P2, OUTPUT, NEW, LEGACY, FAMILY, parts, read_checkpoint,
                     filename,folder, FREQUENCIES, FIT_FREQS, TARGETS, write_json, write_npz)
from fine import (ACTIVE, PORT_COUNT, SEED, acquisition_times, coded, held_probe_response,
                  load_states, parent_grid, thermal)
from pathlib import Path
import argparse
import hashlib
import shutil
import numpy as np

OLD=ROOT/".artifacts"/P2.parent.name/P2.name
VIEWS=("coded","fixed","ideal","h1","h2")

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def reuse(src,dest):
    """Retain previously exposed e09 observations bit-for-bit."""
    for n in (24,32):
        before,after=folder(src,n),folder(dest,n)
        pairs=[("legal/design.npz","legal/design.npz")]
        for name,orig in LEGACY.items():
            for role,ext in (("legal",".npz"),("vault",".npz"),("vault","_audit.json")):
                pairs.append((f"{role}/{orig}{ext}",f"{role}/{name}{ext}"))
        for left,right in pairs:
            a,b=before/left,after/right
            if not a.exists() and (before/right).exists():
                # A replay bundle can itself supply both previously exposed cases.
                a=before/right
            b.parent.mkdir(parents=True,exist_ok=True)
            if not b.exists():
                shutil.copy2(a,b)
            if a.exists() and checksum(a)!=checksum(b):
                raise ValueError(f"Inconsistent legacy copy {a}, {b}")

def draw_tolerance(name):
    kind,peak=parts(name)
    offset=6 if kind=="gap" else TARGETS.index(FAMILY[kind])
    rng=np.random.default_rng(SEED+200+offset)
    return rng,rng.uniform(.995,1.005,(PORT_COUNT-len(ACTIVE),3,3))

def draw_waves(rng,clean):
    schedule=acquisition_times(70)
    online,private={},{}
    for key in VIEWS:
        if key not in clean:
            continue
        sigma=schedule[key if key in schedule else "coded"]["thermal_sigma"]
        obs=clean[key]
        private[key+"_clean"]=obs
        dest=online if key in schedule else private
        dest[key+"_70"]=obs+sigma*thermal(rng,obs.shape,symmetric=key!="h1")
        dest[key+"_sigma_70"]=sigma
    return online,private

def install(path,arrays):
    if path.exists():
        with np.load(path) as old:
            assert set(old)==set(arrays),path
            for key,value in arrays.items():
                assert np.array_equal(old[key],value),(path,key)
    else:
        write_npz(path,**arrays)
        print("Ready",path,flush=True)

def assemble(base,n,name):
    run=folder(base,n)
    if not all(filename(base,n,name,f).exists() for f in FIT_FREQS):
        return "missing fit"
    full=filename(base,n,name,FREQUENCIES[-1]).exists()
    with np.load(run/"legal/design.npz") as z:
        codes=z["codes"]
        assert int(z["n_truth"])==n and int(z["n"])==n//2
        assert codes.shape==(24,12)
        assert np.array_equal(z["frequency_ghz"],FIT_FREQS)
        assert float(z["hold_frequency_ghz"])==FREQUENCIES[-1]
    rng,tolerance=draw_tolerance(name)
    data={k:[] for k in VIEWS[:4 if full else 3]}
    blank_h1=[]
    audit,waves=[],[]
    x=None
    for f in FREQUENCIES if full else FIT_FREQS:
        density,s,blank,receipt=read_checkpoint(base,n,name,f)
        if x is not None: assert np.array_equal(density,x)
        x=density
        audit.append(receipt)
        waves.append(s)
        gamma=load_states(codes,f,tolerance)
        pure=s[:16,:16]
        if f in FIT_FREQS:
            data["coded"].append(coded(pure,gamma))
            data["fixed"].append(pure[np.ix_(ACTIVE,ACTIVE)])
            data["ideal"].append(pure)
            if full:
                data["h1"].append(held_probe_response(s,gamma))
                blank_h1.append(held_probe_response(blank,gamma))
        else:
            data["h2"]=coded(pure,gamma)
            blank_h2=coded(blank[:16,:16],gamma)
    online,private=draw_waves(rng,{k:np.asarray(v) for k,v in data.items()})
    install(run/"legal"/f"{name}.npz",online)
    if not full:
        return "fit ready"
    private.update(x_fine=x,x_projected=parent_grid(x),tolerance=tolerance,
                   fine_s=np.array(waves),h1_blank=np.array(blank_h1),h2_blank=blank_h2)
    install(run/"vault"/f"{name}.npz",private)
    write_json(run/"vault"/f"{name}_audit.json",{
        "target":name,"parent":FAMILY[parts(name)[0]],"seconds":sum(row["wall_s"] for row in audit),
        "cpu_s":sum(row["cpu_s"] for row in audit),"true_solver":audit})
    return "complete"

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",type=Path,default=OUTPUT)
    p.add_argument("--legacy",type=Path,default=OLD)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    reuse(args.legacy,args.dest)
    pending=[]
    for n in (24,32):
        for name in NEW:
            state=assemble(args.dest,n,name)
            if state!="complete": pending.append((n,name,state))
    print("Pending",pending)
    if pending and not args.partial:
        raise SystemExit("Missing frequency records")
