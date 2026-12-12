"""Expose the four training responses while the independent H2 solve is in flight."""
from fine import *

def release_training(run, parent):
    name=parent+"_high"
    with np.load(run/"legal/design.npz") as design:
        codes=design["codes"]
    rng=np.random.default_rng(SEED+200+TARGETS.index(parent))
    tolerance=rng.uniform(.995,1.005,(PORT_COUNT-len(ACTIVE),3,3))
    views={k:[] for k in ("coded","fixed","ideal")}
    for f in FIT_FREQS:
        with np.load(run/"checkpoints"/f"{name}_{f:.2f}.npz") as a:
            assert json.loads(str(a["receipt"]))["max_original_residual"] < 1.e-5
            s=a["s"][:16,:16]
        views["coded"].append(coded(s,load_states(codes,f,tolerance)))
        views["fixed"].append(s[np.ix_(ACTIVE,ACTIVE)])
        views["ideal"].append(s)
    online={}
    for key,waves in views.items():
        clean=np.array(waves)
        sigma=acquisition_times(70)[key]["thermal_sigma"]
        online[key+"_70"]=clean+sigma*thermal(rng,clean.shape,symmetric=True)
        online[key+"_sigma_70"]=sigma
    dest=run/"legal"/f"{name}.npz"
    if dest.exists():
        with np.load(dest) as old:
            assert all(np.array_equal(old[k],v) for k,v in online.items())
    else:
        write_npz(dest,**online)
    print("Ready",name,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=OUTPUT)
    p.add_argument("--parent",choices=PARENTS,required=True)
    a=p.parse_args()
    release_training(a.run,a.parent)
