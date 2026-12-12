"""Development only. Old, exposed P8 12. No P8-v2 test files are used."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from a_solve import (WORK, HERE, np, solve, F_GHZ, ab, abc, parent)
from a_model import evaluate, P8

IDS=[l.split("|")[1] for l in (P8/"A_FREEZE_ZH.md").read_text().splitlines() if l.startswith("|b11_")]
BASE=HERE.parents[1]/".artifacts"
ARCHIVE=BASE/P8.name/"a"
DEV=WORK/"dev"

def get_old_truth(obs,f):
    for d in parent.DESIGN['new_circuits']:
        if obs==d['id']+'__matched_1x':
            return [parent.circuit(d,t,frequency=f) for t in (True,False)]
    n=int(obs[5])
    return [parent.resistor_fixture(f,n,int(obs[10])-1,t) for t in (True,False)]


def one(bundle):
    obs,mode=bundle
    with np.load(BASE/"port_maxwell_full_audit_remediation_20261211"/"b_regime3"/"cases"/obs/"raw.npz") as z:
        wave=z["legal_raw_wave"]
    if mode=="phase":
        wave[-1, [35,101]]*=np.exp(1j*np.asarray([1.,-1.])[:,None,None]*np.pi/12)
    elif mode=="shift":
        wave[-1,:-1]=wave[-1,1:]
    elif mode=="outlier":
        wave[-1,51,0,0]+=.03+.04j
    a,meta=solve(wave)
    f=np.linspace(.5,4.,14001)
    truth,background=get_old_truth(obs,1e9*f)
    den=np.linalg.norm(truth-background,axis=(1,2))
    row=dict(obs=obs,mode=mode,wall=meta["time"]["wall_s"],shift=meta["shift"],
             dropped=str(meta["dropped_bins"]),rephased=str(meta["rephased_bins"]))
    for arm in ("v1","minimal","robust"):
        pred=evaluate(a,arm,f)
        err=np.linalg.norm(pred-truth,axis=(1,2))/den*100
        row[arm+"_dense"]=float(err.max())
        row[arm+"_grid"]=float(err[::100].max())
        row[arm+"_order"]=a[arm+"_order"]
    if mode=="nominal":
        with np.load(ARCHIVE/"scores"/(obs+".npz")) as old:
            for method,prev in (("v1","adaptive_pr"),("local","local_gls"),("band","band_gls")):
                row[method+"_replay"]=float(np.max(abs(a[method+"_q"]-old[f"third_arm_{prev}_q"])))
        row["reuse"]=ab.cache_info().hits
    print(row,flush=True)
    DEV.mkdir(parents=True,exist_ok=True)
    (DEV/(obs+"_"+mode+".json")).write_text(json.dumps(meta,indent=2,default=float))
    return row

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cases",type=int,nargs="+",default=list(range(12)))
    parser.add_argument("--modes",nargs="+",default=["nominal"])
    args=parser.parse_args()
    jobs=[(IDS[j],mode) for j in args.cases for mode in args.modes]
    with ProcessPoolExecutor(max_workers=2) as pool:
        records=list(pool.map(one,jobs))
    parent.write_csv(HERE/"evidence"/("a_fit_dev_"+"_".join(args.modes)+".csv"),records)
