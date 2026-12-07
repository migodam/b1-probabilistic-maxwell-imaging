"""Prespecified legal-fit-triggered initialization intervention."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import fcntl
import itertools
import json
from time import perf_counter

import numpy as np

from te_front import Exterior, Geometry, LOWER, UPPER
from te_invert import ARMS, e_shape, geometry_invert, save_endpoint
from te_setup import BASE, BASE_GROUP, IDS, INVERSE, K, LEGAL

RESTART = BASE / "te_restart"
ALT = tuple(arm for arm in ARMS if not arm.startswith("dbim"))


def templates():
    centers = np.array([.017, -.021])
    for (a,b), angle, contrast in itertools.product(
            ((.155,.105),(.245,.135),(.315,.220),(.255,.216),(.33,.061)),
            (-.91,-.48,.11,.58,1.04),
            (3.15,4.85)):
        primary = np.r_[centers, a,b,angle,contrast]
        dormant = np.r_[centers+[.070,.039],.073,.034,angle+.091,.0001]
        yield np.r_[primary,dormant]
    # Multi-component supports supplement the single rectangle library.
    for angle, gap, contrast in itertools.product((-.73,.19,.88),(.070,.140),(3.55,5.15)):
        shift = .5*gap*np.array([-np.sin(angle),np.cos(angle)])
        yield np.r_[centers+shift,.287,.104,angle,contrast,
                    centers-shift+[.077,.006],.208,.063,angle+.027,contrast]


def dictionary():
    ext=Exterior(BASE_GROUP)
    pool=[]
    begin=perf_counter()
    for box in templates():
        wave=ext.assemble(Geometry(box,False),box,True,False)[0]
        pool.append((box,wave))
    receipts=dict(counts=ext.counter,wall_s=perf_counter()-begin,templates=len(pool))
    return pool,receipts


def select_seed(pool, legal, fallback):
    begin=perf_counter()
    f,ts,rs=BASE_GROUP
    source=np.stack((np.cos(ts),np.sin(ts)),axis=-1)
    receiver=np.stack((np.cos(rs),np.sin(rs)),axis=-1)
    candidates=np.linspace(-.32,.32,17)
    centers=np.stack(np.meshgrid(candidates,candidates),axis=-1).reshape(-1,2)
    angles=f*K*((source[None]-receiver[:,None])@centers.T)
    factors=np.exp(1j*angles).transpose(2,0,1)
    truth_free=legal["base_data"]
    records=[]
    for p,w in pool:
        approximately=factors*w
        alpha=(np.einsum("irs,rs->i",approximately.conj(),truth_free).real
               / max(np.vdot(w,w).real,1e-12)).clip(.55,1.5)
        score=np.sum(abs(alpha[:,None,None]*approximately-truth_free)**2,axis=(1,2))
        top=score.argmin()
        q=p.copy()
        q[[0,1,6,7]]+=np.tile(centers[top],2)
        records.append((score[top],q))
    ext=Exterior(BASE_GROUP)
    trials=[fallback]
    for _,q in sorted(records,key=lambda item:item[0])[:8]:
        trials.append(np.clip(q,LOWER+.0001,UPPER-.0001))
    exact=[]
    for q in trials:
        mesh=Geometry(q,False)
        try:
            paired=[e_shape(ext.assemble(mesh,q,fitted,False)[0]-truth_free) for fitted in (False,True)]
        except (ArithmeticError, RuntimeError):
            continue
        exact.append((np.mean(paired),q,paired))
    best=min(exact,key=lambda a:a[0])
    return best[1],dict(best_paired_initial_train_errors=best[2],trial_errors=[item[2] for item in exact],
                        counts=ext.counter,wall_s=perf_counter()-begin)


def restart(item):
    ident,max_steps,pool=item
    f=RESTART/ident
    f.mkdir(exist_ok=True)
    with (f/"endpoint.lock").open("a") as ownership:
        fcntl.flock(ownership, fcntl.LOCK_EX)
        restart_locked(ident, max_steps, pool, f)


def restart_locked(ident, max_steps, pool, f):
    previous=INVERSE/ident
    if (f/"FINISHED.json").exists():
        return
    trigger=max(json.loads((previous/(arm+".json")).read_text())["fit_sigma"] for arm in
                ("fitted_repeat","fitted_oed"))
    if trigger <= 8:
        print(ident,"no legal-fit restart trigger",trigger,flush=True)
        (f/"FINISHED.json").write_text(json.dumps(dict(eligible=False)))
        return
    with np.load(LEGAL/(ident+".npz"),allow_pickle=False) as packet:
        legal={key:packet[key] for key in packet.files}
    initial=np.load(previous/"initial.npz",allow_pickle=False)["parameters"]
    seed,receipt=select_seed(pool,legal,initial)
    (f/"seed.json").write_text(json.dumps(dict(trigger=trigger,parameters=seed.tolist(),receipt=receipt),indent=2))
    print(ident,"exact dictionary seed",receipt["best_paired_initial_train_errors"],flush=True)
    for arm in ALT:
        if (f/(arm+".json")).exists():
            continue
        shape,mode=arm.split("_")
        q,waves,evidence=geometry_invert(legal,mode,seed,shape=="fitted",max_steps)
        save_endpoint(f,arm,q,waves,evidence)
        print(ident,"restart",arm,f"{evidence['fit_sigma']:.3f}σ",
              f"{evidence['wall_s']:.1f}s",flush=True)
    (f/"FINISHED.json").write_text(json.dumps(dict(eligible=True)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-nfev",type=int,default=27)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--prepare",action="store_true",help="only construct the open reference dictionary")
    parser.add_argument("--ready",action="store_true",help="take currently sealed dossiers only")
    args=parser.parse_args()
    RESTART.mkdir(exist_ok=True)
    dictionary_path = RESTART/"dictionary.npz"
    if dictionary_path.exists():
        data=np.load(dictionary_path,allow_pickle=False)
        pool=list(zip(data["parameters"],data["waves"],strict=True))
    else:
        pool,receipt=dictionary()
        np.savez_compressed(dictionary_path,parameters=np.stack([p for p,_ in pool]),
                            waves=np.stack([w for _,w in pool]))
        (RESTART/"dictionary.json").write_text(json.dumps(receipt,indent=2))
        print("Dictionary frozen on legal query only",receipt,flush=True)
    if args.prepare:
        return
    if not args.ready and not (INVERSE/"ALL_PREDICTIONS_SEALED.json").exists():
        raise RuntimeError("Need original full fit manifest")
    objects=[ident for ident in IDS if (INVERSE/ident/"COMPLETE.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        list(workers.map(restart,[(ident,args.max_nfev,pool) for ident in objects]))
    if len(objects)==len(IDS):
        (RESTART/"RESTARTS_SEALED.json").write_text(json.dumps(dict(ids=IDS,arms=ALT)))


if __name__=="__main__":
    main()
