"""Statistical-discrepancy follow-up. Only legal waves and original sealed fits."""
from a_batch import (HERE,WORK,np,evaluate,dump,validate,parent,perf_counter,process_time,
                     Path,ProcessPoolExecutor,as_completed,json,argparse,datetime,timezone,traceback)
from a_solve import solve,raw_score,criterion,abc,setup,F_GHZ,vf,x_predict
import math

KEYS=("q","x","poles","coeff","pre_coeff","order")


def trigger(S,N,local):
    return bool(S>N+5*math.sqrt(2*N) and local<.8*N)


def primary(path,fresh):
    if fresh:
        with np.load(path,allow_pickle=False) as z:
            data,meta=solve(z["legal_raw_wave"])
        validate(data)
        return data,meta
    file=WORK/"predictions"/path.name
    with np.load(file,allow_pickle=False) as z:
        keep=["n","frequency_hz","shift_bins","phase_rad","dropped"]+["robust_"+k for k in KEYS]
        data={k:z[k] for k in keep}
    return data,json.loads(file.with_suffix(".json").read_text())


def restored_front(path,a):
    with np.load(path,allow_pickle=False) as z:
        raw=np.ascontiguousarray(z["legal_raw_wave"],dtype=np.complex128)
    n=int(a["n"])
    setup(n)
    shift=int(a["shift_bins"])
    front=[]
    for k in range(len(F_GHZ)):
        key=raw[[0,1,2,3,4,6],k].tobytes()
        # A dropped bin only supplies the five-anchor chart for X readout.
        c=raw[-1,k if a["dropped"][k] else k-shift]
        if a["phase_rad"][k]:
            c=c*np.exp(-1j*a["phase_rad"][k])
        front.append(abc(n,k,key,c.tobytes()))
    return front


def augment(path,a,meta):
    start,cpu=perf_counter(),process_time()
    diag=meta["robust_fit"] or meta["fit"]
    base_rows=diag["candidates"]
    N,local,scale=diag["N"],diag["local_sse"],diag["scale"]
    base=base_rows[diag["selected"]["minimal"]]
    active=trigger(base["sse"],N,local)
    limit=N+5*math.sqrt(2*N)
    rec=dict(triggered=active,threshold=limit,N=N,local_sse=local,
             original_order=base["order"],original_sse=base["sse"],original_bic=base["bic"])
    for key in KEYS:
        a["plus_"+key]=a["robust_"+key]
    a["plus_triggered"]=active
    selected=(base,None,None,None)
    trials=[]
    if active:
        n=int(a["n"])
        front=restored_front(path,a)
        mask=~a["dropped"]
        chosen=[r for i,r in enumerate(front) if mask[i]]
        s=1j*F_GHZ[mask]
        R=np.array([r[3] for r in chosen])
        y=np.array([r[1] for r in chosen])[:,*np.triu_indices(n)]
        assert 2*R.shape[0]*R.shape[1]==N
        assert np.isclose(local,sum(r[5] for r in chosen),rtol=1e-7,atol=1e-6)
        rec.update(front_rebuild_s=perf_counter()-start,
                   incumbent_replay=raw_score(chosen,a["robust_q"][mask]))
        assert np.isclose(rec["incumbent_replay"],base["sse"],rtol=1e-7,atol=1e-6)
        covered={r["order"] for r in base_rows if not r["pruned"]}
        models=[]
        def trial(order,seed=None):
            t=perf_counter()
            r=dict(index=len(base_rows)+len(trials),order=order,pruned=seed is not None,failure="")
            try:
                if seed is None:
                    p,steps,refl=vf.relocate(s,y,order)
                    r.update(vf_steps=steps,reflected=refl)
                else:
                    p=seed
                p,pre,T,status=vf.refine(s,y,R,p)
                r.update(status)
                if not np.all(p.real<0):
                    raise ArithmeticError("unstable")
                c,stats=vf.repair(p,pre,n,T)
                r.update(stats)
                pred=vf.matrices(vf.basis(s,p)@c,n)
                S=raw_score(chosen,pred)
                k=pre.size+order
                r.update(sse=S,k=k,bic=S+k*np.log(N),aicc=S+2*k+2*k*(k+1)/(N-k-1))
                if not np.isfinite(S) or not stats["certified"]:
                    raise ArithmeticError("numerical or PR certificate failed")
                modes=criterion(p,c,n,scale)
                r.update(modes=modes,admitted=not any(m["reject"] for m in modes))
                models.append((r,p,c,pre))
            except (ArithmeticError,ValueError,np.linalg.LinAlgError) as error:
                r["failure"]=str(error)
            r["wall_s"]=perf_counter()-t
            trials.append(r)
        # The frozen robust winner already dominates all previous eligible fits.
        # A previous AICc leader's pruning was already tested and retained.
        old_aic=min(r["aicc"] for r in base_rows if not r["failure"] and not r["pruned"])
        pruned=set()
        for maximum in [16,20]:
            for order in range(9,maximum+1):
                if order not in covered:
                    trial(order)
                    covered.add(order)
            top=min((m for m in models if not m[0]["pruned"]),key=lambda m:m[0]["aicc"],default=None)
            if top and top[0]["aicc"]<old_aic and not top[0]["admitted"] and top[0]["index"] not in pruned:
                pruned.add(top[0]["index"])
                keep=[p for p,m in zip(top[1],top[0]["modes"],strict=True) if not m["reject"]]
                if keep:
                    trial(sum(1+int(p.imag!=0) for p in keep),np.asarray(keep))
            selected=min([selected]+[m for m in models if m[0]["admitted"]],key=lambda m:m[0]["bic"])
            if not trigger(selected[0]["sse"],N,local):
                break
        if selected[1] is not None:
            entry,p,c,pre=selected
            q=vf.matrices(vf.basis(1j*F_GHZ,p)@c,n)
            a.update(plus_order=entry["order"],plus_poles=p,plus_coeff=c,plus_pre_coeff=pre,
                     plus_q=q,plus_x=x_predict(front,q,n))
    winner=selected[0]
    rec.update(selected=winner["index"],order=winner["order"],sse=winner["sse"],bic=winner["bic"],
               still_large=bool(winner["sse"]>limit),changed=selected[1] is not None,
               candidates=trials,wall_s=perf_counter()-start,cpu_s=process_time()-cpu)
    return rec


def validate_plus(z):
    n=int(z["n"])
    for method in ["robust","plus"]:
        model=evaluate(z,method,F_GHZ)
        np.testing.assert_allclose(model,z[method+"_q"],atol=5e-11,rtol=5e-11)
        assert z[method+"_x"].shape==(3,141,n,n) and np.all(np.isfinite(z[method+"_x"]))
        assert vf.audit(z[method+"_poles"],z[method+"_coeff"],n)[0]["certified"]
    if not bool(z["plus_triggered"]):
        for k in KEYS:
            assert np.array_equal(z["robust_"+k],z["plus_"+k])


def work(task):
    source,base,fresh=task
    dest=base/"predictions"/source.name
    key=source.stem
    if dest.exists() and dest.with_suffix(".json").exists():
        with np.load(dest,allow_pickle=False) as z:
            validate_plus(z)
        return key,"cached"
    t=perf_counter()
    try:
        data,meta=primary(source,fresh)
        plus=augment(source,data,meta)
        validate_plus(data)
        payload=dict(id=key,plus=plus)
        if fresh:
            payload["primary"]=meta
        tmp=dest.with_suffix(".writing")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**data)
        tmp.replace(dest)
        payload.update(through_npz_s=perf_counter()-t)
        dump(dest.with_suffix(".json"),payload)
        return key,round(payload["through_npz_s"],3)
    except Exception:
        errors=base/"errors"
        errors.mkdir(exist_ok=True,parents=True)
        dump(errors/(key+".json"),dict(id=key,error=traceback.format_exc(),seconds=perf_counter()-t))
        return key,"ERROR"


def finish(tasks,base,fresh,elapsed,workers):
    rows=[]
    for source in tasks:
        f=base/"predictions"/source.name
        with np.load(f,allow_pickle=False) as z:
            validate_plus(z)
        meta=json.loads(f.with_suffix(".json").read_text())
        p=meta["plus"]
        rows.append(dict(id=meta["id"],through_npz_s=meta["through_npz_s"],
             primary_s=meta["primary"]["time"]["wall_s"] if fresh else 0.,
             primary_cpu_s=meta["primary"]["time"]["cpu_s"] if fresh else 0.,
             trials=len(p["candidates"]),failures=sum(bool(c["failure"]) for c in p["candidates"]),
             **{k:v for k,v in p.items() if k!="candidates"}))
    label="fresh" if fresh else "plus"
    parent.write_csv(HERE/"evidence"/("a_fit_"+label+".csv"),rows)
    summary=dict(N=len(rows),ids=[r["id"] for r in rows],fresh=fresh,workers=workers,
                 through_checks_s=perf_counter()-elapsed,sum_increment_s=sum(r["wall_s"] for r in rows),
                 sum_increment_cpu_s=sum(r["cpu_s"] for r in rows),triggered=sum(r["triggered"] for r in rows),
                 changed=sum(r["changed"] for r in rows),completed_utc=datetime.now(timezone.utc).isoformat())
    dump(base/"sealed.json",summary)
    print({k:v for k,v in summary.items() if k!="ids"},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--fresh",action="store_true")
    ap.add_argument("--workers",type=int,choices=[1,2],default=2)
    ap.add_argument("--expected",type=int)
    args=ap.parse_args()
    t=perf_counter()
    base=WORK/("fresh" if args.fresh else "plus")
    if not args.fresh:
        assert (WORK/"sealed.json").exists()
    legal=(base if args.fresh else WORK)/"legal"
    files=sorted(legal.glob("*.npz"))
    assert len(files)==(args.expected or (8 if args.fresh else 176))
    (base/"predictions").mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(work,(f,base,args.fresh)) for f in files]
        failed=[]
        for k,future in enumerate(as_completed(futures),1):
            key,status=future.result()
            if status=="ERROR":
                failed.append(key)
            print(k,len(files),key,status,flush=True)
    if failed:
        raise RuntimeError(f"Failed inputs {failed}")
    finish(files,base,args.fresh,t,args.workers)
