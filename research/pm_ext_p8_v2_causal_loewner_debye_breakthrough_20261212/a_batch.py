"""Independent blind estimates with atomic per-input checkpoints. See A_SOLVER_FREEZE_ZH."""
from a_solve import HERE, WORK, METHODS, np, solve, parent
from a_model import evaluate
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter, process_time
from pathlib import Path
from datetime import datetime, timezone
import traceback, json, argparse, os

LEGAL=WORK/"legal"
PRED=WORK/"predictions"
ERROR=WORK/"failed"
TABLE=HERE/"evidence"


def dump(path, data):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, default=float,allow_nan=False,indent=2)+"\n")
    tmp.replace(path)


def validate(z):
    n=int(z["n"])
    for m in (*METHODS,"hsv_only","bic_only"):
        q=z[m+"_q"]
        assert q.shape==(141,n,n)
        if m not in ("band","local"):
            a=evaluate(z,m,z["frequency_hz"]/1e9)
            np.testing.assert_allclose(a,q,atol=5e-11,rtol=5e-11)
            assert np.all(z[m+"_poles"].real<0)
            assert int(z[m+"_order"])==len(z[m+"_coeff"])-3
            assert z[m+"_pre_coeff"].shape==z[m+"_coeff"].shape
        if m in METHODS:
            x=z[m+"_x"]
            assert x.shape==(3,141,n,n)
            if m!="band":
                assert np.isfinite(x).all() and np.isfinite(q).all()
    return True


def work(item):
    t0,cpu0=perf_counter(),process_time()
    key=item.stem
    file=PRED/item.name
    if file.exists() and file.with_suffix(".json").exists():
        with np.load(file,allow_pickle=False) as z:
            validate(z)
        return key,"cached"
    try:
        with np.load(item,allow_pickle=False) as z:
            wave=z["legal_raw_wave"]
        arr,meta=solve(wave)
        validate(arr)
        meta["id"]=key
        meta["pid"]=os.getpid()
        meta["n"]=int(arr["n"])
        meta["created_utc"]=datetime.now(timezone.utc).isoformat()
        temp=file.with_suffix(".writing")
        with temp.open("wb") as f:
            np.savez_compressed(f,**arr)
        temp.replace(file)
        meta["through_npz_s"]=perf_counter()-t0
        meta["through_npz_cpu_s"]=process_time()-cpu0
        dump(file.with_suffix(".json"),meta)
        return key,f'{meta["through_npz_s"]:.2f} s'
    except Exception:
        ERROR.mkdir(exist_ok=True,parents=True)
        dump(ERROR/(key+".json"),dict(id=key,exception=traceback.format_exc(),
             seconds=perf_counter()-t0,cpu=process_time()-cpu0))
        return key,"ERROR"


def finish(tasks):
    times,drill,poles=[],[],[]
    for source in tasks:
        key=source.stem
        out=PRED/source.name
        with np.load(out,allow_pickle=False) as z:
            validate(z)
        d=json.loads(out.with_suffix(".json").read_text())
        diag=d["fit"]
        corrected=d["robust_fit"]
        assert d["id"]==key
        row=dict(id=key,n=d["n"],shift=d["shift"],rotations=len(d["rephased_bins"]),
                 dropped=len(d["dropped_bins"]),band_steps=d["band_steps"],band_stop=d["band_stop"],
                 **d["time"],v1_search_s=diag["v1_wall_s"],minimal_search_s=diag["wall_s"],
                 robust_extra_s=corrected["wall_s"] if corrected else 0.,
                 through_npz_s=d["through_npz_s"],through_npz_cpu_s=d["through_npz_cpu_s"],
                 ab_hits=d["cache"]["ab"]["hits"],ab_misses=d["cache"]["ab"]["misses"],
                 abc_hits=d["cache"]["abc"]["hits"],abc_misses=d["cache"]["abc"]["misses"])
        for name in ("v1","minimal","robust","hsv_only","bic_only"):
            f=corrected if name=="robust" and corrected else diag
            item=f["candidates"][f["selected"]["minimal" if name=="robust" else name]]
            assert item["certified"] and not item["failure"]
            row[name+"_order"]=item["order"]
            row[name+"_sse_N"]=item["sse"]/f["N"]
            row[name+"_pre_certified"]=item["pre_certified"]
            row[name+"_Qmax"]=max([m["q"] for m in item["modes"]]+[0.])
            row[name+"_limit"]=item["stop"]==0
            row[name+"_fallback"]=item["fallback"]
            row[name+"_max_slope"]=max([m["slope"] for m in item["modes"]]+[0.])
            for mode in item["modes"]:
                poles.append(dict(id=key,method=name,**mode))
        for phase,f in (("raw",diag),("repair",corrected)):
            if f:
                for c in f["candidates"]:
                    drill.append(dict(id=key,phase=phase,N=f["N"],
                       **{k:v for k,v in c.items() if k!="modes"},
                       rejected=sum(m["reject"] for m in c.get("modes",[]))))
        times.append(row)
    parent.write_csv(TABLE/"a_fit_times.csv",times)
    parent.write_csv(TABLE/"a_fit_modes.csv",poles)
    parent.write_csv(TABLE/"a_fit_candidates.csv",drill)
    return times


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=[1,2],default=2)
    parser.add_argument("--expected",type=int,default=176)
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    started=perf_counter()
    tasks=sorted(LEGAL.glob("*.npz"))
    assert len(tasks)==args.expected, (len(tasks),args.expected)
    PRED.mkdir(exist_ok=True,parents=True)
    TABLE.mkdir(exist_ok=True,parents=True)
    errors=[]
    if not args.check_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(work,path):path for path in tasks}
            for index,job in enumerate(as_completed(futures),1):
                key,status=job.result()
                if status=="ERROR":
                    errors.append(key)
                print(index,len(tasks),key,status,round(perf_counter()-started,1),flush=True)
    if errors:
        raise RuntimeError(f"Failed inputs {errors}")
    rows=finish(tasks)
    if not args.check_only:
        dump(WORK/"sealed.json",dict(N=len(rows),ids=[r["id"] for r in rows],
            completed_utc=datetime.now(timezone.utc).isoformat(),workers=args.workers,
            current_batch_s=perf_counter()-started,
            sum_cpu_s=sum(r["cpu_s"] for r in rows),sum_wall_s=sum(r["wall_s"] for r in rows)))
    print("Complete",len(rows),flush=True)

if __name__=="__main__":
    main()
