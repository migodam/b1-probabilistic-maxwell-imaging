"""Post-acquisition, oracle 16-to-32 material prolongation diagnostic on CPU."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from time import perf_counter, process_time
import traceback
import numpy as np
from b_model import BASE, CASES, FREQ, RUN, HERE, Fixture, contract
from b_acquire import down, load_blocks, solve_one
from b_control import BLOCKS, SIGMA_REAL, direct, flatten, relative, save_table, audit_summary

WORK = RUN/"checks/subcell"
OUT = HERE/"evidence"
VARIANTS = ("repeat","prolong")


def record(key,data):
    with (WORK/f"{key}.jsonl").open("a") as fp:
        fp.write(json.dumps(data,allow_nan=False)+"\n")


def checkpoint(case,variant,i):
    return WORK/f"{case}_{variant}_{i}.npz"


def expand(eps,variant):
    if variant=="repeat":
        result = eps.repeat(2,axis=1).repeat(2,axis=2).repeat(2,axis=3)
    else:
        from subcell import prolong
        result = np.asarray(prolong(eps))
    if result.shape!=(7,32,32,32) or not np.isfinite(result).all() or result.imag.min() < -1e-10:
        raise ArithmeticError((variant,result.shape,result.imag.min()))
    return result


def compute(variants):
    t0,c0=perf_counter(),process_time()
    WORK.mkdir(parents=True,exist_ok=True)
    data,gamma={},{}
    count=0
    try:
        for case in CASES:
            with np.load(RUN/"vault"/f"{case}.npz") as vault:
                eps=vault["eps16"]
                gamma[case]=vault["real_gamma"]
            for variant in variants:
                if all(checkpoint(case,variant,i).exists() for i in range(len(FREQ))):
                    continue
                t,c=perf_counter(),process_time()
                result=expand(eps,variant)
                data[case,variant]=result
                error=np.abs(down(result)-eps).reshape(len(FREQ),-1)
                record("expand",dict(case=case,variant=variant,wall_s=perf_counter()-t,cpu_s=process_time()-c,
                                     eps_re_min=float(result.real.min()),eps_im_min=float(result.imag.min()),
                                     parent_peak_error=error.max(axis=1).tolist(),
                                     parent_rms_error=np.sqrt(np.mean(error**2,axis=1)).tolist(),
                                     parent_abs_peak=float(error.max()),
                                     parent_rms=float(np.sqrt(np.mean(error**2)))))
        for i in reversed(range(len(FREQ))):
            f=FREQ[i]
            model=None
            for case in CASES:
                for variant in variants:
                    path=checkpoint(case,variant,i)
                    if path.exists():
                        continue
                    if model is None:
                        t,c=perf_counter(),process_time()
                        model=Fixture(32,f,held=True,fine=True,device="cpu")
                        record("setups",dict(f=f,variants=variants,setup_s=perf_counter()-t,
                                             setup_cpu_s=process_time()-c))
                    t,c=perf_counter(),process_time()
                    s,audit=solve_one(model,data[case,variant][i],gamma[case][i])
                    audit.update(case=case,variant=variant,frequency=f,device="cpu",n=32,
                                 wall_s=perf_counter()-t,cpu_s=process_time()-c)
                    contract.write_npz(path,s=s,audit=json.dumps(audit))
                    count+=1
                    print(f"{case} {variant} {f} GHz {audit['wall_s']:.3f}s {audit['max_original_residual']:.2g}",
                          flush=True)
            del model
    except Exception:
        with (WORK/"failures.log").open("a") as fp:
            traceback.print_exc(file=fp)
        raise
    finally:
        record("runs",dict(variants=variants,new=count,wall_s=perf_counter()-t0,cpu_s=process_time()-c0))


def score(variants):
    t,c=perf_counter(),process_time()
    rows,audits,replay=[],[],[]
    for case in CASES:
        with np.load(RUN/"vault"/f"{case}.npz") as vault:
            g=vault["real_gamma"]
            original=flatten(load_blocks(vault["fine_s"],g),FREQ)
            const=flatten(load_blocks(vault["constant_s"],g),FREQ)
        for variant in variants:
            waves=[]
            for i,f in enumerate(FREQ):
                with np.load(checkpoint(case,variant,i)) as a:
                    report=json.loads(str(a["audit"]))
                    assert report["case"]==case and report["frequency"]==f and report["variant"]==variant
                    waves.append(a["s"])
                    audits.append(report)
            states=np.stack(waves)
            loaded=load_blocks(states,g)
            check=direct(states,g)
            replay.extend([relative(check[k],loaded[k]) for k in BLOCKS])
            received=flatten(loaded,FREQ)
            for key,ref in original.items():
                scale=np.sqrt(2*ref.size)*SIGMA_REAL
                d=float(np.linalg.norm(const[key]-ref)/scale)
                e=float(np.linalg.norm(received[key]-ref)/scale)
                rows.append(dict(case=case,variant=variant,group=key,constant_sigma=d,
                                 subgrid_sigma=e,ratio=d/e,gt_1=int(d>e),gt_2=int(d>2*e)))
    assert max(replay)<1e-11
    physics,totals=audit_summary(audits)
    counts=[]
    for variant in variants:
        for key in BLOCKS:
            selected=[r for r in rows if r["variant"]==variant and r["group"]==key]
            counts.append(dict(variant=variant,group=key,median_ratio=float(np.median(
                          [r["ratio"] for r in selected])),gt_1=sum(r["gt_1"] for r in selected),
                          gt_2=sum(r["gt_2"] for r in selected)))
    receipts={k:[json.loads(row) for row in (WORK/f"{k}.jsonl").read_text().splitlines()]
              for k in ("runs","setups","expand")}
    all_means=[]
    for record_ in receipts["expand"]:
        if record_["variant"] not in variants:
            continue
        if "parent_rms" not in record_:
            # The first constant-repeat segment preceded the RMS request.
            with np.load(RUN/"vault"/(record_["case"]+".npz")) as v:
                eps=v["eps16"]
                err=abs(down(expand(eps,record_["variant"]))-eps).reshape(len(FREQ),-1)
            np.testing.assert_allclose(err.max(axis=1),record_["parent_peak_error"],atol=1e-14)
            record_["parent_rms_error"]=np.sqrt(np.mean(err**2,axis=1)).tolist()
            record_["parent_abs_peak"]=float(err.max())
            record_["parent_rms"]=float(np.sqrt(np.mean(err**2)))
        conservation={k:record_[k] for k in ("case","variant","parent_abs_peak","parent_rms")}
        for i,frequency in enumerate(FREQ):
            conservation[f"peak_{frequency}"]=record_["parent_peak_error"][i]
            conservation[f"rms_{frequency}"]=record_["parent_rms_error"][i]
        all_means.append(conservation)
    stem="b_check_subcell" if len(variants)==2 else "b_check_subcell_"+variants[0]
    save_table(OUT/f"{stem}.csv",rows)
    save_table(OUT/f"{stem}_conservation.csv",all_means)
    save_table(OUT/f"{stem}_physics.csv",physics)
    contract.write_json(OUT/f"{stem}.json",dict(variants=variants,summary=counts,audit=totals,
                        max_loading_relative=max(replay),wall_score_s=perf_counter()-t,
                        cpu_score_s=process_time()-c,**receipts))
    print(totals,counts,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant",choices=(*VARIANTS,"both"),default="both")
    parser.add_argument("--score-only",action="store_true")
    args=parser.parse_args()
    variants=(args.variant,) if args.variant!="both" else VARIANTS
    if not args.score_only:
        compute(variants)
    ready=tuple(v for v in VARIANTS if all(checkpoint(case,v,i).exists()
                                             for case in CASES for i in range(len(FREQ))))
    if not set(variants).issubset(ready):
        raise RuntimeError("Incomplete subcell acquisition")
    score(ready)


if __name__=="__main__":
    main()
