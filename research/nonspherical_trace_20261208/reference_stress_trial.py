"""Redo the same rounded stress mother with closer independent source layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json

import numpy as np
from threadpoolctl import threadpool_limits

from generate_data import group_batch, raw_vector
from generate_groups import ROUND_STRESS_ID, OUT, SIGMA
from reference_mfs import independent_response


def run_one(job):
    number,pattern,b=job
    pick=ROUND_STRESS_ID
    truth=json.loads((OUT/"data_spec/private_manifest.json").read_text())["materials"][pick]
    f,names,modes,pol=b
    target=OUT/"data_reference"/"stress_closer"/str(f)
    target.mkdir(parents=True,exist_ok=True)
    log=target/f"p{number}_{pattern}.json"
    arrays=target/f"p{number}_{pattern}.npz"
    if arrays.exists() and log.exists():
        return number,pattern,arrays
    with threadpool_limits(limits=1):
        response,m=independent_response(truth["surfaces"],[complex(*a) for a in truth["epsilon"]],
                                       np.asarray(truth["center"]),f,modes,pol,-modes,pol,number,pattern)
    offsets=np.r_[0,np.cumsum([d for _,d in names])]
    raw={}
    for j,(name,_) in enumerate(names):
        raw[name]=raw_vector(response[offsets[j]:offsets[j+1],offsets[j]:offsets[j+1]])[0]
    np.savez_compressed(arrays,**raw)
    log.write_text(json.dumps(m,indent=2)+"\n")
    print("stress",f,number,pattern,m,flush=True)
    return number,pattern,arrays


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freq",type=float,nargs="+",default=[1.])
    parser.add_argument("--levels",nargs="+",default=["248:10","330:11","414:12"])
    parser.add_argument("--jobs",type=int,default=3)
    args=parser.parse_args()
    _,groups=group_batch(ROUND_STRESS_ID)
    levels=[tuple(map(int,k.split(":"))) for k in args.levels]
    for b in groups:
        if b[0] not in args.freq: continue
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            orders=list(pool.map(run_one,((n,p,b) for n,p in levels)))
        comparisons={}
        for a,g in combinations(orders,2):
            with np.load(a[-1],allow_pickle=False) as lhs,np.load(g[-1],allow_pickle=False) as rhs:
                comparisons[f"{a[0]}:{a[1]} vs {g[0]}:{g[1]}"]={
                  name:float(np.linalg.norm(lhs[name]-rhs[name])/np.sqrt(len(lhs[name]))/SIGMA)
                  for name in lhs.files}
        (orders[0][-1].parent/"comparisons.json").write_text(json.dumps(comparisons,indent=2)+"\n")
        print("stress differences",b[0],comparisons,flush=True)


if __name__=="__main__":
    main()
