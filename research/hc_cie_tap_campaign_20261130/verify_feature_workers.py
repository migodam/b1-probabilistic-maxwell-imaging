"""Check that parallel offline feature preparation preserves the serial features."""
import argparse
import json
from pathlib import Path

import numpy as np

from train_compensator import prepare_features


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--serial",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    arm="soft_postunet"
    old=sorted((args.serial/f"{arm}_first").glob("*.npz"))
    number=12
    if len(old)<number:
        raise ValueError("Serial reference features must already be available")
    selected=old[:number]
    ids=[path.stem for path in selected]
    records,batch=prepare_features(
        (("train",args.train,ids,args.out),),arm,10.,"avl_repaired",
        checkpoint=None,workers=args.workers)
    compare=[]
    for path in selected:
        with np.load(path) as base,np.load(args.out/f"{arm}_first"/path.name) as new:
            first,second=base["features"],new["features"]
            error=float(np.linalg.norm(first-second)/max(1e-12,np.linalg.norm(first)))
            compare.append(error)
    result=dict(max_relative_feature_delta=max(compare),sample_count=len(ids),parallel=batch,records=records)
    if result["max_relative_feature_delta"]>1e-6:
        raise AssertionError(result)
    (args.out/"verified.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
