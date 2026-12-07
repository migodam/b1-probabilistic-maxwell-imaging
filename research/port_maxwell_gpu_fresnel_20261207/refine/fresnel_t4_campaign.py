"""Run all sealed Fresnel arms sequentially, with one GPU context per arm."""

import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--budget",type=float,required=True)
    parser.add_argument("--solver",default="jacobi_recycle")
    parser.add_argument("--dbim-plain",action="store_true")
    args=parser.parse_args()

    rotation=("dbim","cie","chaumet")
    jobs=[]
    for view,target in product(("iop_processed","raw_difference"),(1,2,3)):
        offset=target-1
        jobs.extend((view,f"target-{target:02d}",arm) for arm in rotation[offset:]+rotation[:offset])
    if args.dbim_plain:
        jobs.append(("iop_processed","target-02","dbim_plain"))
    failures=[]
    for view,target,arm in jobs:
        seal=args.output / view / target / arm / "sealed_receipt.json"
        if seal.is_file():
            continue
        command=[sys.executable,str(args.entry),"--output",str(args.output),"--budget",str(args.budget),
                 "--solver",args.solver,"--observation",view,"--target",target,"--arm",arm]
        process=subprocess.run(command,check=False)
        if process.returncode or not seal.is_file():
            failures.append({"view":view,"target":target,"arm":arm,"process_exit":process.returncode})
    print(json.dumps({"kind":"fresnel_stage_finished","arms":len(jobs),"missing_seals":failures}),flush=True)
    return int(bool(failures))


if __name__=="__main__":
    raise SystemExit(main())
