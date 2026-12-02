"""Independently score each returned XINAN view once its predictions are sealed."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from time import sleep


HERE = Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait",action="store_true")
    p.add_argument("--results",type=Path,default=HERE/"large")
    p.add_argument("--output",type=Path,default=HERE/"score_large")
    p.add_argument("--views",nargs="+",default=("6:96","6:128","8:128"))
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    commands=[sys.executable,"-B",str(HERE/"pcie_score_large.py")]
    for view in args.views:
        slug=view.replace(":","_")
        marker=HERE/"dispatch"/f"pcie_{slug}_done.json"
        if args.wait and not marker.is_file():
            print("PCIE_LARGE_WAIT",view,flush=True)
            while not marker.is_file():
                sleep(25)
        if not marker.is_file():
            print("PCIE_LARGE_UNRETURNED",view,flush=True)
            continue
        out=args.output/slug
        seal=out/"SEAL.json"
        if (out/"SCORE_SUMMARY.json").is_file():
            continue
        out.mkdir(parents=True,exist_ok=True)
        contract=["--predictions",str(args.results/slug),"--cohort","main","--views",view,
                  "--frozen-contract",str(HERE/"GPU_PLAN.json"),"--seal",str(seal)]
        if not seal.is_file():
            subprocess.run([*commands,"seal",*contract],check=True)
        subprocess.run([*commands,"score",*contract,"--common-wall","--out",str(out),
                        "--workers",str(args.workers)],check=True)
        print("PCIE_LARGE_SCORED",view,flush=True)


if __name__=="__main__":
    main()
