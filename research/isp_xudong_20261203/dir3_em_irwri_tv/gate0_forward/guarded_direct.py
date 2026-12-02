"""Run one native oversized direct factor with a fixed RSS and wall cap."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--rss-gib", type=float, default=6.0)
    parser.add_argument("--seconds", type=float, default=220.)
    parser.add_argument("--air", action="store_true")
    parser.add_argument("--dispersion-fit", action="store_true")
    args = parser.parse_args()
    row = dict(case=args.case, cap_nodes=args.nodes, cap_rss_gib=args.rss_gib, cap_wall_s=args.seconds,
               observed_memory_gib=0.)
    work = [sys.executable, "-u", str(HERE/"run_forward.py"), "--cases", args.case, "--modes", "direct",
            "--refinements","1","--pivot",".01","--max-nodes",str(args.nodes),"--full-fold-suffix","--overwrite"]
    row.update(air=args.air, dispersion_fit=args.dispersion_fit)
    if args.air:
        work.append("--air")
    if args.dispersion_fit:
        work.append("--dispersion-fit")
    label = args.case
    if args.air:
        label += "_air"
    if args.dispersion_fit:
        label += "_dispersion"
    began = time.monotonic()
    with (HERE / f"direct_guard_{label}.log").open("w") as log:
        child = subprocess.Popen(work, stdout=log, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                rss = subprocess.run(["ps","-o","rss=","-p",str(child.pid)], capture_output=True,
                                     text=True).stdout.strip()
                if rss:
                    row["observed_memory_gib"] = max(row["observed_memory_gib"], int(rss) / 2**20)
                if row["observed_memory_gib"] > args.rss_gib:
                    row["stop_reason"] = "rss_cap"
                    child.kill()
                elif time.monotonic() - began > args.seconds:
                    row["stop_reason"] = "wall_cap"
                    child.kill()
                time.sleep(.5)
        finally:
            if child.poll() is None:
                child.kill()
            row["return_code"] = child.wait()
    row["elapsed_wall_s"] = time.monotonic() - began
    row.setdefault("stop_reason", "subprocess_exit")
    (HERE / f"direct_guard_{label}.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
