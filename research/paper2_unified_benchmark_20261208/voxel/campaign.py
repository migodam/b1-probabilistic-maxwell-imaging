"""Run one Colab arm at a time and save per-arm process receipts and logs."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import os
import subprocess
import sys


FRESNEL_ARMS = ("dbim_tv24", "dbim_tv48", "cie", "chaumet", "dbim_continuation")
FRESNEL_CASES = ("spheres", "cylinder_aligned", "cylinder_centered")
SHELL_DATA = Path(".artifacts/paper2_unified_benchmark_20261208/shell")
FRESNEL_DATA = Path("data/iop_processed")


def tasks(kind):
    if kind in ("fresnel", "fresnel_original_schedule"):
        out = Path("fresnel_fits")
        arms = FRESNEL_ARMS if kind == "fresnel" else ("cie_paper_schedule",)
        for case in FRESNEL_CASES:
            for arm in arms:
                budget = 210 if kind == "fresnel" else 900
                args = ["voxel/fresnel.py", "--online", str(FRESNEL_DATA), "--out", str(out),
                        "--case", case, "--arm", arm, "--budget", str(budget)]
                if case == "spheres":
                    args += ["--calibration", str(FRESNEL_DATA / "calibration_unit.json")]
                yield f"{case}_{arm}", args, [out / case / arm / "sealed_receipt.json"]
    elif kind in ("shell", "shell_historical"):
        out = Path("shell_fits")
        cohort = "p2shell26_*.npz" if kind == "shell" else "ns_trace26_*.npz"
        data = sorted((SHELL_DATA/"online").glob(cohort))
        if len(data) != (4 if kind == "shell" else 6):
            raise ValueError(f"Unexpected number of legal shell packets in {kind}")
        for packet in data:
            for arm, budget, prefix in (("dbim_tv24",720,210),("cie24",210,0),("born24",210,0)):
                args = ["voxel/shell.py","--online",str(packet),"--query",str(SHELL_DATA/"query"/packet.name),
                        "--out",str(out),"--arm",arm,"--budget",str(budget),"--prefix-seconds",str(prefix)]
                expected = [out/packet.stem/arm/f"budget{b}"/"SEALED.json" for b in (prefix,budget) if b]
                yield f"{packet.stem}_{arm}",args,expected
    elif kind == "shell_extended":
        out = Path("shell_extended")
        data = sorted((SHELL_DATA/"online").glob("*.npz"),key=lambda path:(not path.name.startswith("p2"),path.name))
        if len(data) != 10:
            raise ValueError("Extended DBIM requires the ten paired 210-second controls")
        for packet in data:
            previous = Path("shell_fits")/packet.stem/"dbim_tv24"
            actual = previous/"budget720/SEALED.json"
            if actual.is_file() and json.loads(actual.read_text())["fit_stop"] != "iteration_limit":
                # The original trajectory already exhausted its wall clock or reached its numeric stop.
                continue
            start = previous/"budget210/material.npz"
            if not start.is_file() or not (start.parent/"SEALED.json").is_file():
                raise FileNotFoundError(f"Missing the original 210-second seal for {packet.stem}")
            args = ["voxel/shell.py","--online",str(packet),"--query",str(SHELL_DATA/"query"/packet.name),
                    "--out",str(out),"--arm","dbim_tv24","--budget","720","--max-steps","1200",
                    "--start-material",str(start)]
            yield f"{packet.stem}_extended",args,[out/packet.stem/"dbim_tv24/budget720/SEALED.json"]
    else:
        raise ValueError(kind)


def launch(stage, selected):
    work = Path.cwd()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(str(work/p) for p in
      ("refine", "voxel", "research/paper2_unified_benchmark_20261208/shell"))
    receipts = Path("process_receipts")
    receipts.mkdir(exist_ok=True)
    failures = []
    for label, args, expected in tasks(stage):
        if selected and not any(t in label for t in selected):
            continue
        if all(f.is_file() for f in expected):
            print(f"{label}: existing sealed arm",flush=True)
            continue
        print(f"{label}: started",flush=True)
        begin = perf_counter()
        with (receipts / f"{label}.log").open("a") as log:
            process = subprocess.run([sys.executable,"-u",*args],env=environment,
                                     stdout=log,stderr=subprocess.STDOUT,check=False)
        completed = all(f.is_file() for f in expected)
        record = {"task":label,"argv":args,"process_s":perf_counter()-begin,
                  "returncode":process.returncode,"all_expected_seals":completed,
                  "expected":[str(f) for f in expected]}
        part = receipts/f"{label}.json.partial"
        part.write_text(json.dumps(record,allow_nan=False)+"\n")
        part.replace(receipts/f"{label}.json")
        print(json.dumps(record,allow_nan=False),flush=True)
        if process.returncode or not completed:
            failures.append(label)
    print(json.dumps({"kind":stage,"failed_tasks":failures}),flush=True)
    return 1 if failures else 0


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fresnel","fresnel_original_schedule","shell","shell_historical","shell_extended"))
    parser.add_argument("--include",nargs="*")
    args = parser.parse_args()
    sys.exit(launch(args.stage,args.include))


if __name__ == "__main__":
    main()
