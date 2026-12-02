"""Seal and score completed CPU queues, without reading references during reconstruction."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from time import sleep

from pcie_data import list_cases
from pcie_single import HERE
from part1_io import read_json


def run_scoring(root, scoring, queue, armset, phase, contract, workers, *, wait):
    run = root/phase
    directory = scoring/phase/queue
    if (directory/"summary.json").is_file():
        return
    cases = [row["case_id"] for row in list_cases(queue)]
    opened = {(case, arm) for case in cases for arm in armset}
    first = True
    while opened:
        left = {(case, arm) for case, arm in opened if not all(
            (run/case/f"{arm}{suffix}").is_file() for suffix in (".json", ".npz"))}
        if not left:
            break
        if not wait:
            print("PCIE_AWAITING_RESULTS", phase, queue, len(left), flush=True)
            return
        if first:
            print("PCIE_AWAITING_RESULTS", phase, queue, len(left), flush=True)
            first = False
        opened = left
        sleep(15)
    seal = directory/"SEAL.json"
    script = [sys.executable, "-B", str(HERE/"pcie_score.py")]
    common = ["--run", str(run), "--queue", queue, "--arms", *armset, "--seal", str(seal)]
    if not seal.is_file():
        subprocess.run([*script, "seal", *common, "--frozen-contract", str(contract)], check=True)
    comparisons = ("p_hard:hard", "p_soft:soft", "p_hard:fft_hard", "p_soft:fft_soft",
                   "hard:dbim", "soft:dbim", "p_hard:dbim", "p_soft:dbim")
    pairs = [item for pair in comparisons if set(pair.split(":")).issubset(armset) for item in ("--pair", pair)]
    groups = ["--group", "causal=hard,p_hard,fft_hard,soft,p_soft,fft_soft"]
    if phase == "fixed":
        groups += ["--group", "all_arms="+",".join(armset)]
    subprocess.run([*script, "score", *common, "--out", str(directory), "--workers", str(workers),
                    "--material-curves", *pairs, *groups], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, default=HERE/"production")
    parser.add_argument("--output", type=Path, default=HERE/"scoring")
    parser.add_argument("--contract", type=Path, default=HERE/"FROZEN_SINGLE.json")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--queues", nargs="+", default=("austria","historical","p1","fresnel"))
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    f = read_json(args.contract)
    for q in args.queues:
        for name, key in (("fixed","arms"),("gate","gate_arms")):
            run_scoring(args.production, args.output, q, f[key], name, args.contract, args.workers,
                        wait=args.wait)
