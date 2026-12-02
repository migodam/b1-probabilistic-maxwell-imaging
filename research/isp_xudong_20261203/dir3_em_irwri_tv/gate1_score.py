"""Replay sealed endpoints with the parent project's independent original VIE."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

from threadpoolctl import threadpool_limits

from gate1_run import ARMS, DATA, DIAGNOSTIC_ARMS, HERE, case_roster, qualification

import score


LABELS = ("DBIM+TV", "Soft-Visible CIE", "Hard CIE", "MR-CSI", "EM IR-WRI+TV")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--runs", type=Path, default=HERE / "gate1" / "runs")
    parser.add_argument("--out", type=Path, default=HERE / "gate1" / "scoring")
    parser.add_argument("--case", action="append")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=(*ARMS, *DIAGNOSTIC_ARMS))
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--replay-seconds", type=float, default=90.0)
    args = parser.parse_args()
    score.ARMS = args.arms
    methods = dict(zip((*ARMS, *DIAGNOSTIC_ARMS),
                       (*LABELS, "EM IR-WRI+TV with air calibration", "EM IR-WRI+TV extended outer loop"),
                       strict=True))
    score.LABELS = [methods[arm] for arm in args.arms]
    score.DATA = args.data
    upper = qualification()
    rows, coverage = [], []
    figures = args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    wall, cpu = perf_counter(), process_time()
    with threadpool_limits(limits=1, user_api="blas"):
        for case in case_roster(args.data):
            if args.case is not None and case["id"] not in args.case:
                continue
            if not (args.runs / case["id"]).is_dir():
                continue
            if case.get("probe"):
                upper.update({(case["id"], band): False for band in case["bands"]})
            metrics, detail = score.score_case(case, args.runs, upper, figures,
                                               args.replay_seconds, not args.no_figures)
            print(case["id"], len(metrics), flush=True)
            rows.extend(metrics)
            coverage.extend(detail)
    if not rows:
        raise SystemExit("No endpoint rows")
    score.write_csv(args.out / "metrics.csv", rows)
    score.write_csv(args.out / "coverage.csv", coverage)
    summary = dict(metrics_rows=len(rows), coverage_rows=len(coverage),
                   wall_s=perf_counter() - wall, cpu_s=process_time() - cpu)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
