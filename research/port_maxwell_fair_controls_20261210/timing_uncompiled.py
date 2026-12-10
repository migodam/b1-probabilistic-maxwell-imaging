"""Optional replay of historical online per-code assembly versus prepared VGF/CSC."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

from timing_run import (ART, EVIDENCE, FIXTURES, NAIVE, _assert_shape, _build_fixture, _prepare_case, _save_npz,
                        _relative_by_code, _write_csv, _write_json, highq_timing)

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import independent_volume
from network import gamma_to_z


def replay(work, evidence, repeats):
    work.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    samples, summaries = [], []
    policy = highq_timing._single_thread_policy()
    for fixture in FIXTURES:
        model, x, ports, _, gamma, budgets, metadata = _build_fixture(fixture)
        for k in budgets:
            patterns = gamma[:k]
            terms = gamma_to_z(patterns)
            arms, offline = _prepare_case(fixture, model, x, ports, patterns, terms)
            if fixture == "te":
                historical = lambda: independent_volume(model, x, ports, terms)[:2]
            else:
                historical = lambda: highq_timing.waveport_volume(model, x, ports, patterns)
            methods = {"old_online": historical, "prepared": arms[NAIVE]}
            warm = [method() for method in methods.values()]
            max_wave = float(_relative_by_code(warm[0][0], warm[1][0])[0].max())
            max_jac = float(_relative_by_code(warm[0][1], warm[1][1])[0].max())
            order = tuple(methods)
            run = []
            for repetition in range(repeats):
                for position, arm in enumerate(order if repetition % 2 == 0 else order[::-1], start=1):
                    before_wall, before_cpu = perf_counter(), process_time()
                    result = methods[arm]()
                    elapsed_cpu, elapsed_wall = process_time() - before_cpu, perf_counter() - before_wall
                    _assert_shape(result, k, len(ports), x.size)
                    run.append({"fixture": fixture, "patterns": k, "repetition": repetition + 1, "position": position,
                                "arm": arm, "wall_ms": elapsed_wall * 1e3, "cpu_ms": elapsed_cpu * 1e3})
            row = {"fixture": fixture, "patterns": k, "max_wave_relative": max_wave, "max_jac_relative": max_jac,
                   "repeats_excluding_warmup": repeats, "common_geometry_seconds": metadata["common_geometry_wall_seconds"],
                   "extra_prepared_offline_seconds": offline["extra_naive_offline_seconds"],
                   "extra_prepared_operand_bytes": offline["extra_naive_resident_operand_bytes"]}
            for arm in methods:
                for clock in ("wall", "cpu"):
                    row[f"{arm}_{clock}_median_ms"] = float(np.median([r[f"{clock}_ms"] for r in run if r["arm"] == arm]))
            row["old_over_prepared"] = row["old_online_wall_median_ms"] / row["prepared_wall_median_ms"]
            summaries.append(row)
            samples.extend(run)
            _save_npz(work / f"timing_uncompiled_{fixture}_k{k}.npz", wave=warm[0][0], jac=warm[0][1])
            print(f"{fixture} K={k}: old/prepared={row['old_over_prepared']:.3f}×", flush=True)
            del arms, methods, warm
    _write_csv(evidence / "timing_uncompiled_comparison.csv", summaries)
    _write_csv(evidence / "timing_uncompiled_runs.csv", samples)
    _write_json(evidence / "timing_uncompiled_receipt.json", {"numeric_policy": policy,
                "scope": "separate historical replay; not used in the main speed ratios", "repeats_excluding_warmup": repeats})
    if any(max(row["max_wave_relative"], row["max_jac_relative"]) >= 1e-13 for row in summaries):
        raise ArithmeticError("historical replay parity exceeded 1e-13")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ART)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.repeats < 8 or args.repeats % 2:
        parser.error("use at least eight, with equal first-position counts")
    with threadpool_limits(limits=1):
        replay(args.work, args.evidence, args.repeats)
