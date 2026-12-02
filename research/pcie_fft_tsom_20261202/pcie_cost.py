"""Consolidate disjoint setup/solve counts and outer wall/cpu receipts."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PREFIX = HERE.parent/"va_cie_tap_20261201/part2_large_scale_engine/results/inverse_r07/shared_1lambda/prefix"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def from_events(events, *, add_factor):
    counts = Counter()
    for event in events:
        if add_factor:
            counts.update((event.get("setup") or {}).get("counts", {}))
        counts.update(event.get("solve", {}).get("cost", {}).get("counts", {}))
    return counts


def count_columns(counts):
    fft = sum(value for key, value in counts.items() if key.endswith("_2D_transforms"))
    return dict(
        FFT_2D_transforms=fft, Green_FFT_kernel_setups=counts.get("Green_kernel_FFT_setup", 0),
        sparse_LU=counts.get("sparse_LU", 0), all_LU=counts.get("LU", 0),
        sparse_forward_RHS=counts.get("sparse_LU_forward_RHS", 0),
        sparse_adjoint_RHS=counts.get("sparse_LU_adjoint_RHS", 0),
        woodbury_port_factors=counts.get("pcie_woodbury_cholesky", 0)
            +counts.get("pcie_restricted_port_cholesky", 0),
        coefficient_cho_factors=counts.get("pcie_restricted_state_cholesky", 0),
        all_counts=json.dumps(dict(counts), sort_keys=True),
    )


def single(root, *, scope="primary", phases=("fixed","gate"), prefix_filter=()):
    for phase in phases:
        for path in sorted((root/phase).glob("*/*.json")):
            if path.name.endswith(".error.json"):
                continue
            r=read(path)
            if "audits" not in r or (prefix_filter and not path.parent.name.startswith(prefix_filter)):
                continue
            counts=Counter(r["counts"])
            recovered = r["arm"] == "dbim" and not r.get("counts_include_wave_solves")
            if recovered:
                counts.update(from_events(r["events"], add_factor=False))
            yield dict(queue="single", scope=scope, phase=phase, observation=r["observation_id"], arm=r["arm"],
                       device=r["device"], operator_side=r["operator_side"],
                       wall_s=r["end_to_end_wall_s"], CPU_s=r.get("CPU_s"), gpu_interval_s=r.get("device_interval_s"),
                       updates=r["updates"], shared_prefix_wall_s=None,
                       run_executed_for_this_route=not r.get("reuse_fixed_no_early_gate", False),
                       stop_reason=r["stop_reason"], ledger_amendment="DBIM counters from disjoint solve exits" if recovered else None,
                       **count_columns(counts))


def large(root):
    for path in sorted(root.glob("*/*/*/*/*.json")):
        if path.name.endswith(".error.json"):
            continue
        r=read(path)
        if "stages" not in r or "run_wall_seconds" not in r:
            continue
        counts = Counter()
        for stage in r["stages"]:
            counts.update(stage.get("counts", {}))
            counts.update(from_events(stage.get("events", ()), add_factor=True))
        archived = PREFIX/f"{r['observation']}.json"
        if archived.is_file():
            counts.update(from_events(read(archived)["events"], add_factor=True))
        yield dict(queue="multiband", scope="primary", phase=r["schedule"], observation=r["observation"], arm=r["method"],
                   device=r["device"], operator_side=r["side"], wall_s=r["run_wall_seconds"],
                   CPU_s=r.get("run_cpu_seconds"), gpu_interval_s=None,
                   updates=counts.get("auxiliary_material_current_steps"),
                   shared_prefix_wall_s=r["shared_prefix_wall_seconds"],
                   run_executed_for_this_route=True,
                   stop_reason=r["status"], ledger_amendment=None, **count_columns(counts))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", type=Path, default=HERE/"production")
    parser.add_argument("--large", type=Path, default=HERE/"large")
    parser.add_argument("--fresnel-coarse", type=Path, default=HERE/"production_fresnel_coarse")
    parser.add_argument("--superseded", type=Path)
    parser.add_argument("--out", type=Path, default=HERE/"COST_LEDGER.csv")
    args=parser.parse_args()
    rows=[*single(args.single),*single(args.fresnel_coarse,scope="fresnel_coarse"),*large(args.large)]
    if args.superseded:
        rows.extend(single(args.superseded,scope="historical_before_box_correction",
                           phases=("fixed",),prefix_filter=("r13_","r14_")))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
