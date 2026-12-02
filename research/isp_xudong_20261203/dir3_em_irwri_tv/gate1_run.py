"""Train-only same-wall comparison using the parent contract's original VIE."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parents[1] / "operator_fixedpoint_isp_20261202" / "gate1"
sys.path.insert(0, str(PRIOR))
from prepare import DATA, load
from run import (Monitor, Ports, _PhysicalFailure, _Timer, _WallLimit,
                 dbim_tv, inherited_cie)

from irwri_pixel import irwri
from mr_csi import mr_csi


ARMS = ("dbim_tv", "soft_cie", "hard_cie", "mr_csi", "irwri_tv")
DIAGNOSTIC_ARMS = ("irwri_air_calibrated", "irwri_full_wall")
UPPER_FILES = ("upper.json", "upper_regional.json", "upper_austria.json",
               "upper_fresnel_single.json", "upper_fresnel_joint.json",
               "upper_fresnel_low.json", "upper_multiring.json")
REFERENCE_EXCLUSIONS = {"austria_eps4_400MHz__full_fold", "austria_eps4_400MHz__half_fold"}


def qualification():
    qualified = {}
    for filename in UPPER_FILES:
        for row in json.loads((PRIOR / filename).read_text())["rows"]:
            qualified[row["case"], row["band"]] = row["qualified"]
    return qualified


def case_roster(data=DATA):
    return json.loads((data / "manifest.json").read_text())["cases"]


def deny_scoring_reads(event, params):
    if event == "open" and isinstance(params[0], (str, bytes)):
        parts = Path(str(params[0])).parts
        if any(token in parts for token in ("offline", "upper_material", "private")):
            raise PermissionError("An offline file was requested by an online solver")


class TimedMonitor(Monitor):
    def audit(self, material, step, label):
        start = perf_counter()
        accepted = False
        try:
            accepted = super().audit(material, step, label)
            return accepted
        finally:
            self.timer.log(event="candidate_vie_audit", step=step, label=label,
                           qualified=accepted, elapsed_wall_s=perf_counter() - start)


def run_arm(case, arm, directory, data=DATA):
    start, cpu = perf_counter(), process_time()
    budget = case["wall_cap_s"]
    timer = _Timer(budget, start)
    arrays = [load(data / "online" / f"{case['id']}--{band}.npz") for band in case["bands"]]
    ports = [Ports(a) for a in arrays]
    monitor = TimedMonitor(ports, timer)
    error = None
    try:
        monitor.audit(monitor.last_raw, 0, "shared_air")
        if case.get("schedule") == "continuation":
            stop = continuation(ports, arm, timer, monitor)
        elif case.get("probe") and arm == "dbim_tv":
            stop = dbim_tv_start(ports[0], timer, monitor, monitor.last_raw)
        elif arm == "irwri_tv":
            stop = irwri(ports, timer, monitor)
        elif arm == "irwri_air_calibrated":
            stop = irwri(ports, timer, monitor, source_calibration="frozen_air")
        elif arm == "irwri_full_wall":
            stop = irwri(ports, timer, monitor, outer_cap=None)
        elif arm == "mr_csi":
            stop = mr_csi(ports, timer, monitor)
        elif arm == "dbim_tv":
            stop = dbim_tv(ports, timer, monitor)
        else:
            stop = inherited_cie(ports, timer, monitor, arm)
    except _WallLimit:
        stop = "wall_budget"
    except (_PhysicalFailure, ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError) as issue:
        error, stop = f"{type(issue).__name__}: {issue}", "numerical_stop"
    elapsed, elapsed_cpu = timer.wall(), process_time() - cpu
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / arm
    paid = [candidate for candidate in monitor.paid if candidate[0] <= budget]
    selected = min(range(len(paid)), key=lambda i: paid[i][2]) if paid else None
    chosen = paid[selected] if selected is not None else None
    np.savez_compressed(path.with_suffix(".npz"), raw_m=monitor.last_raw,
                        selected_m=chosen[3] if chosen else monitor.last_raw,
                        paid_m=np.array([candidate[3] for candidate in paid]),
                        paid_wall=np.array([candidate[0] for candidate in paid]),
                        paid_step=np.array([candidate[1] for candidate in paid]),
                        paid_fit=np.array([candidate[2] for candidate in paid]),
                        **getattr(monitor, "stage_arrays", {}))
    cost = dict(id=case["id"], arm=arm, status="qualified" if paid else "no_paid_candidate",
                stop=stop, error=error, elapsed_wall_s=elapsed, elapsed_cpu_s=elapsed_cpu,
                budget_s=budget, counts=dict(timer.counts), paid_candidates=len(paid),
                selected_index=selected, selected_fit=chosen[2] if chosen else None,
                selected_wall_s=chosen[0] if chosen else None,
                paid_fit_metric="mean_band_normalized_sse", history=timer.history)
    path.with_suffix(".json").write_text(json.dumps(cost, indent=2) + "\n")
    print(case["id"], arm, stop, len(paid), f"{chosen[2]:.6f}" if paid else "-",
          f"{elapsed:.3f}s", error or "", flush=True)


def continuation(ports, arm, timer, monitor):
    """Frequency continuation for the supplemental probe only."""
    material = monitor.last_raw
    monitor.stage_arrays = {}
    for index, (port, fraction) in enumerate(zip(ports, (.22, .55, .87), strict=True)):
        timer.check()
        timer.local_deadline = timer.start + fraction * timer.budget
        local = TimedMonitor([port], timer)
        local.last_raw = material.copy()
        timer.log(event="probe_continuation_begin", band=index, stage_fraction=fraction)
        try:
            local.audit(material, 0, "probe_incoming_band")
            if arm == "irwri_tv":
                stop = irwri([port], timer, local, initial=material)
            elif arm == "dbim_tv":
                stop = dbim_tv_start(port, timer, local, material)
            else:
                raise ValueError("Probe continuation has IR-WRI+TV and DBIM+TV arms")
        except _WallLimit:
            stop = "stage_wall"
        finally:
            timer.local_deadline = timer.deadline
        prefix = [entry for entry in local.paid if entry[0] <= fraction * timer.budget]
        if prefix:
            material = min(prefix, key=lambda entry: entry[2])[3]
        monitor.stage_arrays[f"stage_{index}_m"] = material.copy()
        timer.log(event="probe_continuation_end", band=index, paid_band_candidates=len(prefix), stop=stop)
        # Reaudit each transfer on the pooled original bands. Charge this
        # against the next stage's allowance and save the on-time prefix.
        if index == len(ports) - 1:
            monitor.audit(material, index + 1, "probe_shared_all_bands")
    return "continuation_finished"


def dbim_tv_start(port, timer, monitor, material):
    # The probe shares the parent DBIM update, starting at the previous band.
    from probe_dbim import dbim_tv_seeded

    return dbim_tv_seeded([port], timer, monitor, material)


def run_case(args):
    case, arms, output, data, overwrite = args
    sys.addaudithook(deny_scoring_reads)
    with threadpool_limits(limits=1, user_api="blas"):
        for arm in arms:
            directory = output / case["id"]
            if overwrite or not all((directory / f"{arm}.{ext}").is_file() for ext in ("json", "npz")):
                run_arm(case, arm, directory, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=(*ARMS, *DIAGNOSTIC_ARMS))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=HERE / "gate1" / "runs")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    qualified = qualification()
    entries = []
    for case in case_roster(args.data):
        if args.case and case["id"] not in args.case:
            continue
        if not case.get("probe") and (case["id"] in REFERENCE_EXCLUSIONS or not all(
                qualified.get((case["id"], band), False) for band in case["bands"])):
            print(case["id"], "not_eligible_under_parent_contract", flush=True)
            continue
        arms = list(args.arms)
        random.Random("20261203-" + case["id"]).shuffle(arms)
        entries.append((case, arms, args.out, args.data, args.overwrite))
    if not entries:
        raise SystemExit("No eligible case")
    if args.workers == 1:
        for entry in entries:
            run_case(entry)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_case, entries, chunksize=1))


if __name__ == "__main__":
    main()
