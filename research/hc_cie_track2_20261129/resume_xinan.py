"""Resume complete start/method groups, keeping a common XINAN core class per new group."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import asdict
import json
from pathlib import Path
import time

from run_study import Task, basin_tasks, execute, read_receipt
from inputs_model import AUSTRIA, HERE, R13

OUTPUT = HERE / "results" / "runs"
PLANS = HERE / "results" / "xinan_affinity_plan.json"


def performance_cores():
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.GetSystemCpuSetInformation.argtypes = (ct.c_void_p, wt.ULONG, ct.POINTER(wt.ULONG), wt.HANDLE, wt.ULONG)
    kernel.GetSystemCpuSetInformation.restype = wt.BOOL
    size = wt.ULONG()
    kernel.GetSystemCpuSetInformation(None, 0, ct.byref(size), None, 0)
    buf = ct.create_string_buffer(size.value)
    if not kernel.GetSystemCpuSetInformation(buf, size, ct.byref(size), None, 0):
        raise ct.WinError(ct.get_last_error())
    entries = {}
    offset = 0
    while offset < size.value:
        record = buf[offset:offset+32]
        length = int.from_bytes(record[:4], "little")
        typ = int.from_bytes(record[4:8], "little")
        group = int.from_bytes(record[12:14], "little")
        if typ == 0 and group == 0:
            logical, core, efficiency = record[14], record[15], record[18]
            entries.setdefault(efficiency, {}).setdefault(core, logical)
        if length <= 0:
            raise RuntimeError("Invalid Windows CPU-set record")
        offset += length
    if len(entries) != 2:
        raise RuntimeError(f"Expected two hardware core classes, got {tuple(entries)}")
    return sorted(entries[max(entries)].values())


def pin_performance():
    cores = performance_cores()
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wt.HANDLE
    kernel.SetProcessAffinityMask.argtypes = (wt.HANDLE, ct.c_size_t)
    kernel.SetProcessAffinityMask.restype = wt.BOOL
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), sum(1 << i for i in cores)):
        raise ct.WinError(ct.get_last_error())
    return cores


def make_plan():
    cases = AUSTRIA + R13
    groups = defaultdict(list)
    for job in basin_tasks():
        if job.case in cases:
            groups[job.case, job.initial].append(job)
    selection = {"mixed": [], "performance": [], "already_completed": []}
    for jobs in groups.values():
        done = [j for j in jobs if (rec := read_receipt(OUTPUT, j)) is not None and rec["status"] == "completed"]
        for job in jobs:
            key = "already_completed" if job in done else ("mixed" if done else "performance")
            selection[key].append(asdict(job))
    PLANS.write_text(json.dumps(selection, indent=2) + "\n")
    print({in_name:len(group) for in_name,group in selection.items()})


def drain(mode, workers):
    plan = json.loads(PLANS.read_text())
    jobs = [Task(**row) for row in plan[mode]]
    remaining = [j for j in jobs if (rec := read_receipt(OUTPUT, j)) is None or rec["status"] != "completed"]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = HERE / "results" / f"queue_{mode}_{stamp}.jsonl"
    t0 = time.perf_counter()
    with log.open("x", buffering=1) as f:
        def write(row):
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f, flush=True)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
        cores = pin_performance() if mode == "performance" else None
        write({"event":"started","mode":mode,"workers":workers,"queued":len(remaining),
               "parent_performance_core_logical_cpus":cores})
        count = 0
        failed = 0
        with ProcessPoolExecutor(max_workers=workers, initializer=pin_performance if mode == "performance" else None) as pool:
            futures = {pool.submit(execute, j, OUTPUT): j for j in remaining}
            for fut in as_completed(futures):
                result = fut.result()
                failed += result["status"] != "completed"
                count += 1
                write({"event":"result","mode":mode,"finished":count,"task":futures[fut].stem,**result})
        write({"event":"finished","mode":mode,"attempts":count,"failed":failed,
               "session_wall_s":time.perf_counter()-t0})
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "mixed", "performance"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.mode == "plan":
        make_plan()
    else:
        drain(a.mode, a.workers)
