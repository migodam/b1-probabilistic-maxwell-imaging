"""Equal-precision fixed-candidate loaded-port replay using an open-state Schur solve."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, perf_counter, process_time, sleep

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


def prepare(output, sealed):
    from tm import cm, read, training

    rows = training("compact")
    arrays = {}
    for case in (0, 3):
        mat = read(sealed / f"compact__{case:02d}__full_port__gn__0__direct.npz")["chi"]
        index = np.flatnonzero(mat)
        boundary = str(rows["scenario_ids"][case]).split("__")[-1]
        b = cm.compact_background(float(rows["frequency_hz"]), boundary)
        prefix = f"c{case}_"
        arrays.update({
            prefix + "G": np.ascontiguousarray(b.G[np.ix_(index, index)]),
            prefix + "B": np.ascontiguousarray(b.B[index]),
            prefix + "C": np.ascontiguousarray(b.C[:, index]),
            prefix + "Z": b.Z,
            prefix + "X": mat[index],
            prefix + "id": rows["observation_ids"][case],
        })
    np.savez_compressed(output, **arrays)


def visible_compute():
    command = ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=8)
    return [(int(row[0]), row[1].strip().replace("\\", "/").rsplit("/", 1)[-1].lower())
            for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
            if len(row) > 1 and row[0].strip().isdigit()]


def claim_window(timeout):
    """Use the existing shared queue convention, excluding only desktop apps."""
    allowed = {"chatgpt.exe", "steam.exe", "dwm.exe"}
    start = monotonic()
    blocked = None
    for _ in range(2 + int(timeout / 5)):
        peers = [(p, name) for p, name in visible_compute() if p != os.getpid() and name not in allowed]
        if not peers:
            return
        if blocked != peers:
            print(f"RTX_QUEUE other compute: {peers}", flush=True)
            blocked = peers
        if monotonic() - start >= timeout:
            break
        sleep(5)
    raise TimeoutError("The existing GPU work retained the timed window.")


class Backend:
    def __init__(self, cuda):
        self.cuda = cuda
        if cuda:
            import torch
            self.torch = torch
        else:
            from scipy.linalg import lu_factor, lu_solve
            self.lu_factor, self.lu_solve = lu_factor, lu_solve

    def array(self, value):
        return self.torch.as_tensor(value, device="cuda", dtype=self.torch.complex128) if self.cuda else value

    def eye(self, size):
        return self.array(np.eye(size, dtype=complex))

    def solve(self, a, b):
        if self.cuda:
            return self.torch.linalg.solve(a, b)
        return self.lu_solve(self.lu_factor(a, check_finite=False), b, check_finite=False)

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()

    def cpu(self, value):
        return value.detach().cpu().numpy() if self.cuda else value


def loaded_original(engine, a, x_b, g, b, c, z, loads):
    ans = []
    n = len(z)
    for load in loads:
        empty = engine.solve(z + load, engine.eye(n))
        current = engine.solve(a + (x_b @ empty) @ c, x_b @ empty)
        inc = -empty @ (c @ current)
        field = b @ (empty + inc) + g @ current
        ans.append((inc, current, field))
    return ans


def loaded_schur(engine, a, x_b, g, b, c, z, loads):
    j_current = engine.solve(a, x_b)
    dz = c @ j_current
    field_current = b + g @ j_current
    ans = []
    n = len(z)
    identity = engine.eye(n)
    for load in loads:
        empty = engine.solve(z + load, identity)
        loaded = engine.solve(z + load + dz, identity)
        current = j_current @ loaded
        ans.append((loaded - empty, current, field_current @ loaded))
    return ans


def compare(args):
    if args.cuda:
        claim_window(args.guard_seconds)
    engine = Backend(args.cuda)
    report = {"device": engine.torch.cuda.get_device_name() if args.cuda else "Mac CPU, one BLAS thread",
              "dtype": "complex128", "repeats": args.repeats, "rows": []}
    with np.load(args.input) as data:
        for case in (0, 3):
            prefix = f"c{case}_"
            g, b, c, z, x = tuple(engine.array(data[prefix + key]) for key in ("G", "B", "C", "Z", "X"))
            a = engine.eye(len(x)) - x[:, None] * g
            x_b = x[:, None] * b
            n = len(z)
            loads = [engine.array(np.eye(n, dtype=complex) * value)
                     for value in (0., .12, .28, .5, .9, 1.4)]
            for q in (1, 6):
                arguments = engine, a, x_b, g, b, c, z, loads[:q]
                original = loaded_original(*arguments)
                schur = loaded_schur(*arguments)
                engine.sync()
                difference, residual = 0., 0.
                for baseline, proposed in zip(original, schur, strict=True):
                    for raw, candidate in zip(baseline, proposed, strict=True):
                        raw, candidate = engine.cpu(raw), engine.cpu(candidate)
                        difference = max(difference, np.linalg.norm(candidate - raw) / np.linalg.norm(raw))
                    _, j, e = tuple(engine.cpu(v) for v in proposed)
                    residual = max(residual, np.linalg.norm(j - engine.cpu(x)[:, None] * e)
                                   / np.linalg.norm(j))
                if max(difference, residual) > 2e-10:
                    raise ArithmeticError((case, q, float(difference), float(residual)))
                durations = {"direct": [], "schur": []}
                elapsed_cpu = {"direct": [], "schur": []}
                commands = (("direct", loaded_original), ("schur", loaded_schur))
                for order in range(args.repeats):
                    for name, method in (commands if order % 2 == 0 else commands[::-1]):
                        engine.sync()
                        started, cpu = perf_counter(), process_time()
                        method(*arguments)
                        engine.sync()
                        durations[name].append(perf_counter() - started)
                        elapsed_cpu[name].append(process_time() - cpu)
                report["rows"].append({
                    "observation_id": str(data[prefix + "id"]), "ports": n, "active_cells": len(x),
                    "loads": q, "max_relative_difference": float(difference),
                    "max_original_state_residual": float(residual), "seconds": durations,
                    "process_cpu_seconds": elapsed_cpu,
                    "speedup": float(np.median(durations["direct"]) / np.median(durations["schur"])),
                    "work": {"direct": {"material_lu": q, "rhs": q*n, "green_rhs_mvp": q*n, "port_lu": q},
                             "schur": {"material_lu": 1, "rhs": n, "green_rhs_mvp": n, "port_lu": 2*q}},
                })
    if args.cuda:
        allowed = {"chatgpt.exe", "steam.exe", "dwm.exe"}
        report["competing_compute_at_finish"] = [
            p for p, name in visible_compute() if p != os.getpid() and name not in allowed
        ]
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps([{"load_count": r["loads"], "speedup": r["speedup"]} for r in report["rows"]]),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "compare"))
    parser.add_argument("--sealed", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--guard-seconds", type=float, default=240.)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output, args.sealed)
    else:
        compare(args)


if __name__ == "__main__":
    main()
