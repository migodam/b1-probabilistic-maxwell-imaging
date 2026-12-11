"""Measure the existing dyadic and shared multi-source VIE on the local host."""
import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                      "port_maxwell_gpu_fresnel_20261207" / "refine"))
from batched_vie import DyadicGPU, bicgstab_rows
from kernel3 import Kernel3


def measure(seconds, device):
    started = perf_counter()
    summary = {"host": platform.platform(), "device": device, "runs": []}
    configurations = ((12, 24) if device == "cpu" else (16, 32))
    for n in configurations:
        deadline = started + seconds * (1 if n == configurations[-1] else .42)
        init = perf_counter()
        kernel = Kernel3(n, side=1.25, k=2 * np.pi * 3.6 / 3)
        setup = perf_counter() - init
        rng = np.random.default_rng(406024 + n)
        positions = kernel.points
        material = np.where(np.linalg.norm(positions - [.04, -.03, .02], axis=-1) < .36, 3.0, 0.)
        material *= 1.
        xyz = np.tile(np.eye(3)[[0, 1, 2, 0]], (n**3, 1)).reshape(n**3, 4, 3)
        direction = np.eye(3)[[2, 0, 1, 1]].T
        incident = (xyz * np.exp(1j * kernel.k * positions @ direction)[..., None])
        incident = incident.transpose(1, 0, 2).reshape(4, -1)
        x = np.repeat(material.astype(complex) * (1 + .02j), 3)
        if device == "gpu":
            worker = DyadicGPU(kernel)
            xp = worker.cp
            summary["gpu_name"] = xp.cuda.runtime.getDeviceProperties(0)["name"].decode()
            summary["gpu_bytes_total"] = int(xp.cuda.Device().mem_info[1])
            sync = xp.cuda.get_current_stream().synchronize
            apply = worker.apply
            x = xp.asarray(x, dtype=xp.complex64)
            incident = xp.asarray(incident, dtype=xp.complex64)
        else:
            xp = np

            def sync():
                return None

            def apply(rows):
                return np.ascontiguousarray(kernel.apply(rows.T).T)

        rhs = x * incident
        diag = 1 / (1 - x * kernel.self_term)
        counts = [0, 0]

        def preconditioned(rows):
            j = rows * diag
            g = apply(j)
            counts[0] += 1
            counts[1] += len(rows)
            return j - x * g

        cases = []
        worst = []
        apply_times = []
        while not cases or perf_counter() < deadline:
            probe = xp.asarray(rng.standard_normal((4, len(x))), dtype=incident.dtype)
            sync()
            begin = perf_counter()
            apply(probe)
            sync()
            apply_times.append(perf_counter() - begin)
            begin = perf_counter()
            state = bicgstab_rows(xp, preconditioned, rhs, max_steps=160, rtol=3e-6) * diag
            sync()
            cases.append(perf_counter() - begin)
            residual = xp.linalg.norm(state - x * apply(state) - rhs, axis=1)
            worst.append(float(xp.max(residual / xp.linalg.norm(rhs, axis=1))))
        row = {"n": n, "pad": kernel.pad, "rhs": 4, "seconds_setup": setup,
               "seconds_dyadic_median": float(np.median(apply_times)),
               "seconds_solve_median": float(np.median(cases)), "repetitions": len(cases),
               "max_original_residual": max(worst), "batched_mvp_total": counts[0],
               "rhs_mvp_total": counts[1]}
        summary["runs"].append(row)
        print(json.dumps(row), flush=True)
    summary["seconds"] = perf_counter() - started
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", default=120., type=float)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    output = measure(args.seconds, args.device)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
