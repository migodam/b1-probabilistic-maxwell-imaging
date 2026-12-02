"""Run train-only paired fits and seal all physical audit receipts before scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
from pathlib import Path
import platform
from time import perf_counter, process_time

import numpy as np
import torch

from baselines import classical
from baselines_tv import TV
from em import Wave, PhysicsError
from fit import DESIGNS, fit


NATIVE = ("dbim_tv", "dbim", "soft_cie", "hard_cie", "nie", "som",
          "soft_cie_900", "soft_cie_legacy_900")
ROOT = Path(__file__).resolve().parent
DEFAULT_ONLINE = ROOT / "data/online"
GPU_GUARD = None


class StopRun(RuntimeError):
    """Hard wall deadline reached before the next audit."""


class Contention(RuntimeError):
    """Yield the accelerator to another active client."""


class Reporter:
    def __init__(self, wave, started, budget):
        self.wave, self.started, self.budget = wave, started, budget
        self.rows, self.mats, self.ports, self.latents = [], [], [], []
        self.best = np.inf
        self.last = None
        self.failures = []
        self.tv = TV(wave.n)

    @property
    def elapsed(self):
        return perf_counter()-self.started

    def check_contention(self):
        if GPU_GUARD is not None and GPU_GUARD.last:
            raise Contention("another client or a failed GPU occupancy query")

    def expired(self):
        self.check_contention()
        return self.elapsed >= self.budget

    def check_time(self):
        if self.expired():
            raise StopRun("paid wall budget reached")

    def failed_derivative(self, error):
        self.failures.append({"wall": self.elapsed, "error": str(error)})

    def __call__(self, m, step, vector=None, **metadata):
        self.check_time()
        row = {"audit": len(self.rows), "step": step, "started": self.elapsed, **metadata}
        self.rows.append(row)
        try:
            state = self.wave.solve(m)
        except PhysicsError as error:
            row.update(wall=self.elapsed, qualified=False, error=str(error))
            self.check_time()
            return None
        loss = self.wave.loss(state)
        tv = self.tv.value(state.m)
        row.update(loss=loss, tv=tv, data_plus_common_tv=loss+tv,
                   residual=state.residual, array_index=None)
        mat = state.m.reshape(self.wave.shape).copy()
        train = np.where(self.wave.mask, state.y, 0.)
        latent = None if vector is None else np.asarray(vector, dtype=np.float64).copy()
        row["wall"] = self.elapsed
        row["qualified"] = bool(row["wall"] <= self.budget and np.isfinite(loss))
        if row["qualified"]:
            self.last = row, mat, train, latent
            if loss < self.best:
                self.best = loss
                self.remember(row, mat, train, latent)
        if row["wall"] > self.budget:
            raise StopRun("candidate completed outside paid wall prefix")
        return state

    def remember(self, row, mat, ports, latent):
        row["array_index"] = len(self.mats)
        self.mats.append(mat)
        self.ports.append(ports)
        if latent is not None:
            self.latents.append(latent)

    def arrays(self):
        if self.last is not None:
            if self.last[0]["array_index"] is None:
                self.remember(*self.last)
            self.last[0]["last_paid_proposal"] = True
        return {"mats": np.asarray(self.mats), "port_train": np.asarray(self.ports),
                "latent": np.asarray(self.latents)}


def write_json(path, data):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def run_lane(job):
    online, dest, item, names, args, job_index = job
    target = dest / "lanes" / item["id"]
    target.mkdir(exist_ok=True, parents=True)
    offset = job_index % len(names)
    names = names[offset:]+names[:offset]
    receipts = []
    for name in names:
        path = target / f"{name}.json"
        if path.exists() and path.with_suffix(".npz").exists():
            with path.open() as stream:
                previous = json.load(stream)
            if (previous["budget"] != args.budget or previous["max_steps"] != max_steps(name, item, args)
                or previous["seed"] != args.seed or previous["initial"] != args.initial
                or previous["backend"] != args.backend):
                raise ValueError(f"Receipt belongs to another configuration: {path}")
            receipts.append({"id": item["id"], "method": name})
            continue
        guard_mark = None if GPU_GUARD is None else GPU_GUARD.ready()
        started, cpu_start = perf_counter(), process_time()
        with np.load(online/f"{item['id']}.npz", allow_pickle=False) as files:
            problem = dict(files)
        backend = args.backend
        if backend == "cuda_auto":
            backend = "dense_cuda" if item["n"] <= 36 else "nine_cuda"
        wave = Wave(problem, backend=backend, deadline=started+args.budget)
        wave.measured = item["lane"] == "fresnel"
        wave.initial = min(args.initial, wave.chi_max*.25)
        report = Reporter(wave, started, args.budget)
        setup_wall = report.elapsed
        state, extra = "method stopped", {}
        step_cap = max_steps(name, item, args)
        try:
            if name in DESIGNS:
                extra = fit(name, wave, report, steps=step_cap, seed=args.seed, initial=args.initial)
            else:
                extra = classical(name, wave, report, steps=step_cap, budget=report.expired) or {}
        except Contention as error:
            if GPU_GUARD is not None:
                write_json(target/f"{name}__contended.json", {"stop": str(error), "rows": report.rows,
                           "wall": report.elapsed, "counts": dict(wave.counts)})
            raise
        except StopRun as error:
            state = str(error)
        except PhysicsError as error:
            report.failed_derivative(error)
            state = f"physical derivative problem ({error})"
        if GPU_GUARD is not None and GPU_GUARD.uncertainty(guard_mark):
            write_json(target/f"{name}__contended.json", {"stop": "foreign accelerator activity",
                       "wall": report.elapsed, "rows": report.rows, "counts": dict(wave.counts)})
            raise Contention("foreign accelerator activity entered a paid prefix")
        arrays = report.arrays()
        finish = report.elapsed
        record = dict(id=item["id"], method=name, metadata=item, backend=args.backend,
                      physical_backend=backend, box=[0., wave.chi_max], n=wave.n, budget=args.budget,
                      max_steps=step_cap, stop=state, setup_wall=setup_wall, wall=finish,
                      cpu=process_time()-cpu_start, counts=dict(wave.counts), rows=report.rows,
                      qualified=sum(row.get("qualified", False) for row in report.rows),
                      errors=wave.errors+report.failures, stats=extra, seed=args.seed, initial=args.initial,
                      hostname=platform.node(), current_threads=torch.get_num_threads(),
                      has_network=name in DESIGNS and DESIGNS[name].field != "pixel")
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **arrays)
        temp.replace(path.with_suffix(".npz"))
        write_json(path, record)
        receipts.append({"id": item["id"], "method": name})
        if args.log_lanes:
            print(f"{item['id']} {name} paid={finish:.3f} count={record['qualified']} {state}", flush=True)
    return receipts


def max_steps(name, item, args):
    if item["lane"] == "fresnel" and name in ("soft_cie_900", "soft_cie_legacy_900", "dbim"):
        return args.measured_long_steps
    return args.classical_steps if name in NATIVE else args.steps


def worker_init():
    torch.set_num_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--online", type=Path, default=DEFAULT_ONLINE)
    parser.add_argument("--methods", default="rff,dbim_tv,soft_cie,hard_cie,nie,som")
    parser.add_argument("--lane", action="append")
    parser.add_argument("--match", action="append")
    parser.add_argument("--grid", type=int, action="append")
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--budget", type=float, default=30.)
    parser.add_argument("--steps", type=int, default=56)
    parser.add_argument("--classical-steps", type=int, default=200)
    parser.add_argument("--measured-long-steps", type=int, default=900)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--initial", type=float, default=.1)
    parser.add_argument("--log-lanes", action="store_true")
    args = parser.parse_args()
    names = args.methods.split(",")
    if any(x not in NATIVE and x not in DESIGNS for x in names):
        raise ValueError("Requested method is unavailable")
    args.out.mkdir(exist_ok=True, parents=True)
    rows = json.loads((args.online/"manifest.json").read_text())["observations"]
    exact = None if args.ids_file is None else set(args.ids_file.read_text().split())
    chosen = [i for i in rows if i["pol"] == "TM"
              and (exact is None or i["id"] in exact)
              and (args.lane is None or i["lane"] in args.lane)
              and (args.grid is None or i["n"] in args.grid)
              and (args.match is None or any(x in i["id"] for x in args.match))]
    if not chosen:
        raise ValueError("No observations matched")
    if args.limit is not None:
        chosen = chosen[:args.limit]
    print(f"Run {len(chosen)} views x {len(names)} arms on {args.workers} workers", flush=True)
    jobs = [(args.online, args.out, item, names, args, j) for j, item in enumerate(chosen)]
    worker_init()
    if args.backend == "cuda_auto":
        global GPU_GUARD
        if args.workers != 1:
            raise ValueError("CUDA panel must have one worker for auditable ownership")
        sys.path.insert(0, os.environ["DIR4_NINE_POINT"])
        from gpu_guard import GPUAvailability
        GPU_GUARD = GPUAvailability(True)
    if args.workers == 1:
        try:
            results = list(map(run_lane, jobs))
        except Contention as error:
            print(error, flush=True)
            raise SystemExit(74) from error
        finally:
            if GPU_GUARD is not None:
                GPU_GUARD.close()
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init) as pool:
            results = list(pool.map(run_lane, jobs, chunksize=1))
    pairs = [pair for group in results for pair in group]
    write_json(args.out/"seal.json", dict(pairs=pairs, objective="normalized original-frequency TM data SSE/2",
                                         budgets=[args.budget], declared_methods=names,
                                         platform=platform.platform(), workers=args.workers))
    print(f"SEALED {len(pairs)}", flush=True)


if __name__ == "__main__":
    main()
