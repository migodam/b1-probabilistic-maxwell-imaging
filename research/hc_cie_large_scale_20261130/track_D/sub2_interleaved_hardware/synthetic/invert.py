"""Fit only public training measurements using frozen, inherited 2D baselines."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import platform
import time
import traceback

from acquire import HERE, LONG_OBJECTS
from baselines import invert as fit
from physics import save_json

METHODS = ("soft", "nie")
CAPS = (100, 500)


def manifest_rows(out):
    return json.loads((out / "MANIFEST.json").read_text())["rows"]


def use_long_case(row, obs):
    return row["object"] in LONG_OBJECTS and row["condition"] == "3" and obs["nominal_noise_pct"] == 10


def jobs(out, rows=None, caps=CAPS):
    for row in manifest_rows(out) if rows is None else rows:
        for obs in row["observations"]:
            for cap in caps:
                if cap == 100 or use_long_case(row, obs):
                    yield from ((out, obs["id"], method, cap) for method in METHODS)


def endpoint_path(out, key, method, cap):
    filename = f"{key}__released_nosource_dual_global__zero.npz" if method == "soft" else f"{key}.npz"
    return out / f"predictions_{cap}" / method / filename


def run_one(job):
    try:
        return fit(job), None
    except Exception:
        return None, traceback.format_exc()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "run")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--objects", help="Comma-separated object IDs; default all")
    parser.add_argument("--caps", type=int, nargs="+", choices=CAPS, default=CAPS)
    parser.add_argument("--label", default="local")
    cfg = parser.parse_args()
    start = time.perf_counter()
    out = cfg.output.resolve()
    names = set(cfg.objects.split(",")) if cfg.objects else None
    rows = [row for row in manifest_rows(out) if names is None or row["object"] in names]
    plan = list(jobs(out, rows, cfg.caps))
    if not plan or names is not None and names != {row["object"] for row in rows}:
        raise ValueError("Invalid object shard")
    failures = []
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        tasks = {pool.submit(run_one, j): j for j in plan}
        for i, task in enumerate(as_completed(tasks), 1):
            _, failure = task.result()
            if failure:
                _, key, method, cap = tasks[task]
                failures.append(dict(key=key, method=method, cap=cap, error=failure))
                print(f"FAILED {key} {method} {cap}\n{failure}", flush=True)
                save_json(out / f"FAILURES_{cfg.label}.json", failures)
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} processed, failures={len(failures)}, wall={time.perf_counter()-start:.1f}s", flush=True)
    save_json(out / f"COMPLETION_{cfg.label}.json", dict(jobs=len(plan), failures=failures,
              objects=sorted({row['object'] for row in rows}), caps=cfg.caps, workers=cfg.workers,
              host=platform.node(), platform=platform.platform(), wall_s=time.perf_counter()-start))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
