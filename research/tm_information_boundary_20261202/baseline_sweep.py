"""Run and seal blind six-arm single-frequency results from online-only NPZ inputs."""
from __future__ import annotations

import os

for _thread_setting in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_setting] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

from .baseline_methods import ARMS, norm2, run_arm, run_dbim
from .physics import TMOperator


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_INPUT = ROOT / ".artifacts/tm_information_boundary_20261202/online"
DEFAULT_OUTPUT = HERE / "baseline_results"
PRIMARY_SIZES = ("d1p0", "d2p5", "d4p0", "d6p0")


@lru_cache(maxsize=6)
def _operator(side, width, k, tx, rx, distance, loss, quadrature, receiver_order):
    return TMOperator(
        side, width, k, tx, rx, distance, loss,
        quadrature=quadrature, receiver_order=receiver_order,
    )


def read_online(path):
    with np.load(path, allow_pickle=False) as record:
        op = _operator(
            int(record["inverse_side"]), float(record["width"]), float(record["k"]),
            tuple(record["tx_angles"]), tuple(record["rx_angles"]),
            float(record["rx_radius"]), float(record["loss"]),
            str(record["inverse_quadrature"].item()),
            int(record["receiver_order"]) if "receiver_order" in record else 4,
        )
        info = {key: record[key].item() for key in ("obs_id", "diameter_wavelengths", "noise", "radius", "sigma")}
        info["aperture"] = int(path.stem.split("__a")[1].split("__")[0])
        return op, record["Y"], info


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    return value


def _write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def result_arrays(result):
    return {
        "raw_m": result.raw_m, "selected_m": result.selected_m,
        "raw_data": result.raw_data, "selected_data": result.selected_data,
        "raw_native_data": result.raw_native_data,
        "candidate_m": result.candidate_m, "candidate_data": result.candidate_data,
        "candidate_steps": result.candidate_steps, "candidate_cpu": result.candidate_cpu,
    }


def write_result(destination, result, y, obs, arm, max_cpu, mode, op, input_sha):
    results_dir = destination / mode / obs["obs_id"]
    results_dir.mkdir(parents=True, exist_ok=True)
    snapshot = results_dir / f"{arm}.npz"
    tmp = snapshot.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **result_arrays(result))
    tmp.replace(snapshot)

    norm_y = norm2(y)**0.5
    info = dict(
        **obs, arm=arm, mode=mode, side=op.side, tx=y.shape[0], rx=y.shape[1],
        source_sha256=input_sha, cpu_cap_s=max_cpu,
        geometry_setup_cpu_s=op.setup_cpu_s, geometry_setup_wall_s=op.setup_wall_s,
        elapsed_cpu=result.elapsed_cpu, elapsed_wall=result.elapsed_wall,
        updates=result.updates, stop=result.stop, selected_step=int(result.selected_step),
        raw_rel_res=norm2(result.raw_data-y)**0.5/norm_y,
        native_rel_res=norm2(result.raw_native_data-y)**0.5/norm_y,
        selected_rel_res=norm2(result.selected_data-y)**0.5/norm_y,
        selected_radius_ratio=norm2(result.selected_data-y)**0.5/obs["radius"],
        physical_candidate_count=len(result.candidate_steps),
        counts=result.counts, history=result.history,
    )
    _write_json(results_dir / f"{arm}.json", info)
    return info


def _one_case(input_path, output, arms, mode, max_cpu, overwrite):
    rows = []
    op, y, info = read_online(input_path)
    if info["obs_id"] != input_path.stem:
        raise ValueError(f"Observation ID does not match the path {input_path}")
    input_sha = hashlib.sha256(input_path.read_bytes()).hexdigest()
    destination = output / mode / input_path.stem
    destination.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        try:
            if not overwrite and (destination / f"{arm}.npz").is_file() and (destination / f"{arm}.json").is_file():
                continue
            if mode == "main":
                result = run_arm(op, y, arm, radius=info["radius"], max_cpu=max_cpu)
            else:
                previous = output / "main" / input_path.stem / f"{arm}.npz"
                metadata = previous.with_suffix(".json")
                if not previous.is_file() or not metadata.is_file():
                    continue
                if json.loads(metadata.read_text())["source_sha256"] != input_sha:
                    raise ValueError(f"Main baseline uses another online observation version {previous}")
                with np.load(previous, allow_pickle=False) as raw:
                    start = raw["selected_m"]
                result = run_dbim(
                    op, y, start=start, max_steps=3, max_cpu=max_cpu, radius=info["radius"],
                )
            saved = write_result(output, result, y, info, arm, max_cpu, mode, op, input_sha)
            rows.append((arm, saved["elapsed_cpu"], saved["selected_rel_res"], saved["stop"]))
        except Exception:
            _write_json(destination / f"{arm}.failure.json", dict(error=traceback.format_exc()))
            rows.append((arm, 0.0, 0.0, "error"))
    return rows


def _eligible(path, mode, output, arms, overwrite):
    case_id = path.stem
    if mode == "corrected" and (
        not case_id.endswith("__n25") or not any(f"__a{angle}__" in case_id for angle in (90, 180))
    ):
        return False
    run_dir = output / mode / case_id
    return overwrite or any(
        not (run_dir / f"{arm}.json").is_file() or not (run_dir / f"{arm}.npz").is_file()
        for arm in arms
    )


def _rotate(arms, case_id):
    if len(arms) == 1:
        return arms
    offset = sum(ord(character) for character in case_id) % len(arms)
    return arms[offset:] + arms[:offset]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mode", choices=("main", "corrected"), default="main")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-cpu", type=float)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--expect", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    arms = tuple(args.arms.split(","))
    if any(arm not in ARMS for arm in arms) or len(set(arms)) != len(arms):
        parser.error("arms must be distinct comma-separated method IDs")
    if args.workers < 1 or (args.max_cpu is not None and args.max_cpu <= 0):
        parser.error("workers and CPU budget must be positive")
    max_cpu = args.max_cpu if args.max_cpu is not None else (12.0 if args.mode == "main" else 4.0)

    pending = {}
    dispatched = set()
    failures = []
    finished = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            paths = sorted(
                path for path in args.input.glob("*.npz")
                if path.stem.split("__")[1] in PRIMARY_SIZES
                and (not args.case or any(term in path.stem for term in args.case))
            )
            for path in paths:
                if path in dispatched or not _eligible(path, args.mode, args.output, arms, args.overwrite):
                    continue
                future = pool.submit(
                    _one_case, path, args.output, _rotate(arms, path.stem),
                    args.mode, max_cpu, args.overwrite,
                )
                pending[future] = path
                dispatched.add(path)
            for future, path in list(pending.items()):
                if not future.done():
                    continue
                del pending[future]
                try:
                    rows = future.result()
                except Exception:
                    failures.append(path.stem)
                    print(path.stem, traceback.format_exc(), flush=True)
                else:
                    finished += 1
                    failures.extend(f"{path.stem}/{arm}" for arm, _, _, stop in rows if stop == "error")
                    summary = " ".join(f"{arm}={res:.4f}/{cpu:.2f}s/{stop}" for arm, cpu, res, stop in rows)
                    print(f"{finished:03} {path.stem} {summary}", flush=True)
            if not pending and (args.expect is None or len(paths) >= args.expect):
                break
            time.sleep(0.75)

    print(json.dumps(dict(finished_cases=finished, failures=failures, input_files=len(paths))), flush=True)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
