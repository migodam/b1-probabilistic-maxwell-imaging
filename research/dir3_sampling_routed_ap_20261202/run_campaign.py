"""Run sealed training-only arms on Mac CPU, one serial pair block per worker."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter, process_time
import traceback

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from data import DATA, load_online, path_safe_id
from physics_contract import VolumeGreen


HERE = Path(__file__).resolve().parent
ARMS = ("soft_cie", "hard_cie", "nie", "som", "dbim", "air_pr_reset", "init_pr_reset",
        "init_no_ap", "air_ap", "init_ap")
FACTORIAL = ("air_pr_reset", "init_pr_reset", "air_ap", "init_ap")
SCHEMA = 1


def atomic_record(path, payload):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        tmp = Path(stream.name)
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def atomic_arrays(path, arrays):
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def serializable(value, arrays, path):
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return serializable(value.item(), arrays, path)
        if value.dtype.hasobject:
            return serializable(value.tolist(), arrays, path)
        arrays[path] = value
        return {"array": path}
    if isinstance(value, np.generic):
        return serializable(value.item(), arrays, path)
    if is_dataclass(value):
        value = {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): serializable(item, arrays, f"{path}__{key}") for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(item, arrays, f"{path}__{index:03d}") for index, item in enumerate(value)]
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    pathlike = getattr(value, "__fspath__", None)
    if pathlike is not None:
        return os.fspath(value)
    raise TypeError(f"No encoding for {type(value).__name__} at {path}")


def nonempty_training(arrays):
    mask = arrays["mask"]
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    index = np.ix_(rows, cols)
    return rows, cols, arrays["Y"][index], mask[index]


def observation(arrays):
    from engine import TrainingObservation

    rows, cols, y, mask = nonempty_training(arrays)
    green = VolumeGreen(arrays["kernel0"], arrays["shape"])
    delta = float(arrays["delta"])
    obs = TrainingObservation(
        S=arrays["S"][rows], E=arrays["B"][:, cols], Y=y, mask=mask,
        green=green.apply, green_adjoint=green.adjoint, shape=green.shape,
        bounds=(float(arrays["lower"]), float(arrays["upper"])), loss=float(arrays["loss"]),
        noise_radius=delta if np.isfinite(delta) else None,
    )
    return rows, cols, obs


def guarded_worker(data_root):
    """Make accidental opens of local scoring packs fail on the online side."""
    inaccessible = os.fspath((Path(data_root).resolve() / "offline"))

    def block_scoring_tape(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            name = os.path.abspath(os.fsdecode(args[0]))
            if name == inaccessible or name.startswith(inaccessible + os.sep):
                raise PermissionError("Scoring data are unavailable to online tasks")

    sys.addaudithook(block_scoring_tape)


def run_case(case_id, arms, budget, data_root, result_root, retry_errors, seed):
    from engine import EngineSettings, run_arm

    case_id = path_safe_id(case_id)
    directory = Path(result_root) / case_id
    directory.mkdir(parents=True, exist_ok=True)
    block_seed = hashlib.blake2s(f"{seed}:{case_id}".encode(), digest_size=8).digest()
    order = list(arms)
    random.Random(int.from_bytes(block_seed, byteorder="big")).shuffle(order)
    statuses = {}
    ordered_paths = [(arm, directory / f"{arm}.json", directory / f"{arm}.npz") for arm in order]
    if all(receipt.is_file() and (not retry_errors or prediction.is_file())
           for _, receipt, prediction in ordered_paths):
        all_match = True
        for arm, receipt, prediction in ordered_paths:
            prior = json.loads(receipt.read_text())
            expected = prediction.is_file() if prior["status"] == "sealed" else not retry_errors
            all_match &= prior["schema"] == SCHEMA and prior["budget_s"] == budget and expected
            statuses[arm] = prior["status"]
        if all_match:
            return case_id, statuses

    read_start, read_cpu = perf_counter(), process_time()
    arrays = load_online(case_id, Path(data_root))
    read_wall_s, read_cpu_s = perf_counter() - read_start, process_time() - read_cpu
    settings = EngineSettings()
    for arm, receipt, prediction in ordered_paths:
        if receipt.is_file():
            prev = json.loads(receipt.read_text())
            if prev["schema"] != SCHEMA or prev["budget_s"] != budget:
                raise ValueError(f"Changing an existing paid contract requires a new output folder: {receipt}")
            if (prev["status"] == "sealed" and prediction.is_file()) or not retry_errors:
                statuses[arm] = prev["status"]
                continue

        record = {"schema": SCHEMA, "observation_id": case_id, "arm": arm, "budget_s": budget,
                  "pid": os.getpid(), "order": order.index(arm), "input_wall_s": read_wall_s,
                  "input_cpu_s": read_cpu_s, "status": "solver_exception"}
        wall, cpu = perf_counter(), process_time()
        try:
            rows, cols, obs = observation(arrays)
            record["geometry_wall_s"] = perf_counter() - wall
            result = run_arm(obs, arm, budget_seconds=budget, settings=settings, started_at=wall)
            record["actual_wall_s"], record["actual_cpu_s"] = perf_counter() - wall, process_time() - cpu
            sealed_arrays = {"training_row_indices": rows, "training_col_indices": cols}
            record["result"] = serializable(result, sealed_arrays, "result")
            atomic_arrays(prediction, sealed_arrays)
            record["status"] = "sealed"
        except Exception as error:
            record["actual_wall_s"], record["actual_cpu_s"] = perf_counter() - wall, process_time() - cpu
            record["error"] = f"{type(error).__name__}: {error}"
            record["traceback"] = traceback.format_exc()
        atomic_record(receipt, record)
        statuses[arm] = record["status"]
    return case_id, statuses


def cases_from_manifest(path):
    if path.suffix == ".json":
        content = json.loads(path.read_text())
        if isinstance(content, dict):
            content = content["observations"] if "observations" in content else content["cases"]
        return list(content)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def case_id_of(row):
    return row["observation_id"] if "observation_id" in row else row["id"]


def is_measured(row):
    return str(row["measured"]).casefold() in {"true", "1"}


def selected_cases(registry, ids, subset):
    if ids and subset:
        raise ValueError("Use either explicit IDs or a frozen subset")
    if subset == "closed_shell":
        return [row for row in registry if row["group"] == "tm_bound"]
    if subset == "fresnel_native":
        return [row for row in registry if row["condition"] == "native_sources_new_receiver_fold"]
    if subset == "route_control":
        return [row for row in registry if row["condition"] == "native_sources_new_receiver_fold"
                or (not is_measured(row) and row.get("aperture_deg") == 180)]
    return [row for row in registry if not ids or case_id_of(row) in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest.json")
    parser.add_argument("--out", type=Path, default=HERE / "results/main")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--subset", choices=("route_control", "closed_shell", "fresnel_native"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--synthetic-seconds", type=float, default=6.0)
    parser.add_argument("--measured-seconds", type=float, default=18.0)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    arms = args.arms.split(",")
    selected = set(args.ids or ())
    registry = cases_from_manifest(args.manifest)
    cases = [(case_id_of(row), args.measured_seconds if is_measured(row) else args.synthetic_seconds)
             for row in selected_cases(registry, selected, args.subset)]
    if len(cases) == 0 or (selected and selected != {case for case, _ in cases}):
        raise ValueError("No matching cases or an unregistered requested case")
    if len({case for case, _ in cases}) != len(cases) or len(set(arms)) != len(arms):
        raise ValueError("Duplicate experiment identifiers")
    # A stable mix of array families keeps the paid arms in the same host load regime.
    random.Random(args.seed + 1).shuffle(cases)
    start = perf_counter()
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=guarded_worker,
                             initargs=(args.data_root,)) as pool:
        futures = {pool.submit(run_case, identifier, arms, budget, args.data_root, args.out,
                               args.retry_errors, args.seed): identifier for identifier, budget in cases}
        for count, future in enumerate(as_completed(futures), start=1):
            try:
                identifier, status = future.result()
                failed = [arm for arm, state in status.items() if state != "sealed"]
                errors += len(failed)
                print(f"{count:3d}/{len(cases)} {identifier} {len(status)-len(failed)}/{len(status)}"
                      f" sealed, errors={','.join(failed) or '-'} wall={perf_counter()-start:.1f}s", flush=True)
            except Exception as error:
                errors += len(arms)
                print(f"{count:3d}/{len(cases)} {futures[future]} BLOCK FAILED {error!r}", flush=True)
    print(f"Completed {len(cases)} blocks with {errors} arm exceptions; wall={perf_counter()-start:.1f}s", flush=True)
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
