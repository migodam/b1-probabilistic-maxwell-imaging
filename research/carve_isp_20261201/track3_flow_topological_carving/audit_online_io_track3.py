"""Monitor actual Python open calls during one isolated Track 3 online replay."""
from __future__ import annotations

import argparse
from concurrent.futures import Future
from functools import partial
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter, process_time


def path_matches(path, roots):
    return any(path == root or path.is_relative_to(root) for root in roots)


def monitor(online, outputs, additional_inputs):
    observed = []
    errors = []
    permitted = (*online, *outputs, *additional_inputs)
    physical_extensions = {".npz", ".npy", ".pt", ".pth", ".mat", ".h5", ".hdf5", ".zip"}
    private_parts = {"offline", "offline_local", "sealed", "truth", "private", "ground_truth",
                     "reference_bundle"}
    runtime_archive = f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    runtime_paths = {Path(entry).resolve() for entry in sys.path if Path(entry).name == runtime_archive}

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        raw, _, flags = args
        path = Path(os.fsdecode(raw)).resolve()
        is_write = flags & os.O_ACCMODE != os.O_RDONLY
        if not is_write and path in runtime_paths:
            return
        path_parts = path.parts[2:] if path.parts[:2] == ("/", "private") else path.parts
        is_private = bool(private_parts.intersection(path_parts))
        if not is_private and path.suffix.lower() not in physical_extensions:
            return
        record = dict(path=str(path), access="write" if is_write else "read")
        observed.append(record)
        if is_private or not path_matches(path, outputs if is_write else permitted):
            errors.append(record)
            raise PermissionError(f"Online replay attempted unexpected {record['access']} of {path}")

    return hook, observed, errors


class _ObservedWorker:
    """Run the same worker in this process so Python's hook observes its reads."""

    def __init__(self, max_workers, initializer, initargs=()):
        if max_workers != 1:
            raise ValueError("The observed worker is a one-process replay")
        self.initializer = initializer
        self.initargs = initargs

    def __enter__(self):
        self.initializer(*self.initargs)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def submit(self, task, job):
        future = Future()
        try:
            future.set_result(task(job))
        except Exception as error:
            future.set_exception(error)
        return future


def main():
    handler = argparse.ArgumentParser(description=__doc__)
    handler.add_argument("--online", action="append", type=Path, required=True)
    handler.add_argument("--output-root", action="append", type=Path, required=True)
    handler.add_argument("--additional-input", action="append", type=Path, default=[])
    handler.add_argument("--observed-worker", action="store_true")
    handler.add_argument("--fresh-online", type=Path, help="Use a diagnostic public fresh bundle")
    handler.add_argument("--receipt", type=Path, required=True)
    handler.add_argument("runner", type=Path)
    handler.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = handler.parse_args()
    hook, observed, errors = monitor(
        [p.resolve() for p in args.online], [p.resolve() for p in args.output_root],
        [p.resolve() for p in args.additional_input],
    )
    wall, cpu = perf_counter(), process_time()
    sys.addaudithook(hook)
    exit_code = 0
    invocation_error = None
    try:
        sys.argv = [str(args.runner), *args.runner_args]
        sys.path.insert(0, str(args.runner.resolve().parent))
        if args.observed_worker:
            import concurrent.futures

            concurrent.futures.ProcessPoolExecutor = _ObservedWorker
        if args.fresh_online is not None:
            import inputs_track3

            context = inputs_track3.InputContext(fresh_online=args.fresh_online)
            inputs_track3.load_online = partial(inputs_track3.load_online, context=context)
        runpy.run_path(str(args.runner), run_name="__main__")
    except SystemExit as completion:
        exit_code = completion.code or 0
    except Exception as error:
        invocation_error = f"{type(error).__name__}: {error}"
        exit_code = 1
    summary = dict(status="PASS" if exit_code == 0 and not errors else "FAIL",
                   monitored_event="Python open", same_process_worker=args.observed_worker,
                   output_roots=[str(p.resolve()) for p in args.output_root],
                   physical_open_calls=list({(row["path"], row["access"]): row for row in observed}.values()),
                   run_exit_code=exit_code, run_error=invocation_error, denied=errors,
                   cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
