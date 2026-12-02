"""Windows-side staging, occupancy guard and atomic completion for Route B."""
from __future__ import annotations

import argparse
import csv
import filecmp
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(r"D:\AI\PDE_RESPONSE_TSOM_20261202")
CUDA_LIBRARY = r"D:\AI\HC_CIE_LARGE_SCALE_20261130\track_A\deps\nvidia\cu12\bin"
DESKTOP = {"chatgpt.exe", "steam.exe", "dwm.exe"}
PROTECTED = (
    "carve_isp_20261201", "track2_cascade_carving_net", "dispatch.train_remote",
    "src.train --data-root train_islands", "src.evaluate --online evaluation_assets/online",
    "va_cie_tap_20261201", "pcie_fft_tsom_20261202", "pcie_multiband.py",
    "reconstruct_part2.py", "pde_response_tsom_20261202",
)
IDENTIFIER = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
PATH = re.compile(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*\Z")
WINDOWS_RESERVED = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)", re.I)
POWERSHELL = (
    "$ErrorActionPreference = 'Stop'; "
    "$OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); "
    "$rows = @(Get-CimInstance Win32_Process -Filter "
    "\"Name='python.exe' OR Name='pythonw.exe'\" | Select-Object ProcessId,CommandLine); "
    "ConvertTo-Json -InputObject $rows -Compress"
)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def identifier(value):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError(f"Invalid revision or label: {value!r}")
    return value


def relative(value):
    if not isinstance(value, str) or not PATH.fullmatch(value):
        raise ValueError(f"Invalid package path: {value!r}")
    if any(part.rstrip(".") != part or part.startswith(".") or WINDOWS_RESERVED.match(part)
           for part in value.split("/")):
        raise ValueError(f"Invalid package path: {value!r}")
    return value


def query(args):
    result = subprocess.run(args, check=True, capture_output=True, encoding="utf-8", timeout=12)
    if result.stderr.strip():
        raise RuntimeError(f"Unexpected device query diagnostic: {result.stderr.strip()}")
    return result.stdout


def probe():
    protected = []
    no_command_line = []
    processes = json.loads(query(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", POWERSHELL]))
    if not isinstance(processes, list):
        raise RuntimeError("Cannot verify Windows research process list")
    for item in processes:
        pid, command = int(item["ProcessId"]), item["CommandLine"]
        if pid == os.getpid():
            continue
        if command is None or not isinstance(command, str) or not command.strip():
            no_command_line.append(pid)
        elif any(pattern in command.casefold() for pattern in PROTECTED):
            protected.append(pid)

    apps = query(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"])
    active = {}
    for row in csv.reader(apps.splitlines(), skipinitialspace=True):
        if not row or row == ["No running processes found"]:
            continue
        if len(row) != 2 or not row[0].strip().isdigit():
            raise RuntimeError("Cannot verify compute process identity")
        pid, process = int(row[0]), re.split(r"[\\/]", row[1].strip())[-1].casefold()
        if not re.fullmatch(r"[a-z0-9_. -]+\.exe", process):
            raise RuntimeError("Cannot verify a compute process name")
        if process not in DESKTOP:
            active[pid] = process

    gpu = list(csv.reader(query(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                                 "--format=csv,noheader,nounits"]).splitlines(), skipinitialspace=True))
    if len(gpu) != 1 or len(gpu[0]) != 4 or "RTX 4060" not in gpu[0][0]:
        raise RuntimeError("Cannot verify a single RTX 4060")
    name, *numbers = gpu[0]
    utilization, used, capacity = map(int, numbers)
    if not 0 <= utilization <= 100 or not 0 <= used <= capacity or capacity < 8000:
        raise ValueError("Unexpected RTX occupancy values")
    return dict(ready=not (active or protected or no_command_line) and utilization <= 12,
                gpu=name, utilization=utilization, memory_mib=used, total_mib=capacity,
                processes=active, protected=protected, unverified=no_command_line)


def atomic_json(path, value):
    temp = path.with_suffix(".partial.json")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def install(revision):
    incoming = revision / "capsule.upload.zip"
    frozen = revision / "capsule.zip"
    installed = revision / "input"
    if frozen.is_file():
        if not filecmp.cmp(incoming, frozen, shallow=False):
            raise ValueError("A different input capsule already owns this revision")
        incoming.unlink()
    else:
        incoming.replace(frozen)
    if installed.is_dir():
        return
    with tempfile.TemporaryDirectory(dir=revision) as temporary, ZipFile(frozen) as archive:
        names = [relative(name) for name in archive.namelist()]
        if len(set(name.casefold() for name in names)) != len(names):
            raise ValueError("Conflicting capsule members")
        if "RUN_SPEC.json" not in names:
            raise ValueError("Capsule is missing its frozen execution contract")
        payload = Path(temporary) / "input"
        archive.extractall(payload)
        payload.rename(installed)


def job_from_spec(revision, label):
    path = revision / "input/RUN_SPEC.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec["schema"] != "route_b_gpu_v1" or spec["revision"] != revision.name:
        raise ValueError("Remote execution contract differs from the revision")
    return next(job for job in spec["jobs"] if identifier(job["label"]) == label)


def check_outputs(output, job):
    for member in job["expected_outputs"]:
        file = output / relative(member)
        if not file.is_file() or file.is_symlink() or not file.stat().st_size:
            raise RuntimeError(f"Expected output missing or empty: {member}")


def run(revision, label):
    import msvcrt

    job = job_from_spec(revision, label)
    output = revision / "runs" / label
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "EXECUTION_COMPLETE.json"
    with (revision / "run.lock").open("a+b") as lease:
        lease.seek(0)
        try:
            msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print("ROUTE_B_REMOTE_LEASE_HELD", flush=True)
            return 75
        if receipt.is_file():
            recorded = json.loads(receipt.read_text(encoding="utf-8"))
            if recorded["job"] != job or recorded["revision"] != revision.name or recorded["returncode"] != 0:
                raise ValueError("Existing completion receipt differs from the frozen execution contract")
            check_outputs(output, job)
            return 0
        workdir = revision / "input"
        script = workdir / relative(job["argv"][0])
        if not script.is_file() or script.suffix != ".py":
            raise ValueError("Runner must be a file in the frozen input package")
        argv = [str(output) if token == "{output}" else token for token in job["argv"][1:]]
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8",
                   TRACK_A_CUDSS=CUDA_LIBRARY,
                   VA_PART1_PARENT=str(workdir / "vendor/part2/inherited/tap"))
        try:
            observation = probe()
        except (KeyError, OSError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            observation = dict(ready=False, failure=type(error).__name__)
        print(json.dumps(dict(phase="windows_prelaunch", timestamp=utc(), **observation)), flush=True)
        if not observation["ready"]:
            return 75
        started = utc()
        start = perf_counter()
        process = subprocess.run([sys.executable, "-B", "-u", str(script), *argv], cwd=workdir, env=env)
        record = dict(revision=revision.name, job=job, returncode=process.returncode,
                      started=started, finished=utc(), wall_seconds=perf_counter() - start, device=observation)
        if process.returncode:
            attempts = output / "failed_attempts"
            attempts.mkdir(exist_ok=True)
            number = len(list(attempts.glob("attempt_*.json"))) + 1
            atomic_json(attempts / f"attempt_{number:03d}.json", record)
            print("ROUTE_B_RUNNER_EXIT", process.returncode, flush=True)
            return 76
        check_outputs(output, job)
        atomic_json(receipt, record)
    return 0


def archive(revision, label):
    job = job_from_spec(revision, label)
    output = revision / "runs" / label
    if not (output / "EXECUTION_COMPLETE.json").is_file():
        raise RuntimeError("Cannot return a run before its completion receipt")
    check_outputs(output, job)
    destination = revision / f"{label}.zip"
    partial = destination.with_suffix(".partial.zip")
    with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=2) as result:
        for source in sorted(output.rglob("*")):
            if source.is_symlink():
                raise ValueError(f"Unexpected linked result file: {source}")
            if source.is_file():
                result.write(source, relative(source.relative_to(output).as_posix()))
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("status", "allocate", "install", "run", "archive"))
    parser.add_argument("revision", nargs="?")
    parser.add_argument("label", nargs="?")
    args = parser.parse_args()
    if args.operation == "status":
        print(json.dumps(probe()), flush=True)
        return 0
    revision = ROOT / identifier(args.revision)
    if args.operation == "allocate":
        revision.mkdir(parents=True, exist_ok=True)
    elif args.operation == "install":
        install(revision)
    elif args.operation == "run":
        return run(revision, identifier(args.label))
    else:
        archive(revision, identifier(args.label))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
