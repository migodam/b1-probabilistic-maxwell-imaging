"""Dispatch frozen Route B jobs on XINAN after the existing RTX campaigns."""
from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys
import tempfile
from time import sleep
from zipfile import ZIP_DEFLATED, ZipFile
import zlib

from routeb_gpu_remote import atomic_json, identifier, relative, utc


DISPATCH = Path(__file__).resolve().parent
HERE = DISPATCH.parent
ARTIFACTS = HERE.parent
PART2 = ARTIFACTS / "va_cie_tap_20261201/part2_large_scale_engine"
PART1 = PART2.parent / "part1_current_space"
TAP = ARTIFACTS / "hc_cie_tap_campaign_20261130"
CARVE = ARTIFACTS / "carve_isp_20261201/track2_cascade_carving_net"
ROUTE_A = ARTIFACTS / "pcie_fft_tsom_20261202"
PLAN = DISPATCH / "plan.freeze.json"
LEDGER = DISPATCH / "gpu_queue.jsonl"
SCHEMA = "route_b_gpu_v1"
REMOTE = PureWindowsPath(r"D:\AI\PDE_RESPONSE_TSOM_20261202")
REMOTE_SOURCE = DISPATCH / "routeb_gpu_remote.py"
LEASES = (ROUTE_A / "dispatch/pcie_only.lock", CARVE.parent / ".xinan_gpu_lease",
          PART2 / "dispatch/.xinan_gpu_lease")
ROUTE_A_LABELS = {"pilot_cuda", "pcie_6_96", "pcie_6_128", "pcie_8_128"}
CARVE_EVAL_GROUPS = ("fresnel", "fresh", "topology", "history", "austria")
PART2_WORKER = re.compile(r"(?:campaign|queue|followup_pressure|long_window|async|source_batch)_part2\.py(?:\s|$)")
SAFE_ARG = re.compile(r"[a-zA-Z0-9_.,:+/-]+\Z")
OFFLINE = re.compile(r"(?:^|[_.-])(?:offline|private|score\w*|scoring|groundtruth|truth|sealed|gt|holdout)(?:[_.-]|$)", re.I)
WARM_ARRAYS = {"material.npy", "original_current.npy", "prediction.npy",
               "candidate_materials.npy", "candidate_prediction.npy"}
ONLINE_FIELD = re.compile(r"f([0-9]+)_(Y|mask|tx_index|rx_index)\.npy\Z")

sys.path.insert(0, str(PART2 / "dispatch"))
from xinan_part2 import HOST, PYTHON, SSH, remote


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def note(phase, **values):
    with LEDGER.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(timestamp=utc(), phase=phase, **values), ensure_ascii=False) + "\n")


def local_workers():
    command = ["ps", "-axo", "pid=,args="]
    rows = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10).stdout.splitlines()
    workers = {"part2": [], "carve": [], "route_a": []}
    for row in rows:
        pid, argv = row.strip().split(maxsplit=1)
        executable = Path(argv.split(maxsplit=1)[0]).name.casefold()
        if not re.fullmatch(r"python[0-9.]*|caffeinate", executable):
            continue
        if PART2_WORKER.search(argv):
            workers["part2"].append(int(pid))
        if "track2_cascade_carving_net/dispatch/campaign.py" in argv or " -m dispatch.campaign --revision r02" in argv:
            workers["carve"].append(int(pid))
        if "pcie_fft_tsom_20261202/dispatch/xinan_queue.py" in argv and "--plan" in argv:
            workers["route_a"].append(int(pid))
    return workers


def incumbent_status():
    workers = local_workers()
    plan = read_json(ROUTE_A / "GPU_PLAN.json")
    route_a_jobs = plan["jobs"]
    labels = [identifier(job["label"]) for job in route_a_jobs]
    if len(set(labels)) != len(labels) or not ROUTE_A_LABELS.issubset(labels):
        raise ValueError("Route A frozen plan lacks expected jobs")
    route_a_pending = []
    for job in route_a_jobs:
        label = job["label"]
        receipt = ROUTE_A / "dispatch" / f"{label}_done.json"
        results = ROUTE_A / relative(job["result_path"])
        if not receipt.is_file() or not results.is_dir() or not any(results.rglob("*.npz")):
            route_a_pending.append(label)
        elif read_json(receipt) != {"completed": True, "label": label}:
            raise ValueError(f"Route A completion receipt is inconclusive for {label}")

    part2_log = PART2 / "dispatch/campaign_r07.log"
    part2_receipts = [PART2 / "results/development_restart_pressure/r08p16" / name for name in
                      ("cuda_p16.json", "cuda_8l_p12.json", "cuda_p16_8l_128_r192.json", "cuda_p16_8l_128_r256.json")]
    part2_closed = ("ALL_PLANNED_GPU_PANELS_AND_OFFLINE_ANALYSIS_COMPLETE" in part2_log.read_text(encoding="utf-8")
                    and all(path.is_file() and path.stat().st_size for path in part2_receipts))

    carve_log = CARVE / "dispatch/campaign_r02.log"
    carve_returns = [CARVE / "dispatch" / f"r02_run_{group}_return.zip" for group in CARVE_EVAL_GROUPS]
    carve_closed = ("ALL FIVE CUDA GROUPS RETURNED" in carve_log.read_text(encoding="utf-8")
                    and all(path.is_file() and path.stat().st_size for path in carve_returns))
    missing_leases = [path.name for path in LEASES if not path.is_file()]
    return dict(ready=not (route_a_pending or workers["route_a"] or not part2_closed or workers["part2"]
                           or not carve_closed or missing_leases), route_a_pending=route_a_pending,
                part2_closed=part2_closed, carve_cuda_closed=carve_closed, workers=workers,
                missing_leases=missing_leases, route_a_revision=plan["revision"])


def remote_python(operation, *args, timeout=45, capture=False, check=True):
    # Compress the source to fit Windows cmd's command length and avoid shell quoting of Python code.
    encoded = base64.b64encode(zlib.compress(REMOTE_SOURCE.read_bytes(), level=9)).decode("ascii")
    loader = f"import base64,zlib;exec(zlib.decompress(base64.b64decode('{encoded}')))"
    cmd = subprocess.list2cmdline([PYTHON, "-B", "-u", "-c", loader, operation, *args])
    return remote(cmd, timeout=timeout, capture_output=capture, check=check)


def device_status():
    status = json.loads(remote_python("status", capture=True).stdout)
    if type(status.get("ready")) is not bool:
        raise ValueError("GPU status missing a definite occupancy decision")
    return status


def explain(error):
    if isinstance(error, subprocess.CalledProcessError):
        return f"{Path(error.cmd[0]).name} exited {error.returncode}"
    if isinstance(error, subprocess.TimeoutExpired):
        return f"{Path(error.cmd[0]).name} timed out after {error.timeout}s"
    return str(error)


def safe(check):
    try:
        return check()
    except (KeyError, OSError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        return dict(ready=False, failure=explain(error))


def exclusive_leases(stack):
    for path in LEASES:
        # Incumbent paths must already exist. This runner cannot create or rewrite a prior lease.
        handle = stack.enter_context(path.open("rb"))
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def verify_arrays(path, kind):
    with ZipFile(path) as archive:
        members = archive.namelist()
    names = set(members)
    if len(members) != len(names):
        raise ValueError(f"Duplicate array name in {path}")
    if kind == "warm_prefix":
        if names != WARM_ARRAYS:
            raise ValueError(f"Unexpected array in the paid warm prefix {path}")
        return
    groups = {}
    for member in names - {"metadata.npy"}:
        match = ONLINE_FIELD.fullmatch(member)
        if not match:
            raise ValueError(f"Non-fit array in {path}: {member}")
        groups.setdefault(match[1], set()).add(match[2])
    if ("metadata.npy" not in names or not groups
            or any(group != {"Y", "mask", "tx_index", "rx_index"} for group in groups.values())):
        raise ValueError(f"Incomplete online observations in {path}")


def no_offline(path):
    if any(OFFLINE.search(part) for part in PurePosixPath(path).parts):
        raise ValueError(f"Offline material cannot be staged: {path}")


def input_file(entry):
    source_path, member = relative(entry["source"]), relative(entry["destination"])
    source = ARTIFACTS / source_path
    if source.resolve() != source or not source.is_file():
        raise ValueError(f"Expected an existing, unlinked input file: {source}")
    no_offline(source_path)
    no_offline(member)
    kind = entry["kind"]
    if kind == "online_observation":
        if source.parent != PART2 / "dataset_multiband/online" or source.suffix != ".npz":
            raise ValueError("Only the registered Part 2 fit-only observation folder is allowed")
        verify_arrays(source, kind)
    elif kind == "warm_prefix":
        allowed = {PART2 / "results/inverse_r07/shared_1lambda/prefix", PART2 / "results/inverse_dev_dense_r07/prefix"}
        if source.parent not in allowed or source.suffix not in {".npz", ".json"}:
            raise ValueError("Only the registered paid 1λ warm prefixes are allowed")
        if source.suffix == ".npz":
            verify_arrays(source, kind)
        else:
            receipt = read_json(source)
            if receipt["observation"] != source.stem or not isinstance(receipt["selected_index"], int):
                raise ValueError(f"Invalid warm-prefix receipt: {source}")
    elif kind in {"code", "settings"}:
        project_roots = (HERE, ROUTE_A, PART1, PART2, TAP)
        suffix = ".py" if kind == "code" else ".json"
        if source.suffix != suffix or not any(source.is_relative_to(root) for root in project_roots):
            raise ValueError(f"Unexpected {kind} source: {source}")
        if kind == "settings":
            read_json(source)
    else:
        raise ValueError(f"Unknown staged input kind: {kind!r}")
    if PurePosixPath(member).suffix != source.suffix:
        raise ValueError(f"Staged input suffix does not match its source: {member}")
    return member, source


def job_cases(job):
    argv = job["argv"]
    if argv.count("--case") != 1:
        raise ValueError(f'A narrowed job requires one --case selection: {job["label"]}')
    cases = []
    for arg in argv[argv.index("--case") + 1:]:
        if arg.startswith("-"):
            break
        cases.append(arg)
    if not cases or len(cases) != len(set(cases)):
        raise ValueError(f'Invalid narrowed observation selection: {job["label"]}')
    return cases


def frozen_contract():
    plan = read_json(PLAN)
    if plan["schema"] != SCHEMA:
        raise ValueError("Unrecognized frozen plan schema")
    revision = identifier(plan["revision"])
    layer2 = read_json(HERE / relative(plan["layer2_receipt"]))
    decision = layer2["decision"]
    if decision not in {"pass", "narrowed"} or layer2["revision"] != revision:
        raise ValueError("An affirmative Layer 2 applicability receipt for this revision is required")
    members = {"run_spec.json"}
    files = {}
    online = []
    warm = []
    for entry in plan["files"]:
        name, source = input_file(entry)
        if name.casefold() in members:
            raise ValueError(f"Duplicate capsule destination {name}")
        members.add(name.casefold())
        files[name] = source
        if entry["kind"] == "online_observation":
            online.append(source.stem)
        elif entry["kind"] == "warm_prefix":
            warm.append((source.stem, source.suffix))
    if (not online or len(online) != len(set(online)) or len(warm) != 2 * len(online)
            or set(warm) != {(key, suffix) for key in online for suffix in (".json", ".npz")}):
        raise ValueError("Each online observation must have its matching paid warm NPZ and receipt")
    jobs = []
    labels = set()
    for job in plan["jobs"]:
        label, argv = identifier(job["label"]), job["argv"]
        if label in labels:
            raise ValueError(f"Duplicate Route B job {label}")
        if not isinstance(argv, list) or len(argv) < 2 or argv[0] not in files or not argv[0].endswith(".py"):
            raise ValueError(f"Job {label} must invoke a staged Python entry point")
        if argv.count("{output}") != 1:
            raise ValueError(f"Job {label} must have one task-owned output destination")
        for arg in argv[1:]:
            if not isinstance(arg, str) or (arg != "{output}" and (not SAFE_ARG.fullmatch(arg)
                    or arg.startswith("/") or ".." in arg or re.search(r"[a-zA-Z]:/", arg))):
                raise ValueError(f"Unsafe argument to {label}: {arg!r}")
        outputs = [relative(value) for value in job["expected_outputs"]]
        if not outputs or len(set(name.casefold() for name in outputs)) != len(outputs):
            raise ValueError(f"Job {label} requires distinct expected outputs")
        if "execution_complete.json" in {name.casefold() for name in outputs}:
            raise ValueError("Execution receipt is generated by the dispatcher")
        labels.add(label)
        jobs.append(dict(label=label, argv=argv, expected_outputs=outputs))
    if not labels:
        raise ValueError("No GPU work in frozen plan")
    if decision == "narrowed":
        selected = {case for job in jobs for case in job_cases(job)}
        if (set(layer2["permitted_jobs"]) != labels or set(layer2["gpu_observations"]) != selected
                or set(online) != selected):
            raise ValueError("GPU jobs and staged observations must match the narrowed Layer 2 scope")
    return dict(schema=SCHEMA, revision=revision, layer2_decision=decision, jobs=jobs), files


def save_capsule(spec, files):
    folder = DISPATCH / "capsules" / spec["revision"]
    folder.mkdir(parents=True, exist_ok=True)
    capsule = folder / "capsule.zip"
    source = json.dumps(spec, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
    if capsule.is_file():
        with ZipFile(capsule) as archive:
            if set(archive.namelist()) == {"RUN_SPEC.json", *files} and archive.read("RUN_SPEC.json") == source:
                if all(archive.read(name) == path.read_bytes() for name, path in files.items()):
                    return capsule
        raise ValueError("Existing capsule freezes different files or jobs. Use a new revision for changes.")
    partial = capsule.with_suffix(".partial.zip")
    with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=2) as archive:
        archive.writestr("RUN_SPEC.json", source)
        for name, path in sorted(files.items()):
            archive.write(path, name)
    partial.replace(capsule)
    return capsule


def ready_device(phase):
    incumbent = safe(incumbent_status)
    if not incumbent["ready"]:
        return dict(ready=False, incumbent=incumbent)
    device = safe(device_status)
    return dict(ready=device["ready"], incumbent=incumbent, device=device, phase=phase)


def copy(source, destination):
    subprocess.run(["scp", *SSH, str(source), str(destination)], check=True, timeout=600)


def stage(revision, capsule):
    remote_python("allocate", revision)
    target = REMOTE / revision / "capsule.upload.zip"
    copy(capsule, f"{HOST}:{target.as_posix()}")
    remote_python("install", revision, timeout=300)
    note("staged", revision=revision, bytes=capsule.stat().st_size)


def run_queued(spec, job, capsule):
    revision, label = spec["revision"], job["label"]
    idle, staged, last, failures = 0, False, None, 0
    while True:
        observation = ready_device("waiting")
        if observation != last:
            note("waiting", job=label, status=observation)
            print("ROUTE_B_GPU_WAIT", label, json.dumps(observation), flush=True)
            last = observation
        idle = idle + 1 if observation["ready"] else 0
        if idle < 2:
            sleep(5 if idle else 30)
            continue
        with ExitStack() as stack:
            try:
                exclusive_leases(stack)
            except (BlockingIOError, FileNotFoundError) as error:
                note("incumbent_lease_unavailable", job=label, failure=str(error))
            else:
                if ready_device("leases_held")["ready"]:
                    try:
                        if not staged:
                            stage(revision, capsule)
                            staged = True
                        final = ready_device("prelaunch")
                        note("prelaunch", job=label, status=final)
                        if final["ready"]:
                            result = remote_python("run", revision, label, timeout=None, check=False)
                            if result.returncode == 0:
                                note("remote_complete", job=label)
                                return
                            if result.returncode not in {75, 255}:
                                raise RuntimeError(f"Route B job {label} exited {result.returncode}")
                            if result.returncode == 255:
                                raise subprocess.CalledProcessError(result.returncode, result.args)
                            note("windows_lease_or_guard_busy", job=label)
                    except (OSError, subprocess.SubprocessError) as error:
                        failures += 1
                        note("transport_error", job=label, attempt=failures, failure=explain(error))
                        if failures == 3:
                            raise
        idle = 0
        sleep(20)


def validate_return(output, revision, job):
    receipt = read_json(output / "EXECUTION_COMPLETE.json")
    if receipt["revision"] != revision or receipt["job"] != job or receipt["returncode"] != 0:
        raise ValueError("Returned execution receipt differs from the frozen job")
    for name in job["expected_outputs"]:
        file = output / name
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"Returned output missing or empty: {name}")


def fetch(revision, job, folder):
    name = job["label"]
    destination = folder / name
    target = REMOTE / revision / f"{name}.zip"
    remote_python("archive", revision, name, timeout=900)
    with tempfile.TemporaryDirectory(dir=folder) as work:
        partial = Path(work) / f"{name}.zip"
        copy(f"{HOST}:{target.as_posix()}", partial)
        extracted = Path(work) / "extract"
        with ZipFile(partial) as archive:
            names = [relative(member) for member in archive.namelist()]
            if len(set(name.casefold() for name in names)) != len(names):
                raise ValueError("Conflicting files in returned archive")
            archive.extractall(extracted)
        validate_return(extracted, revision, job)
        partial.replace(folder / f"{name}.zip")
        extracted.rename(destination)
    note("received", job=name, location=str(destination))


def campaign(spec, capsule):
    revision = spec["revision"]
    folder = DISPATCH / "returned" / revision
    folder.mkdir(parents=True, exist_ok=True)
    for job in spec["jobs"]:
        destination = folder / job["label"]
        if destination.is_dir():
            validate_return(destination, revision, job)
            continue
        run_queued(spec, job, capsule)
        for attempt in range(1, 4):
            try:
                fetch(revision, job, folder)
            except (OSError, subprocess.SubprocessError) as error:
                if destination.is_dir():
                    validate_return(destination, revision, job)
                    break
                note("return_error", job=job["label"], attempt=attempt, failure=explain(error))
                if attempt == 3:
                    raise
                sleep(30)
            else:
                break
    atomic_json(folder / "CAMPAIGN_COMPLETE.json", dict(revision=revision, finished=utc(),
                                                         jobs=[job["label"] for job in spec["jobs"]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("probe", "validate", "prepare", "run"))
    args = parser.parse_args()
    if args.operation == "probe":
        incumbent, device = safe(incumbent_status), safe(device_status)
        print(json.dumps(dict(ready=incumbent["ready"] and device["ready"], incumbent=incumbent, device=device), indent=2))
        return
    if not PLAN.is_file():
        parser.error(f"Frozen Route B plan is absent: {PLAN}")
    spec, files = frozen_contract()
    if args.operation == "validate":
        print(json.dumps(dict(spec, input_files=len(files)), indent=2))
        return
    with (DISPATCH / "routeb_only.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        capsule = save_capsule(spec, files)
        if args.operation == "prepare":
            print(capsule)
            return
        campaign(spec, capsule)


if __name__ == "__main__":
    main()
