"""Wait for existing XINAN owners, then run one explicitly configured DIR2 validation.

The default invocation checks local receipts only. The queue stages only
synthetic operator code after the external priority and device gates pass.
The remote runner uses the existing Part2 Torch/cuDSS environment without
modifying it. The foreground invocation remains available for a pre-staged test.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path, PureWindowsPath
import re
import subprocess
from time import sleep
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
PCIE = HERE.parents[1] / "pcie_fft_tsom_20261202"
PCIE_DISPATCH = PCIE / "dispatch"
DIR2_REMOTE = PureWindowsPath(r"D:\AI\DIR2_MULTIFREQ_DEBYE_WEAK_CORE")
VALIDATION_RECORD = HERE / "gpu_validation_attempt.json"
CLEAN_SAMPLES = 3
SYNTHETIC_PAYLOAD = ('gpu_validation.py','gpu_compact_audit.py','nine_point.py','inherited_axial.py',
                     'nine_point_audit.py','fine_forward.py')
RETURN_STATUS = HERE/'GPU_REMOTE_STATUS.json'
CUDA_OUTPUT = HERE/'GPU_CUDA_AUDIT.json'


def priority_state():
    """Read P-CIE's active plan and validate each completed return receipt."""
    try:
        plan = json.loads((PCIE / "GPU_PLAN.json").read_text(encoding="utf-8"))
        if plan["mac_closure_completed"] is not True or not plan["jobs"]:
            raise ValueError("P-CIE active plan is incomplete")
        labels = [job["label"] for job in plan["jobs"]]
        if len(set(labels)) != len(labels) or any(
            not isinstance(label, str) or re.fullmatch(r"[a-z0-9_]+", label) is None
            for label in labels
        ):
            raise ValueError("Invalid P-CIE route labels")
        pending = []
        for label in labels:
            try:
                receipt = PCIE_DISPATCH / f"{label}_done.json"
                data = json.loads(receipt.read_text(encoding="utf-8"))
                done = data.get("completed") is True and data.get("label") == label
            except (OSError, ValueError, AttributeError):
                done = False
            if not done:
                pending.append(label)
        return {"priority_released": not pending, "pending_pcie_labels": pending}
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {"priority_released": False, "priority_failure": str(error)}


def load_pcie():
    """Reuse the authoritative read-only probe and exact shared lease helper."""
    spec = spec_from_file_location("dir2_existing_pcie_queue", PCIE_DISPATCH / "xinan_queue.py")
    queue = module_from_spec(spec)
    spec.loader.exec_module(queue)
    return queue


def _clean(queue):
    try:
        sample = queue.probe()
        return (sample["ready"] is True and not sample["processes"] and not sample["protected"]
                and 0 <= sample["utilization"] <= 5
                and 0 <= sample["memory_mib"] <= 0.1*sample["total_mib"]
                and sample["total_mib"] > 0)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError):
        return False


def _hold_priority_and_shared_leases(stack, queue):
    # Match P-CIE ordering: acquire its existing queue lock first, then the
    # two existing safety leases. Never create files in another task's tree.
    pcie_lock = stack.enter_context((PCIE_DISPATCH / "pcie_only.lock").open("rb"))
    fcntl.flock(pcie_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    paths = (queue.CARVE.parent / ".xinan_gpu_lease",
             queue.PART2 / "dispatch/.xinan_gpu_lease")
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Existing shared GPU safety leases are unavailable")
    queue.lock_idle(stack)
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Shared GPU safety leases disappeared")


def validation_command(python, script):
    """Build one literal Windows command for an explicit test-only script."""
    def windows_file(value, suffix):
        candidate = PureWindowsPath(value)
        if (not candidate.is_absolute() or candidate.suffix.lower() != suffix
                or ".." in candidate.parts
                or re.fullmatch(r"[A-Za-z]:[\\A-Za-z0-9_ .-]+", value) is None):
            raise ValueError(f"Use an absolute literal Windows {suffix} path")
        return candidate

    exe = windows_file(python, ".exe")
    script = windows_file(script, ".py")
    if not script.is_relative_to(DIR2_REMOTE) or script.name != "gpu_validation.py":
        raise ValueError(f"Expected gpu_validation.py under {DIR2_REMOTE}")
    return subprocess.list2cmdline([str(exe), "-u", "-B", str(script)])


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _queue_python(queue, *args):
    return subprocess.list2cmdline([queue.PYTHON,'-u','-B',*args])


def stage_synthetic_validation(queue):
    archive=HERE/'gpu_synthetic_validation_payload.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as bundle:
        for name in SYNTHETIC_PAYLOAD:
            bundle.write(HERE/name,name)
    target = str(DIR2_REMOTE)
    zip_remote=DIR2_REMOTE/archive.name
    mkdir=f'from pathlib import Path; Path({target!r}).mkdir(parents=True, exist_ok=True)'
    queue.remote(_queue_python(queue,'-c',mkdir),check=True,timeout=45)
    queue.upload(archive,zip_remote)
    extract=f'from zipfile import ZipFile; ZipFile({str(zip_remote)!r}).extractall({target!r})'
    queue.remote(_queue_python(queue,'-c',extract),check=True,timeout=45)


def retrieve_status(queue, remote_ok):
    try:
        queue.pull(DIR2_REMOTE/RETURN_STATUS.name,RETURN_STATUS)
    except (OSError, subprocess.CalledProcessError):
        if remote_ok:
            raise
    if remote_ok:
        queue.pull(DIR2_REMOTE/CUDA_OUTPUT.name,CUDA_OUTPUT)


def _run_once(queue, command, fetch=False):
    # A lost SSH connection can leave the remote process alive. The persistent
    # receipt blocks all automatic retries, including after a local restart.
    base = {"started_at": _utc(), "state": "starting", "command": command}
    with VALIDATION_RECORD.open("x", encoding="utf-8") as f:
        f.write(json.dumps(base)+"\n")
    try:
        if fetch:
            result = queue.remote(command, check=False)
            retrieve_status(queue, result.returncode == 0)
            if result.returncode:
                raise RuntimeError(f'Validation exited {result.returncode}; see GPU_REMOTE_STATUS.json if returned')
            report = json.loads(CUDA_OUTPUT.read_text())
            if len(report['rows']) != 10:
                raise RuntimeError('Returned CUDA result has missing grid/frequency rows')
        else:
            queue.remote(command, check=True)
        final = {**base, "completed_at": _utc(), "state": "completed"}
    except BaseException as error:
        final = {**base, "ended_at": _utc(), "state": "unknown_or_failed",
                 "failure": repr(error)}
        raise
    finally:
        temp = VALIDATION_RECORD.with_suffix(".tmp")
        temp.write_text(json.dumps(final, indent=2)+"\n", encoding="utf-8")
        temp.replace(VALIDATION_RECORD)


def wait_and_execute(command, stage=False):
    queue = load_pcie()
    consecutive = 0
    prior_state = None
    while not VALIDATION_RECORD.exists():
        state = priority_state()
        if state != prior_state:
            print(json.dumps(state), flush=True)
            prior_state = state
        if not state["priority_released"] or not _clean(queue):
            consecutive = 0
            sleep(30)
            continue
        consecutive += 1
        if consecutive < CLEAN_SAMPLES:
            sleep(10)
            continue
        with ExitStack() as stack:
            try:
                _hold_priority_and_shared_leases(stack, queue)
            except (BlockingIOError, FileNotFoundError):
                pass
            else:
                if priority_state()["priority_released"] and _clean(queue):
                    if stage:
                        try:
                            stage_synthetic_validation(queue)
                        except (OSError, subprocess.SubprocessError) as error:
                            failed={'state':'stage_failed_before_cuda','ended_at':_utc(),'failure':str(error)}
                            (HERE/'GPU_STAGE_FAILURE.json').write_text(json.dumps(failed,indent=2)+'\n')
                            raise
                        if not _clean(queue):
                            consecutive=0
                            continue
                        command=validation_command(queue.PYTHON,str(DIR2_REMOTE/'gpu_validation.py'))
                        _run_once(queue, command, fetch=True)
                    else:
                        _run_once(queue, command)
                    return
        consecutive = 0
        sleep(30)
    raise RuntimeError(f"Existing validation attempt blocks any duplicate: {VALIDATION_RECORD}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true",
                   help="wait, acquire both shared safety leases, then run the configured test")
    p.add_argument("--queue", action="store_true",
                   help="wait without connecting while priority is pending; stage only open synthetic payload after clear")
    p.add_argument("--remote-python")
    p.add_argument("--remote-script")
    args = p.parse_args()
    if args.queue:
        if args.execute or args.remote_python or args.remote_script:
            p.error("--queue uses the frozen Part2 Python and synthetic DIR2 payload")
        own_lock = HERE/'gpu_dir2_waiter.lock'
        with own_lock.open('ab') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            wait_and_execute(None, stage=True)
        return
    if not args.execute:
        if args.remote_python or args.remote_script:
            p.error("remote paths require --execute")
        print(json.dumps({**priority_state(), "gpu_probed": False,
                          "existing_attempt": VALIDATION_RECORD.exists()}))
        return
    if not args.remote_python or not args.remote_script:
        p.error("--execute requires both --remote-python and --remote-script")
    try:
        command = validation_command(args.remote_python, args.remote_script)
    except ValueError as error:
        p.error(str(error))
    wait_and_execute(command)


if __name__ == "__main__":
    main()
