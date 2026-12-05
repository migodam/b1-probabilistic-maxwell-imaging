"""Submit one bounded replay through the existing XINAN scheduling lease."""
from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path, PureWindowsPath
import subprocess
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / ".artifacts" / HERE.name
REMOTE = PureWindowsPath(r"D:\AI\PORT_MAXWELL_INVERSION_BENCH_20261206")


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", type=int, default=240)
    args = parser.parse_args()
    package = ROOT / ".artifacts"
    link = load("part2_ssh", package / "part2_tap_ready_20261202/dispatch/xinan.py")
    queue = load("carve_lease", package / "carve_isp_20261201/track2_cascade_carving_net/dispatch/xinan.py")
    job = RUN / "tm_loaded_matrices.npz"
    replay = RUN / "tm_load_replay_rtx.json"
    launch = RUN / "rtx_queue_status.json"
    staged = False
    started = monotonic()
    try:
        link._powershell(f"New-Item -ItemType Directory -Force {link._ps(str(REMOTE))} | Out-Null")
        link._put(HERE / "replay_loads.py", REMOTE / "replay_loads.py")
        link._put(job, REMOTE / "tm_loaded_matrices.npz")
        staged = True
        for _ in range(2 + args.wait // 10):
            status = queue.status()
            if status["ready"]:
                try:
                    with queue.lease(RUN / "rtx_lease.jsonl", "port_maxwell_loaded_replay", wait=False):
                        python = link._ps(link.PYTHON)
                        script = (
                            f"Set-Location -LiteralPath {link._ps(str(REMOTE))}; "
                            f"& {python} -u replay_loads.py compare --input tm_loaded_matrices.npz "
                            "--output tm_load_replay_rtx.json --cuda --guard-seconds 8 --repeats 5; exit $LASTEXITCODE"
                        )
                        link._powershell(script)
                        link._get(REMOTE / "tm_load_replay_rtx.json", replay)
                    result = json.loads(replay.read_text())
                    if result.get("competing_compute_at_finish"):
                        raise RuntimeError("Unrelated compute became visible in the timed window.")
                    launch.write_text(json.dumps({"status": "completed", "wait_seconds": monotonic()-started}, indent=2))
                    print("RTX replay completed.", flush=True)
                    return
                except RuntimeError as failure:
                    print(f"Lease unavailable: {failure}", flush=True)
            elif monotonic() - started < 12:
                print("Existing RTX process owns the slot; waiting through the shared lease.", flush=True)
            if monotonic() - started >= args.wait:
                break
            sleep(10)
        launch.write_text(json.dumps({
            "status": "no_approved_window", "staged": staged, "wait_seconds": monotonic()-started,
            "last_ready": status.get("ready"), "last_utilization_pct": status.get("utilization"),
            "competing": len(status.get("competing", {})),
        }, indent=2))
    except (OSError, subprocess.SubprocessError, ValueError) as failure:
        launch.write_text(json.dumps({"status": type(failure).__name__, "staged": staged,
                                      "wait_seconds": monotonic()-started}, indent=2))
        raise


if __name__ == "__main__":
    main()
