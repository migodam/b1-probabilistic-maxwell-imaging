"""Same-process, rotated XINAN Fresnel end-to-end timing."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter, process_time

import numpy as np

from baseline_eval import ARMS as OLD_ARMS, _run_case
from eval_inputs import SUPPLEMENT_BUNDLE, TAP_ROOT, describe_public, dump_json, load_public, observations
from infer_current import run_current_timed

NEW_ARMS = ("iclm_vl", "vl_som_net")
METHODS = OLD_ARMS + NEW_ARMS


def active_cuda():
    command = ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]
    result = subprocess.run(command, capture_output=True, check=False, text=True, errors="replace")
    if result.returncode != 0:
        return dict(status="not_available", rows=[])
    load = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                           "--format=csv,noheader"], capture_output=True, check=False, text=True, errors="replace")
    return dict(status="recorded", rows=result.stdout.strip().splitlines(),
                device_load=load.stdout.strip())


def run(args):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    started = perf_counter()
    torch.cuda.init()
    torch.cuda.synchronize(device)
    startup = perf_counter() - started
    desc = {row["obs_key"]: row for row in json.loads(args.manifest.read_text(encoding="utf-8"))["observations"]}
    ids = list(observations("fresnel"))
    prediction_files = args.output.parent / (args.output.stem + "_materials")
    prediction_files.mkdir(parents=True, exist_ok=True)
    print("timing device", torch.cuda.get_device_name(device), flush=True)
    prior = {}
    if args.resume:
        prior = json.loads(args.output.read_text(encoding="utf-8"))
    rows = prior.get("records", [])
    logs = prior.get("samples", [])
    seen = {(r["obs_key"], r["arm"], r["repeat"]) for r in rows}
    run_started = datetime.now(timezone.utc).isoformat()
    logs.append(dict(when="start", utc=run_started, active=active_cuda(), startup_s=startup))

    def publish():
        dump_json(args.output, dict(schema="track_c_fresnel_timing_v1", arm_order=METHODS,
                                    startup_s=startup, host=platform.node(), torch_version=torch.__version__,
                                    device=torch.cuda.get_device_name(device), environment=args.environment,
                                    records=rows, samples=logs))

    for repeat in range(args.repeats):
        # Avoid charging the same method for the first acquisition/graph of every visit.
        case_order = ids[repeat % len(ids):] + ids[:repeat % len(ids)]
        for case_index, key in enumerate(case_order):
            roll = (repeat + case_index) % len(METHODS)
            order = METHODS[roll:] + METHODS[:roll]
            for position, arm in enumerate(order):
                if (key, arm, repeat) in seen:
                    continue
                torch.cuda.synchronize(device)
                t0, c0 = perf_counter(), process_time()
                case = load_public(key, args.bundle)
                if desc[key] != describe_public(key, case):
                    raise ValueError(f"Frozen timing observation differs: {key}")
                load_s = perf_counter() - t0
                if arm in OLD_ARMS:
                    result = _run_case(case, arm, torch, device, True, args.old_weights)
                else:
                    policy = args.iclm_policy if arm == "iclm_vl" else args.som_policy
                    result = run_current_timed(case, arm, args.weights, device=device, policy=policy)
                torch.cuda.synchronize(device)
                seconds, cpu = perf_counter() - t0, process_time() - c0
                payload = prediction_files / f"{key}__{arm}__repeat_{repeat}.npz"
                temp = payload.with_suffix(".tmp.npz")
                np.savez_compressed(temp, material=result["material"])
                temp.replace(payload)
                row = dict(obs_key=key, arm=arm, repeat=repeat, position=position, order=order,
                           wall_s=seconds, CPU_s=cpu, input_wall_s=load_s, core_wall_s=result["wall_s"],
                           phi=result["phi"], train_res=result["train_res"], updates=result["updates"],
                           best_step=result["best_step"], gpu_peak_bytes=result.get("gpu_peak_bytes"),
                           device_interval_s=result.get("device_interval_s"),
                           counts=result.get("counts"), selected_endpoint=result.get("selected_endpoint"),
                           network_epoch=result.get("network_epoch"),
                           prediction=(Path(prediction_files.name) / payload.name).as_posix())
                rows.append(row)
                print(f"timed {repeat} {key} {arm} {seconds:.4g} s", flush=True)
            logs.append(dict(when=key, repeat=repeat, active=active_cuda()))
            publish()
    logs.append(dict(when="finish", utc=datetime.now(timezone.utc).isoformat(), active=active_cuda()))
    publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("PUBLIC_MANIFEST.json"))
    parser.add_argument("--bundle", type=Path, default=SUPPLEMENT_BUNDLE)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--old-weights", type=Path, default=TAP_ROOT / "weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--iclm-policy", choices=("direct", "scale"), default="direct")
    parser.add_argument("--som-policy", choices=("direct", "scale"), default="direct")
    parser.add_argument("--environment", choices=("quiet_at_launch", "paired_under_recorded_concurrent_load"),
                        default="quiet_at_launch")
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
