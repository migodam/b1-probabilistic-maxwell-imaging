"""Run archived long and old learned baselines on the sealed paired grids."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
import traceback

import torch

from baseline_eval import ARMS, _check_pair, _run_case, request_paths, save_prediction
from eval_inputs import TAP_ROOT, describe_public, dump_json
from grid_transfer import DEFAULT_DIRECTORY, GRID_IDS, load_grid_public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid-bundle", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--weights", type=Path, default=TAP_ROOT / "weights")
    parser.add_argument("--backend", choices=("torch_cpu", "cuda_graph"), required=True)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cuda = args.backend == "cuda_graph"
    device = torch.device("cuda" if cuda else "cpu")
    if cuda:
        torch.cuda.init()
        torch.cuda.synchronize(device)
    manifest = json.loads((args.grid_bundle / "MANIFEST.json").read_text(encoding="utf-8"))
    entries = {row["obs_key"]: row for row in manifest["observations"]}
    arms = ARMS if args.arm is None else (args.arm,)
    failures = 0
    for index, key in enumerate(GRID_IDS):
        order = arms[index % len(arms):] + arms[:index % len(arms)]
        for position, arm in enumerate(order):
            if all(p.is_file() for p in request_paths(args.out, key, arm, args.backend)):
                _check_pair(args.out, key, arm, args.backend, entries[key])
                continue
            t0, c0 = perf_counter(), process_time()
            try:
                case = load_grid_public(key, args.grid_bundle)
                if describe_public(key, case) != entries[key]:
                    raise ValueError("Incompatible paired grid input")
                input_seconds = perf_counter() - t0
                result = _run_case(case, arm, torch, device, cuda, args.weights)
                save_prediction(args.out, key, arm, args.backend, case, result,
                                dict(core_wall_s=result["wall_s"], wall_s=perf_counter() - t0,
                                     input_wall_s=input_seconds, CPU_s=process_time()-c0,
                                     order=list(order), order_position=position),
                                dict(per_stage=300, audit_stride=50, gamma=10., precision="fp32"))
                print(f"grid {key} {arm} {result['wall_s']:.4g}", flush=True)
            except Exception as error:
                failures += 1
                rp, _ = request_paths(args.out, key, arm, args.backend)
                base = args.out / "failures"
                attempt = len(list(base.glob(f"{rp.stem}*.json")))
                dump_json(base / f"{rp.stem}.attempt{attempt:03d}.json", dict(
                    error=str(error), traceback=traceback.format_exc(),
                    wall_s=perf_counter()-t0, CPU_s=process_time()-c0))
                print(f"FAILED {key} {arm} {error}", flush=True)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
