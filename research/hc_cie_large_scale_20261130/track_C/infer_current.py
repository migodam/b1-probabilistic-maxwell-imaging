"""Deploy frozen current-domain arms on public data and run original-physics audit."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
from time import perf_counter, process_time
import traceback

import numpy as np
import torch

from baseline_eval import request_paths, save_prediction, _check_pair
from eval_inputs import TAP_ROOT, SUPPLEMENT_BUNDLE, describe_public, dump_json, load_public
from campaign_inputs import _kernel
from gpu_solver import PhysicalSolveError
from physics_avl_cie import Budget, PhysicalContext
from vl_current import ARMS, CurrentNet, Problem, TRACE_FIELDS

ALPHA_L = .9


def tensor(value, *, device, dtype):
    return torch.as_tensor(np.array(value, copy=True), device=device, dtype=dtype)


def make_problem(case, device, counts=None):
    complex_dtype = torch.complex64

    def field(value):
        return tensor(value[None], device=device, dtype=complex_dtype)

    def real(value):
        return tensor(value, device=device, dtype=torch.float32)

    h, L = case.dx, case.roi_L
    damped_kernel = _kernel(case.centers, case.shape, case.radius, case.k0 + 1j * ALPHA_L / L)
    return Problem(field(case.B), field(case.S), field(case.Y),
                   tensor(case.mask[None], device=device, dtype=torch.bool),
                   field(case._kernel0), field(damped_kernel), case.shape,
                   real([case.k0 * h]), real([case.k0 * L]), real([case.lower]), real([case.upper]),
                   real(case.historical_start[None]), alpha_L=ALPHA_L, counts=counts)


def receipt(audit, where):
    return dict(step=where, qualified=True, phi=float(audit["objective"]),
                train_res=float(audit["relative_data_residual"]),
                max_state_relres=float(audit["solve"].max_relative_residual),
                audit_precision=audit["audit_precision"], state_iterations=audit["solve"].iterations,
                state_method=audit["solve"].method)


def load_model(weights, arm, device):
    if arm == "unrolled_physics":
        return CurrentNet(arm).to(device).eval(), None
    point = torch.load(weights / (arm + ".pt"), map_location=device, weights_only=True)
    if point["arm"] != arm:
        raise ValueError("Checkpoint and learning arm differ")
    model = CurrentNet(arm, point["width"]).to(device).eval()
    model.load_state_dict(point["weights"])
    return model, point["epoch"]


def refinement(context, material, original, rows):
    """One real contrast-scale tangent in original Maxwell, with actual objective check."""
    m = material.to(context.real_dtype)
    result = original["solve"]
    engine = context.exact if result.current.dtype == context.dtype else context._fp64_audit
    contrast = m.to(engine.B.real.dtype)[:, None]
    E = engine.B + engine.green.apply(result.current)
    solve = engine.solve(contrast[:, 0], rhs=contrast * E)
    if not solve.converged:
        rows.append(dict(step="scale_tangent", qualified=False, error="state derivative failed"))
        return m, original
    predicted = engine.ports.apply(solve.current)
    resid = original["pred"] - engine.ports.Y
    denom = torch.linalg.vector_norm(predicted).square().clamp_min(1e-14)
    change = -(predicted.conj() * resid).real.sum() / denom
    change = torch.clamp(change, min=-.45, max=.65)
    candidate = torch.clamp((1. + change) * m, context.case.lower, context.case.upper)
    try:
        checked = context.lossless_audit(candidate)
    except PhysicalSolveError as error:
        rows.append(dict(step="scale_trial", qualified=False, scale_change=float(change), error=str(error)))
        return m, original
    rows.append(dict(receipt(checked, "scale_trial"), scale_change=float(change)))
    if checked["objective"] < original["objective"]:
        return candidate, checked
    return m, original


@torch.no_grad()
def run_current_timed(case, arm, weights, *, device="cuda", policy="direct"):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        first = torch.cuda.Event(enable_timing=True)
        last = torch.cuda.Event(enable_timing=True)
        first.record()
    started, cpu = perf_counter(), process_time()
    counts = Counter()
    p = make_problem(case, device, counts)
    model, epoch = load_model(weights, arm, device)
    out = model(p, trace=True)
    raw = out["material"][0]
    current = out["current"][0]
    context = PhysicalContext(case, device=device, dtype=torch.complex64, budget=Budget(), counters=counts)
    context.exact.previous = current
    audits = []
    audited = None
    used = None
    for label, possible in (("network_terminal", raw), ("visible_Born_seed", out["material_history"][0][0]),
                            ("public_clipped_zero", p.start[0])):
        try:
            original = context.lossless_audit(possible)
        except PhysicalSolveError as error:
            audits.append(dict(step=label, qualified=False, error=str(error)))
            continue
        audits.append(receipt(original, label))
        used, audited = possible, original
        break
    if audited is None:
        raise RuntimeError("Every original-Maxwell forward root failed")
    selected_endpoint = audits[-1]["step"]
    if policy == "scale" and selected_endpoint == "network_terminal":
        used, chosen = refinement(context, used, audited, audits)
        if chosen is not audited:
            selected_endpoint = "scale_trial"
        audited = chosen

    def save(x):
        return x.detach().cpu().numpy()

    layers = torch.stack(out["history"], dim=0)[:, 0]
    inputs = dict(
        material=save(used), material_raw=save(raw),
        material_layers=save(torch.stack(out["material_history"], dim=0)[:, 0]),
        layer_trace=save(layers), current_aux=save(current),
        current_physical=save(audited["current"]), physical_prediction_train=save(audited["pred"]),
        visibility_rank=save(p.visibility.rank[0]), trace_fields=list(TRACE_FIELDS),
        selected_audit_qualified=True, phi=float(audited["objective"]),
        train_res=float(audited["relative_data_residual"]),
        network_epoch=epoch, parameters=sum(v.numel() for v in model.parameters()),
        updates=model.depth, best_step=model.depth if selected_endpoint in
        ("network_terminal", "scale_trial") else 0,
        selected_endpoint=selected_endpoint, policy=policy, audits=audits,
        device=str(device), dtype="complex64", counts=dict(counts),
        FFT_2D=sum(v for k, v in counts.items() if k.endswith("_2D_transforms")),
        LU=counts["LU"],
    )
    if device.type == "cuda":
        last.record()
        torch.cuda.synchronize(device)
    inputs.update(wall_s=perf_counter() - started, CPU_s=process_time() - cpu,
                  gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  device_interval_s=first.elapsed_time(last) / 1000 if device.type == "cuda" else None)
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=SUPPLEMENT_BUNDLE)
    parser.add_argument("--grid-bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--backend", choices=("torch_cpu", "cuda_graph"), required=True)
    parser.add_argument("--arms", default=",".join(ARMS), type=lambda x: tuple(x.split(",")))
    parser.add_argument("--ids", type=lambda s: tuple(s.split(",")))
    parser.add_argument("--policy", choices=("direct", "scale"), default="direct")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = {row["obs_key"]: row for row in manifest["observations"]}
    ids = args.ids or tuple(entries)
    if (not set(ids) <= entries.keys() or len(ids) != len(set(ids)) or not set(args.arms) <= set(ARMS)):
        parser.error("Expected selected observation IDs and current arm names")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if args.backend == "cuda_graph" else "cpu")
    before_device = perf_counter()
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.synchronize(device)
    startup_wall = perf_counter() - before_device
    complete, failures = 0, 0
    for index, key in enumerate(ids):
        roll = index % len(args.arms)
        seq = args.arms[roll:] + args.arms[:roll]
        for ordinal, arm in enumerate(seq):
            rp, pp = request_paths(args.out, key, arm, args.backend)
            if rp.is_file() and pp.is_file():
                existing, _ = _check_pair(args.out, key, arm, args.backend, entries[key])
                if existing.get("policy") != args.policy:
                    raise RuntimeError("Refusing to reuse a different endpoint policy")
                continue
            started, cpu = perf_counter(), process_time()
            try:
                if args.grid_bundle:
                    from grid_transfer import load_grid_public
                    case = load_grid_public(key, args.grid_bundle)
                else:
                    case = load_public(key, args.bundle)
                if entries[key] != describe_public(key, case):
                    raise ValueError("Inference input no longer matches public manifest")
                input_wall = perf_counter() - started
                result = run_current_timed(case, arm, args.weights, device=device, policy=args.policy)
                timing = dict(core_wall_s=result["wall_s"], core_CPU_s=result["CPU_s"],
                              input_wall_s=input_wall, wall_s=perf_counter() - started,
                              CPU_s=process_time() - cpu, startup_s_if_first=startup_wall if complete == 0 else 0.,
                              order=list(seq), order_position=ordinal)
                saved = save_prediction(args.out, key, arm, args.backend, case, result, timing, dict(
                    precision="fp32", execution="torch_eager", dispatcher_workers=1, host_platform=platform.platform(),
                    torch_version=torch.__version__,
                    host_processor=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
                ))
                complete += 1
                print(f"{key} {arm} epoch={saved['network_epoch']} phi={saved['phi']:.8g} "
                      f"wall={saved['wall_s']:.3f}s", flush=True)
            except Exception as error:
                failures += 1
                base = args.out / "failures"
                attempt = len(list(base.glob(f"{rp.stem}*.json")))
                dump_json(base / f"{rp.stem}.attempt{attempt:03d}.json", dict(
                    obs_key=key, arm=arm, backend=args.backend, error=str(error),
                    traceback=traceback.format_exc(), wall_s=perf_counter()-started, CPU_s=process_time()-cpu))
                print(f"FAILED {key} {arm} {error}", flush=True)
                if args.fail_fast:
                    raise
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
