"""Isolate the high-frequency virtual-loss step using one already-paid warm material."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from fh_cie import InversionBand, Settings, numpy_tensor, sync
from large_data import _atomic_json, _atomic_npz, _json_ready, load_offline, load_online
from score_a import Heldout, score_material


def plot_materials(output, side, upper, materials):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyze_a import save_figure

    fig, axes = plt.subplots(1, len(materials), figsize=(10.8, 3.15), layout="constrained")
    for ax, (material, title) in zip(axes, materials, strict=True):
        view = ax.imshow(material.reshape(side, side), origin="lower", cmap="cividis", vmin=0., vmax=upper,
                         extent=(-.5, .5, -.5, .5), interpolation="nearest")
        ax.set(title=title, xticks=(-.5, 0, .5), yticks=(-.5, 0, .5))
        ax.tick_params(labelsize=8)
    fig.colorbar(view, ax=axes, shrink=.79, label=r"Material contrast $\chi$")
    save_figure(fig, output, "fixed_hop_materials")


def closed_arm(output, label, warm, contract, *, legacy_allowed):
    record = json.loads((output/(label+".json")).read_text(encoding="utf-8"))
    if (record.get("high_budget_s", contract["seconds"]) != contract["seconds"]
            or record.get("replay_contract", contract if legacy_allowed else None) != contract):
        raise ValueError("The sealed high-band replay uses a different observation or budget")
    with np.load(output/(label+".npz"), allow_pickle=False) as proof:
        if not np.array_equal(proof["warm"], warm):
            raise ValueError("The archived warm material does not match the replay request")
    return record


def execute(args):
    if not args.case_id.startswith("large_development_"):
        raise ValueError("This replay reads the independent, exposed development role")
    device = torch.device(args.device)
    with np.load(args.paid_warm, allow_pickle=False) as archive:
        warm = archive["material_after_hop"].copy()
    if not np.any(warm) and not getattr(args, "allow_air_warm", False):
        raise ValueError("The sealed warm material has no nonzero entry")
    settings = Settings(args.seconds, backend=args.backend, audit_rtol=getattr(args, "audit_rtol", 1.e-7))
    trace_auxiliary = getattr(args, "trace_auxiliary", False)
    contract = dict(case=args.case_id, side=args.side, device=str(device), backend=args.backend,
                    seconds=args.seconds, audit_rtol=settings.audit_rtol, trace_auxiliary=trace_auxiliary)
    online_only = getattr(args, "online_only", False)
    receipts = {}
    if getattr(args, "score_only", False):
        scan = load_online(args.data, args.case_id, args.side, include_low=False)
        for label in ("fh_cie", "fh_vl_cie"):
            receipts[label] = closed_arm(args.out, label, warm, contract, legacy_allowed=True)
        return score_closed(args, scan, warm, receipts, settings)
    for label, lossy in (("fh_cie", False), ("fh_vl_cie", True)):
        if online_only and (args.out/(label+".json")).is_file():
            receipts[label] = closed_arm(args.out, label, warm, contract, legacy_allowed=False)
            continue
        sync(device)
        started, cpu_started = perf_counter(), process_time()
        scan = load_online(args.data, args.case_id, args.side, include_low=False)
        high = InversionBand(scan, scan.high, device, settings, started, cpu_started)
        material = numpy_tensor(warm, device, torch.float32).clamp(high.lower, high.upper)
        deadline = started+args.seconds
        high.audit(torch.zeros_like(high.upper), "air", deadline)
        anchored = high.audit(material, "shared_paid_warm", deadline)
        if anchored is None:
            record = dict(qualified_warm=False, chosen=None, high_budget_s=args.seconds, replay_contract=contract, **high.export(),
                          wall_s=perf_counter()-started, CPU_s=process_time()-cpu_started)
            _atomic_npz(args.out/(label+".npz"), warm=warm, candidates=np.asarray(high.checkpoint_materials),
                        predicted=np.asarray(high.checkpoint_ports))
            record["wall_with_prediction_write_s"] = perf_counter()-started
            _atomic_json(args.out/(label+".json"), _json_ready(record))
            receipts[label] = record
            continue
        high.alternating(material, started+.77*args.seconds, lossy=lossy, warm=anchored,
                         trace_auxiliary=trace_auxiliary)
        raw = high.best.row if high.best else None
        high.polish(deadline)
        sync(device)
        final = high.best.row if high.best else None
        record = dict(qualified_warm=True, raw=raw, chosen=final, high_budget_s=args.seconds,
                      replay_contract=contract, **high.export(),
                      wall_s=perf_counter()-started, CPU_s=process_time()-cpu_started)
        args.out.mkdir(parents=True,exist_ok=True)
        arrays = dict(warm=warm, candidates=np.asarray(high.checkpoint_materials),
                      predicted=np.asarray(high.checkpoint_ports),
                      stage_exit_materials=np.asarray(high.unaudited_stage_materials))
        if trace_auxiliary:
            arrays["auxiliary_index"] = np.asarray([index for index, _ in high.auxiliary_port_checkpoints],
                                                   dtype=np.int64)
            arrays["auxiliary_ports"] = np.asarray([ports for _, ports in high.auxiliary_port_checkpoints])
        _atomic_npz(args.out/(label+".npz"), **arrays)
        record["wall_with_prediction_write_s"] = perf_counter()-started
        _atomic_json(args.out/(label+".json"), _json_ready(record))
        receipts[label] = record
    if online_only:
        return 0
    return score_closed(args, scan, warm, receipts, settings)


def score_closed(args, scan, warm, receipts, settings):
    # The warm material is identical and both high-band trajectories are closed before scoring.
    if len(receipts) != 2:
        return 1
    offline_started = perf_counter()
    device = torch.device(args.device)
    offline = load_offline(args.data, args.case_id, args.side)
    held = Heldout(scan, offline, device, args.backend)
    scores = {}
    warm_score = score_material(warm, offline.material)
    images = [(offline.material, "Pixel-averaged reference"),
              (warm, f"Shared low-frequency warm start\nL2 {warm_score['rel_l2']:.3f}   IoU {warm_score['iou']:.3f}")]
    heldout_ports = dict(tx_index=offline.high.heldout_index, rx_index=held.receiver_ids,
                         clean=held.clean, noisy=held.noisy)
    for arm, proof in receipts.items():
        with np.load(args.out/(arm+".npz"),allow_pickle=False) as data:
            maps = data["candidates"]
        output = {}
        for name in ("raw", "chosen"):
            selected = proof.get(name)
            if selected:
                m = maps[selected["array_index"]]
                prediction, audit = held.evaluate(m)
                if prediction is not None:
                    heldout_ports[f"{arm}_{name}"] = prediction
                output[name] = dict(train_res=selected["train_res"], phase=selected["phase"],
                                    **score_material(m,offline.material), holdout=audit)
        scores[arm] = output
        chosen = output.get("chosen")
        if chosen is None:
            print(f"REPLAY {arm} without a qualified selected material", flush=True)
            continue
        label = "FH-CIE" if arm == "fh_cie" else "FH-VL-CIE"
        images.append((maps[proof["chosen"]["array_index"]],
                       f"{label}\nL2 {chosen['rel_l2']:.3f}   IoU {chosen['iou']:.3f}"))
        print(f"REPLAY {arm} L2={output['chosen']['rel_l2']:.5f} "
              f"IoU={output['chosen']['iou']:.5f} "
              f"held={output['chosen']['holdout'].get('held_source_common_rx_clean')}", flush=True)
    offline_score_wall_s = perf_counter()-offline_started
    _atomic_npz(args.out/"heldout_ports.npz", **heldout_ports)
    plot_materials(args.out, args.side, settings.upper, images)
    _atomic_json(args.out/"paired_scores.json", _json_ready(dict(
        data_role="development", high_budget_s=args.seconds, shared_paid_warm=str(args.paid_warm),
        warm_counts="identical previously paid m; high-band replay clocks only",
        offline_score_wall_s=offline_score_wall_s, warm_material_metrics=warm_score, arms=scores)))
    return 0


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--paid-warm",type=Path,required=True)
    parser.add_argument("--case-id",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--side",type=int,required=True)
    parser.add_argument("--seconds",type=float,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--backend",default="scipy")
    parser.add_argument("--audit-rtol", type=float, default=1.e-7)
    parser.add_argument("--allow-air-warm", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--online-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    parser.add_argument("--trace-auxiliary", action=argparse.BooleanOptionalAction, default=True,
                        help="Within the common budget, archive CIE current ports at paid material checkpoints")
    args=parser.parse_args()
    torch.set_num_threads(1)
    raise SystemExit(execute(args))
