"""Fit the three lightweight arms from legal observations and then seal query predictions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from shell_contract import (ARTIFACTS, FIT, FRESH, HELD, HISTORICAL,
                            atomic_json, atomic_npz, group_geometry, read_packet)
from chart_front import ChartConfig, embed, layout, predict, rechart, seed
from enriched import shape_bounds
from nonspherical_inverse import fit, legal_block
from radial_seed import radial_candidates
from born_shell import fit_born, predict_born

ARMS = ("trace_dual", "trace_conformal", "born_continuous")
TRACE_LIMIT = 500


def clipped_chart_fit(blocks, cfg, initial, sigma, limit):
    size = 4 * cfg.trace_degree * (cfg.trace_degree + 2) * (1 + cfg.shell)
    if size > TRACE_LIMIT:
        raise ValueError(f"Trace size {size} exceeds the local matrix limit")
    x, receipt = fit(blocks, cfg, initial, sigma, max_nfev=limit, reuse=True, interval=shape_bounds(cfg))
    return x, {**receipt, "state_unknowns": size}


def topology_fit(blocks, sigma):
    start = perf_counter()
    trials = []
    for shell in (False, True):
        (radial_cost, radial), radial_calls = radial_candidates(blocks, shell, 1.14 + .02j)
        cfg = ChartConfig(outer_degree=3, thickness_degree=int(shell), shell=shell, trace_degree=4)
        x0 = seed(cfg, radial[:6], fraction=radial[6] if shell else .78, cavity=(1.14, .02))
        x, receipt = clipped_chart_fit(blocks, cfg, x0, sigma, 17)
        bic = receipt["objective"] + len(x) * np.log(2 * receipt["fit_complex"])
        trials.append((bic, x, cfg, dict(receipt, BIC=float(bic), radial_calls=radial_calls,
                                         radial_cost=float(radial_cost))))
    selected = min(trials, key=lambda item: item[0])
    return selected[1], selected[2], [row[3] for row in trials], perf_counter() - start


def conformal(x, cfg):
    if not cfg.shell:
        return x, cfg
    structure = layout(cfg)
    return np.r_[x[:structure.wall0 + 1], x[structure.cavity]], replace(cfg, thickness_degree=0)


def trace_arm(blocks, x0, cfg0, sigma, free, common_seconds):
    start = perf_counter()
    if not free:
        x0, cfg0 = conformal(x0, cfg0)
    cfg = replace(cfg0, outer_degree=4, thickness_degree=2 if cfg0.shell and free else 0, trace_degree=5)
    x, coarse = clipped_chart_fit(blocks, cfg, embed(x0, cfg0, cfg), sigma, 24)
    fine_cfg = replace(cfg, outer_degree=5, thickness_degree=4 if cfg.shell and free else 0,
                       trace_degree=6 if cfg.shell else 8)
    fine_x, fine = clipped_chart_fit(blocks, fine_cfg, embed(x, cfg, fine_cfg), sigma, 35)
    stages = [coarse, fine]
    if free and cfg.shell and fine["fit_sigma"] > 1.10:
        proposal = replace(fine_cfg, wall="logratio")
        warm, note = rechart(fine_x, fine_cfg, proposal)
        candidate, receipt = clipped_chart_fit(blocks, proposal, warm, sigma, 20)
        accepted = receipt["objective"] < fine["objective"]
        stages.append(dict(receipt, accepted=accepted, rechart=note))
        if accepted:
            fine_x, fine_cfg, fine = candidate, proposal, receipt
    arm_seconds = perf_counter() - start
    counters = {key: sum(stage[key] for stage in stages)
                for key in ("trace_factorizations", "trace_rhs", "trace_tangent_rhs")}
    return dict(x=fine_x.tolist(), cfg=asdict(fine_cfg), fit_sigma=fine["fit_sigma"],
                fit_seconds=arm_seconds + common_seconds, arm_seconds=arm_seconds,
                stages=stages, **counters)


def seal_fit(root, identity):
    dest = root / "candidates" / identity
    legal = read_packet(root / "online" / f"{identity}.npz")
    sigma = float(legal["sigma"])
    blocks = [legal_block(legal, name) for name in FIT]
    trace_arms = ARMS[:2]
    missing = [arm for arm in trace_arms if not (dest / f"{arm}.json").exists()]
    if missing:
        checkpoint = dest / "topology_init.json"
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            x0, cfg0 = np.asarray(saved["x"]), ChartConfig(**saved["cfg"])
            topology, common_seconds = saved["trials"], saved["seconds"]
        else:
            x0, cfg0, topology, common_seconds = topology_fit(blocks, sigma)
            atomic_json(checkpoint, dict(x=x0.tolist(), cfg=asdict(cfg0), trials=topology,
                                         seconds=common_seconds))
        for arm in missing:
            row = trace_arm(blocks, x0, cfg0, sigma, arm == "trace_dual", common_seconds)
            atomic_json(dest / f"{arm}.json", dict(id=identity, arm=arm, blocks=FIT, **row))
            print(identity, arm, row["fit_sigma"], row["fit_seconds"], flush=True)
    arm = "born_continuous"
    if not (dest / f"{arm}.json").exists():
        x, cfg, receipt = fit_born(blocks, sigma)
        atomic_json(dest / f"{arm}.json", dict(id=identity, arm=arm, blocks=FIT, x=x.tolist(), cfg=asdict(cfg),
                                               fit_sigma=receipt["fit_sigma"],
                                               fit_seconds=receipt["wall_seconds"], stages=[receipt]))
        print(identity, arm, receipt["fit_sigma"], receipt["wall_seconds"], flush=True)


def seal_predict(root, identity):
    path = root / "candidates" / identity
    if not all((path / f"{arm}.json").exists() for arm in ARMS):
        raise FileNotFoundError(f"All materials must be sealed before query readout for {identity}")
    observed = read_packet(root / "online" / f"{identity}.npz")
    query = read_packet(root / "query" / f"{identity}.npz", "query")
    requests = [group_geometry(packet, group) for packet, groups in ((observed, FIT), (query, HELD))
                for group in groups]
    for arm in ARMS:
        out = root / "predictions" / identity / f"{arm}.npz"
        if out.exists():
            continue
        candidate = json.loads((path / f"{arm}.json").read_text())
        start = perf_counter()
        x, cfg = np.asarray(candidate["x"]), ChartConfig(**candidate["cfg"])
        waves = predict_born(x, cfg, requests) if arm == "born_continuous" else [
            predict(x, fr, directions, cfg, jac=False)[0] for fr, directions in requests]
        elapsed = perf_counter() - start
        atomic_npz(out, identity=identity, arm=arm, readout_seconds=elapsed,
                   **{name: wave for name, wave in zip((*FIT, *HELD), waves, strict=True)})


def run(task):
    phase, root, ident = task
    with threadpool_limits(limits=1):
        if phase in ("fit", "both"):
            seal_fit(root, ident)
        if phase in ("predict", "both"):
            seal_predict(root, ident)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "predict", "both"))
    parser.add_argument("--root", type=Path, default=ARTIFACTS)
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2))
    parser.add_argument("--ids", nargs="+", choices=(*FRESH, *HISTORICAL))
    args = parser.parse_args()
    ids = args.ids or [p.stem for p in sorted((args.root / "online").glob("*.npz"))]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(run, [(args.phase, args.root, ident) for ident in ids]))


if __name__ == "__main__":
    main()
