"""Compare reconstruction after one measured, target-independent geometry setup."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time, time_ns

from backend_fit import (METHODS, SPLIT_RANKS, Clock, fit_case, load_3d_metadata,
                         load_backend_observation, prepare_current_geometry, receiver_split)
from backend_models import make_bands, source_modules
from rf_observation import DEFAULT_DIRECTORY, TE_CASES, VECTOR_CASES

import numpy as np
from threadpoolctl import threadpool_limits


OUT = DEFAULT_DIRECTORY.parent
FRONTS = ("native_five", "known_rf_matched")
CASES = tuple(case for pair in zip(TE_CASES, VECTOR_CASES, strict=True) for case in pair)


@dataclass
class GeometryGroup:
    representative: str
    rig: dict | None
    z: np.ndarray
    active: np.ndarray
    reserve: np.ndarray
    cases: list[str]
    bands: tuple = ()
    basis_bank: dict | None = None
    billing: dict | None = None

    def compatible(self, rig, z, active, reserve):
        return (self.rig == rig and np.array_equal(self.z, z) and np.array_equal(self.active, active)
                and np.array_equal(self.reserve, reserve))


def geometry_metadata(case, directory):
    """Read the three fitting-band empty geometries, without target waves."""
    source = directory / "legal" / f"{case}__R2.npz"
    with np.load(source, allow_pickle=False) as f:
        return f["z_background"], f["active_port_index"], f["reserve_load"]


def group_geometries(cases, directory):
    groups = []
    keys = {}
    for case in cases:
        rig = None if case in TE_CASES else load_3d_metadata(case)
        z, active, reserve = geometry_metadata(case, directory)
        group = next((g for g in groups if g.compatible(rig, z, active, reserve)), None)
        if group is None:
            group = GeometryGroup(case, rig, z, active, reserve, [])
            groups.append(group)
        group.cases.append(case)
        keys[case] = group
    return groups, keys


def counts(bands):
    answer = Counter()
    for band in bands:
        answer.update(band.interaction_counts)
    return answer


def prepare(group, methods, te_grid, pec_grid, session):
    start, cpu = perf_counter(), process_time()
    groups = make_bands(group.representative, group.z, te_grid, pec_grid, group.rig)
    group.bands = tuple(groups)
    group.basis_bank, group.billing = {}, {}
    shared = {"wall_s": perf_counter() - start, "cpu_s": process_time() - cpu}
    for index, band in enumerate(group.bands):
        if not np.array_equal(band.active, group.active):
            raise ValueError("Cached solver ports differ from the legal RF reference")
        reserved = np.flatnonzero(~np.isin(np.arange(len(band.z_background)), band.active))
        if len(reserved) and not np.allclose(band.hidden_series[np.ix_(reserved, reserved)],
                                            np.linalg.inv(group.reserve[index]), rtol=2e-14, atol=1e-15):
            raise ValueError("Cached hidden ports do not have the declared physical load")
    split, split_timing = (), {"wall_s": 0., "cpu_s": 0., "receiver_svds": 0}
    if set(methods) - {"dbim"}:
        start, cpu = perf_counter(), process_time()
        split = tuple(receiver_split(band.rx) for band in group.bands)
        split_timing = {"wall_s": perf_counter() - start, "cpu_s": process_time() - cpu,
                        "receiver_svds": len(split)}
    for method in methods:
        basis_key = "fft_tsom" if method == "shifted" else method
        if basis_key not in group.basis_bank:
            start, cpu, previous = perf_counter(), process_time(), counts(group.bands)
            if basis_key == "dbim":
                group.basis_bank[basis_key] = None
            else:
                group.basis_bank[basis_key] = tuple(prepare_current_geometry(band, basis_key, Clock(float("inf")), ref)
                                                     for band, ref in zip(group.bands, split, strict=True))
            report = {"wall_s": perf_counter() - start if basis_key != "dbim" else 0.,
                      "cpu_s": process_time() - cpu if basis_key != "dbim" else 0.,
                      "interaction_work": dict(counts(group.bands) - previous)}
            receiver = {"wall_s": 0., "cpu_s": 0., "receiver_svds": 0} if basis_key == "dbim" else split_timing
            group.billing[basis_key] = {"geometry_run": session, "rig": "TE" if group.rig is None else "3D",
                                        "representative": group.representative, "eligible_materials": len(group.cases),
                                        "common_rig": shared, "receiver": receiver, "basis": report,
                                        "shared_basis": basis_key, "phase_ranks": list(SPLIT_RANKS) if basis_key != "dbim" else []}


def verified_front(case, front, group, rf_dir):
    observation = load_backend_observation(case, "R2", front, rf_dir)
    if not group.compatible(group.rig, observation.z_background, observation.active_port_index, observation.reserve_load):
        raise ValueError(f"RF reference changed after geometry setup for {case}")
    return observation


def execute(args):
    schedule = [(case, front, method) for case, front, method in product(args.cases, args.fronts, args.methods)]
    remaining = set()
    for case, front, method in schedule:
        path = args.out / f"{case}__R2__{front}__full__{method}.json"
        if not path.exists():
            remaining.add(case)
            continue
        saved = json.loads(path.read_text())
        grid = args.te_grid if case in TE_CASES else args.pec_grid
        if (saved["budget_s"], saved["iteration_limit"], saved["grid"], saved.get("timing_protocol")) != (
                args.seconds, args.iterations, grid, "geometry_cached"):
            raise ValueError(f"Choose an output directory for the requested warm-fit settings: {path}")
        if not path.with_suffix(".npz").exists() and saved["status"] not in ("calibration failed", "no candidate"):
            remaining.add(case)
    if not remaining:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    session = time_ns()
    groups, locations = group_geometries(args.cases, args.rf_dir)
    prepared = []
    for group in groups:
        if any(case in remaining for case in group.cases):
            prepare(group, args.methods, args.te_grid, args.pec_grid, session)
            prepared.append(group)
    # Record the real one-time preparation before looking at any target waves.
    trace = {"mode": "Repeated scans on a fixed physical rig", "session": session,
             "budget_s": args.seconds, "iterations": args.iterations,
             "te_grid": args.te_grid, "pec_grid": args.pec_grid,
             "groups": [{"cases": g.cases, "billing": g.billing} for g in prepared]}
    file = args.out / f"geometry_setup_{session}.json"
    file.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n")
    for index, case in enumerate(args.cases):
        if case not in remaining:
            continue
        group = locations[case]
        shift = index % len(args.methods)
        methods = args.methods[shift:] + args.methods[:shift]
        for front in args.fronts:
            read_start = perf_counter()
            obs = verified_front(case, front, group, args.rf_dir)
            read_seconds = perf_counter() - read_start
            for method in methods:
                basis_key = "fft_tsom" if method == "shifted" else method
                billing = {**group.billing[basis_key], "observation_read_wall_s": read_seconds}
                result = fit_case(case, "R2", front, method, args.seconds, args.iterations, args.out,
                                  args.te_grid, args.pec_grid, prepared=obs, band_bank=group.bands,
                                  geometry=group.basis_bank[basis_key], timing=billing)
                print(case, front, method, result["stop"], result.get("training_rms_sigma"),
                      round(result["wall_s"], 2), flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--fronts", nargs="+", choices=FRONTS, default=FRONTS)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--seconds", type=float, default=20.)
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--te-grid", type=int, default=64)
    p.add_argument("--pec-grid", type=int, default=14)
    p.add_argument("--rf-dir", type=Path, default=DEFAULT_DIRECTORY)
    p.add_argument("--out", type=Path, default=OUT / "predictions_warm")
    args = p.parse_args()
    if args.seconds <= 0 or args.iterations <= 0:
        p.error("Use a positive wall budget and a positive iteration ceiling")
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot

    reserve_mac_memory_slot("Paper 1 geometry-cached comparison")
    with threadpool_limits(limits=1):
        execute(args)


if __name__ == "__main__":
    main()
