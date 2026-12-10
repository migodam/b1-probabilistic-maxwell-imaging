"""Continue physical PEC poles to all ports matched in the archived circuit."""

import argparse
from dataclasses import replace
from itertools import product
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "port_maxwell_highq_parasitic_20261209"
sys.path.insert(0, str(ARCHIVE))

import geometry as g
from geometry_scan import certified_loaded_pole, intrinsic_pole
from threadpoolctl import threadpool_limits


Q_VALUES = (15, 30, 50, 80, 120, 150, 250)
FREQUENCY_GHZ = 3.0


def bare_modes(geometry):
    poles = [
        (tuple(mode), *intrinsic_pole(geometry, mode))
        for mode in product(range(5), repeat=3)
        if sum(value > 0 for value in mode) >= 2
    ]
    return sorted(poles, key=lambda row: abs(row[1][0] - 1))


def examine(geometry, count, density):
    setting = replace(geometry, modal_feed_density=density)
    unperturbed = bare_modes(setting)
    modes = [
        mode for mode, pole, _ in unperturbed
        if sum(value > 0 for value in mode) == 2
        and sum(abs(other[0] - pole[0]) < 1e-9 for _, other, _ in unperturbed) == 1
    ][:count]
    tracked = [certified_loaded_pole(setting, mode) for mode in modes]
    close = sorted(
        row["exact_matched_ports_loaded_pole"] for row in tracked
        if row["exact_matched_ports_loaded_pole"] is not None
    )
    central = [pole for pole in close if abs(pole[0] - 1) <= 0.10]
    spacing = None
    overlap = None
    if len(central) >= 2:
        spacing = (central[-1][0] - central[0][0]) / (len(central) - 1)
        if spacing > 1e-6:
            mean_linewidth = sum(-2 * pole[1] for pole in central) / len(central)
            overlap = mean_linewidth / spacing
    return {
        "name": geometry.name,
        "lengths": geometry.lengths,
        "conductivity_normalized": geometry.conductivity,
        "reference_intrinsic_q": geometry.epsilon_real / geometry.conductivity,
        "foster_element_q": geometry.matching_q if geometry.match_secondary else None,
        "terminal_modal_density": density,
        "nominal_terminal_modal_density": geometry.modal_feed_density,
        "tuner_modal_density": geometry.tuner_modal_density,
        "nearest_bare": [
            {"mode": mode, "f_GHz": pole[0] * FREQUENCY_GHZ,
             "linewidth_GHz": -2 * pole[1] * FREQUENCY_GHZ,
             "multiplicity": 1 if 0 in mode else 2, "q": q}
            for mode, pole, q in bare_modes(setting)[:8]
        ],
        "tracked": tracked,
        "in_window_matched_poles": len(central),
        "tracked_spacing_GHz": spacing * FREQUENCY_GHZ if spacing else None,
        "tracked_linewidth_over_spacing": overlap,
    }


def write_output(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "frequency_units": "loaded and continued pole pairs are normalized by 3.00 GHz",
        "termination": "all physical ports matched; no switch code and no target",
        "window": "0.90 <= Re(f/3 GHz) <= 1.10 for the tracked linewidth/spacing statistic",
        "limit": "tracks selected singly polarized, nondegenerate bare modes",
        "geometry": entries,
    }, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, action="append", default=[])
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--q-sweep", action="store_true")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--density", type=int, default=65)
    parser.add_argument("--modes", type=int, default=3)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not (args.baseline or args.q_sweep or args.geometry or args.selection):
        parser.error("choose --baseline, --q-sweep, --selection, or --geometry")
    baseline = g.Geometry(**g.selection_parameters(json.loads(
        (ARCHIVE / "config_closed_modal_dual.json").read_text()
    )))
    jobs = [(baseline, args.modes)] if args.baseline else []
    if args.q_sweep:
        jobs.extend((replace(
            baseline, name=f"legacy_closed_q{q}", conductivity=baseline.epsilon_real / q
        ), 1) for q in Q_VALUES)
    configurations = [json.loads(path.read_text()) for path in args.geometry]
    if args.selection:
        selected = json.loads(args.selection.read_text())
        configurations += [item["geometry"] for item in selected["candidates"]]
    for config in configurations:
        candidate = g.Geometry(**g.selection_parameters(config))
        if candidate.boundary == "closed":
            jobs.append((candidate, args.modes))
    results = []
    with threadpool_limits(limits=1):
        for geometry, count in jobs:
            start = perf_counter()
            entry = examine(geometry, count, args.density)
            entry["elapsed_s"] = perf_counter() - start
            results.append(entry)
            write_output(args.out, results)
            print(geometry.name, [row["exact_matched_ports_loaded_q"]
                                  for row in entry["tracked"]], flush=True)


if __name__ == "__main__":
    main()
