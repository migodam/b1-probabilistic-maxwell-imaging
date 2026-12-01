"""Score grid drift and weak-real contrast using the frozen training ports."""

import argparse
import json
import time
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.ndimage import label
from scipy.spatial import ConvexHull, cKDTree, distance

from design import (
    AMPLITUDE, C0, FINE_H, FREQ, H, NAMES, fractions, make_waves, observation_id,
)
from observe import write_json


CASES = ("A", "B_high", "C")
MAIN_GRIDS = ("primary", "h50")
TOP_CHECK = ("closed_shell", "open_cavity")
TOP_STEP = .00375


def rms(data):
    return float(np.sqrt(np.mean(np.abs(data)**2)))


def training_ports(port_array, receivers, sources):
    return port_array[:, receivers][:, :, sources]


def read_frozen(path, from_time, wait_seconds):
    while True:
        try:
            with np.load(path) as archive:
                return {key: archive[key] for key in archive.files}
        except (FileNotFoundError, BadZipFile, EOFError):
            if time.monotonic() - from_time >= wait_seconds:
                raise
            time.sleep(4)


def weak_real_off(wave, frac, q, receivers, sources):
    altered = q.copy()
    altered[1] -= altered[1].real
    return AMPLITUDE * wave.solve(altered @ frac, source_indices=sources, receiver_indices=receivers)[0]


def port_metrics(delta, observed, noise):
    delta_rms = rms(delta)
    return {
        "absolute_complex_rms": delta_rms,
        "rms_over_common_noise": delta_rms / noise,
        "relative_observed_l2": delta_rms / rms(observed),
    }


def compare(frequencies, coarse, fine, noise, coarse_label, fine_label):
    frequencies = np.asarray(frequencies)

    def compare_group(selection):
        observed = fine["observed"][selection]
        grid_difference = (fine["clean"] - coarse["clean"])[selection]
        coarse_weak = (coarse["clean"] - coarse["weak_real_off"])[selection]
        fine_weak = (fine["clean"] - fine["weak_real_off"])[selection]
        grid = port_metrics(grid_difference, observed, noise)
        fine_weak_rms = rms(fine_weak)
        coarse_weak_rms = rms(coarse_weak)
        return {
            "complex_grid_difference": grid,
            "grid_rms_over_finer_weak_real_rms": rms(grid_difference) / fine_weak_rms,
            "weak_real_difference": {
                coarse_label: port_metrics(coarse_weak, coarse["observed"][selection], noise),
                fine_label: port_metrics(fine_weak, observed, noise),
                "finer_over_coarser_signal_rms": fine_weak_rms / coarse_weak_rms,
                "fractional_change_in_signal_rms": fine_weak_rms / coarse_weak_rms - 1,
                "complex_change_of_weak_difference_relative_to_finer": (
                    rms(fine_weak - coarse_weak) / fine_weak_rms
                ),
            },
        }

    return {
        "coarse_grid": coarse_label,
        "fine_grid": fine_label,
        "per_frequency": [
            dict(frequency_ghz=float(frequency), **compare_group(index))
            for index, frequency in enumerate(frequencies)
        ],
        "joint_band": compare_group(slice(None)),
    }


def geometry_summary(name, xy, frac, step):
    strong, weak = frac >= .5
    support = np.any(frac > 0, axis=0)
    positions = xy[support]
    hull = ConvexHull(positions).vertices
    nx = np.unique(xy[:, 0]).size
    connectivity = np.ones((3, 3), dtype=int)
    diameter = float(np.max(distance.pdist(positions[hull])))
    gap = float(cKDTree(xy[strong]).query(xy[weak])[0].min())
    nominal = {
        "separated": {"weak_core_diameter": .070},
        "closed_shell": {"weak_core_diameter": .050, "wall_thickness": .026},
        "open_cavity": {"weak_core_diameter": .050, "wall_thickness": .032,
                        "opening_inner_chord": .054, "opening_outer_chord": .086},
        "multibody_3p5l": {"smallest_weak_core_diameter": .046},
    }[name]
    return {
        "step_m": step,
        "nonzero_support_node_count": int(support.sum()),
        "support_bbox_xy_cell_extent_m": (np.ptp(positions, axis=0) + step).tolist(),
        "support_max_node_center_separation_m": diameter,
        "support_max_node_center_separation_wavelengths_at_3ghz": diameter * 3e9 / C0,
        "strong_nodes_ge_half": int(strong.sum()),
        "strong_nodes_full": int(np.count_nonzero(frac[0] == 1)),
        "weak_nodes_ge_half": int(weak.sum()),
        "weak_nodes_full": int(np.count_nonzero(frac[1] == 1)),
        "strong_components_ge_half_8connected": int(label(strong.reshape((-1, nx)), connectivity)[1]),
        "weak_components_ge_half_8connected": int(label(weak.reshape((-1, nx)), connectivity)[1]),
        "min_strong_weak_node_center_gap_m": gap,
        "min_strong_weak_node_center_gap_pixels": gap / step,
        "nominal_geometry_lengths_m": nominal,
        "nominal_geometry_lengths_pixels": {key: val/step for key, val in nominal.items()},
    }


def phase_pixels(frequencies, q, step):
    air = C0 / (np.asarray(frequencies) * 1e9 * step)
    in_material = air[:, None] / np.sqrt(1 + q).real
    return {"air": air.tolist(), "strong": in_material[:, 0].tolist(), "weak": in_material[:, 1].tolist()}


def run(out, wait_seconds, include_h375):
    started = time.monotonic()
    acquisition = json.loads((out / "acquisition.json").read_text(encoding="utf-8"))
    noise = acquisition["noise_complex_rms"]
    receivers = np.asarray(acquisition["train_receiver_indices"])
    sources = np.asarray(acquisition["train_source_indices"])
    steps = dict(zip(MAIN_GRIDS, (H, FINE_H), strict=True), h375=TOP_STEP)
    waves = {key: make_waves(step=steps[key]) for key in MAIN_GRIDS}
    report = {
        "frequency_ghz": FREQ.tolist(),
        "training_receiver_indices": receivers.tolist(),
        "training_source_indices": sources.tolist(),
        "noise_complex_rms": noise,
        "grid_step_m": steps,
        "ports_npz": "grid_qualification_ports.npz",
        "normalization": {
            "absolute": "Complex RMS over selected training ports. The joint band uses all frequencies together.",
            "grid_relative_observed_l2": "Grid difference divided by RMS of the finer observed array. Frozen noise is identical and cancels in the grid difference.",
            "weak_real_toggle": "Set Re(q_weak(f)) to zero at each frequency, retaining Im(q_weak(f)) from both conductivity and Debye loss and the original strong-region q.",
            "weak_relative_observed_l2": "Weak-real difference divided by RMS of the observed array on its own grid.",
            "phase_pixels": "Wavelength based on Re(sqrt(1+q)) for the bulk region, before cell averaging.",
        },
        "specimens": {},
    }
    port_arrays = {}
    for name in NAMES:
        geom = read_frozen(out / "observations" / f"{name}_geometry.npz", started, wait_seconds)
        if not (np.array_equal(geom["train_s"], sources) and np.array_equal(geom["train_r"], receivers)):
            raise ValueError(f"Training masks disagree for {name}")
        geometry = {
            "primary": (geom["xy"], geom["frac"]),
            "h50": (geom["xy_fine"], geom["frac_fine"]),
        }
        top = include_h375 and name in TOP_CHECK
        if top:
            top_wave, = make_waves(step=TOP_STEP, frequencies=FREQ[-1:])
            geometry["h375"] = top_wave.xy, fractions(top_wave, name)
        for grid in MAIN_GRIDS:
            if not np.array_equal(waves[grid][0].xy, geometry[grid][0]):
                raise ValueError(f"Frozen and current node grids disagree for {name} {grid}")
        specimen = {
            "geometry": {key: geometry_summary(name, xy, frac, steps[key])
                         for key, (xy, frac) in geometry.items()},
            "case": {},
        }
        for case in CASES:
            rows = {}
            for grid in MAIN_GRIDS:
                ident = observation_id(name, case, grid)
                archive = read_frozen(out / "observations" / f"{ident}.npz", started, wait_seconds)
                if not np.array_equal(archive["f_ghz"], FREQ):
                    raise ValueError(f"Frozen frequency array disagrees for {ident}")
                rows[grid] = {key: training_ports(archive[key], receivers, sources)
                              for key in ("clean", "observed", "noise")}
                rows[grid]["region_q"] = archive["region_q"]
                rows[grid]["weak_real_off"] = np.array([
                    weak_real_off(wave, geometry[grid][1], q, receivers, sources)
                    for wave, q in zip(waves[grid], archive["region_q"], strict=True)
                ])
                port_arrays[f"{ident}__weak_real_off"] = rows[grid]["weak_real_off"]
            coarse, fine = (rows[grid] for grid in MAIN_GRIDS)
            if not all(np.array_equal(coarse[key], fine[key]) for key in ("region_q", "noise")):
                raise ValueError(f"Frozen material or paired noise differs on the two grids for {name} {case}")
            case_result = {
                "observation_ids": [observation_id(name, case, grid) for grid in MAIN_GRIDS],
                "phase_pixels_by_grid": {grid: phase_pixels(FREQ, rows[grid]["region_q"], steps[grid])
                                         for grid in MAIN_GRIDS},
                "primary_vs_h50": compare(FREQ, coarse, fine, noise, *MAIN_GRIDS),
            }
            if top:
                q = fine["region_q"][-1]
                frac = geometry["h375"][1]
                clean = AMPLITUDE * top_wave.solve(q @ frac, source_indices=sources, receiver_indices=receivers)[0]
                toggled = weak_real_off(top_wave, frac, q, receivers, sources)
                top_data = {"clean": clean[None], "weak_real_off": toggled[None],
                            "observed": (clean + fine["noise"][-1])[None]}
                top_identifier = f"{observation_id(name, case, 'h375')}__top_frequency_qualification"
                port_arrays[f"{top_identifier}__clean"] = top_data["clean"]
                port_arrays[f"{top_identifier}__weak_real_off"] = top_data["weak_real_off"]
                case_result["qualification_only_id_h375"] = top_identifier
                case_result["phase_pixels_by_grid"]["h375"] = phase_pixels(FREQ[-1:], q[None], TOP_STEP)
                for grid in MAIN_GRIDS:
                    lower = {key: val[-1:] for key, val in rows[grid].items()}
                    comparison = compare(FREQ[-1:], lower, top_data, noise, grid, "h375")
                    case_result[f"{grid}_vs_h375_at_3ghz"] = comparison["per_frequency"][0]
            specimen["case"][case] = case_result
            print(f"qualified {name} {case}", flush=True)
        report["specimens"][name] = specimen
    report["max_support_nodes_by_grid"] = {
        key: max(s["geometry"][key]["nonzero_support_node_count"]
                 for s in report["specimens"].values() if key in s["geometry"])
        for key in steps if key != "h375" or include_h375
    }
    ports_path = out / report["ports_npz"]
    temp = ports_path.with_name(f"{ports_path.stem}.tmp.npz")
    np.savez_compressed(temp, frequencies_ghz=FREQ, h375_frequencies_ghz=FREQ[-1:],
                        training_source_indices=sources, training_receiver_indices=receivers, **port_arrays)
    temp.replace(ports_path)
    write_json(out / "grid_qualification.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Directory containing frozen acquisition and observations")
    parser.add_argument("--wait-seconds", type=float, default=0, help="Wait for frozen observation archives")
    parser.add_argument("--skip-h375", action="store_true", help="Skip finer 3 GHz cavity replays")
    args = parser.parse_args()
    run(args.out, args.wait_seconds, not args.skip_h375)
