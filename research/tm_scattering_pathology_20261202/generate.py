"""Create the 12 frozen noisy observations and keep offline evidence separate."""

import argparse
import json
from pathlib import Path

import numpy as np

from fine import FineTM
from physics import CoarseTM
from specimens import CASES, COARSE, FINE, K, VIEWS, WIDTH, acquisition, coarsen, core_microstructure, material


def power(value):
    return float(np.vdot(value, value).real)


def cavity_strength(model, values, total):
    intensity = abs(total)**2 / abs(model.incident)**2

    def ratio(region):
        return float(np.mean(intensity[values[region]]))

    wall = intensity[values["strong"]]
    return dict(cavity_mean_intensity=ratio("cavity"), outer_collar_mean_intensity=ratio("annulus"),
                wall_mean_intensity=float(wall.mean()), wall_p95_intensity=float(np.quantile(wall, .95)),
                wall_max_intensity=float(np.max(wall)))


def calibrate_cavity(tx):
    """Set the radius of the same open annulus using only noiseless fine fields."""
    model = FineTM(FINE, WIDTH, K, tx[:16:2], np.empty((0, 2)))
    candidates = []
    for scale in np.round(np.arange(.83, .911, .01), 2):
        values = material("open_cavity", model.centers, scale)
        solved = model.solve(values["chi"])
        result = cavity_strength(model, values, solved["U"])
        candidates.append(dict(scale=float(scale), **result, residual=solved["max_relative_residual"]))
        print(f"C commissioning radius scale {scale:.2f} wall {result['wall_mean_intensity']:.3f}", flush=True)
    selected = max(candidates, key=lambda row: row["wall_mean_intensity"])
    return selected["scale"], dict(selected_scale=selected["scale"], frequency=1., fine_commissioning=candidates)


def sweep_cavity(tx, scale, base_solution, base_values, base_model):
    sweep = []
    sample_tx = np.arange(0, 16, 2)
    frequencies = (.90, .93, .96, .975, .985, .99, .995, .998, 1., 1.002, 1.005,
                   1.01, 1.015, 1.02, 1.03, 1.04, 1.06, 1.08, 1.12, 1.16, 1.20)
    for frequency in frequencies:
        if frequency == 1.0:
            class Reference:
                incident = base_model.incident[:, sample_tx]
            model, values, total = Reference(), base_values, base_solution["U"][:, sample_tx]
            eq_residual = base_solution["max_relative_residual"]
        else:
            model = FineTM(FINE, WIDTH, K * frequency, tx[sample_tx], np.empty((0, 2)))
            values = material("open_cavity", model.centers, scale)
            solved = model.solve(values["chi"])
            total = solved["U"]
            eq_residual = solved["max_relative_residual"]
        strength = cavity_strength(model, values, total)
        overlap = np.vdot(model.incident[values["strong"]], total[values["strong"]])
        sweep.append(dict(frequency=float(frequency), **strength,
                          overlap_phase_rad=float(np.angle(overlap)), max_relative_residual=eq_residual))
        print(f"fine C frequency {frequency:.3f} wall {strength['wall_mean_intensity']:.3f}", flush=True)
    return sweep


def generate(root, cases):
    data_dir = root / "data"
    public_dir = data_dir / "public"
    private_dir = data_dir / "private"
    for folder in (public_dir, private_dir):
        folder.mkdir(parents=True, exist_ok=True)
    tx, rx = acquisition()
    if "open_cavity" in cases:
        cavity_scale, commissioning = calibrate_cavity(tx)
        print(f"C-shape scale {cavity_scale:.8f} from fine commissioning", flush=True)
    else:
        cavity_scale, commissioning = None, None
    fine = FineTM(FINE, WIDTH, K, tx, rx)
    coarse = CoarseTM(COARSE, WIDTH, K, tx, rx)
    manifest = data_dir / "manifest.json"
    if manifest.exists() and cases != CASES:
        records = json.loads(manifest.read_text())
        records["observations"] = [obs for obs in records["observations"] if obs["id"].split("__")[0] not in cases]
    else:
        records = dict(fine_setup_wall_s=fine.setup_wall_s, fine_setup_cpu_s=fine.setup_cpu_s,
                       observations=[], solves={})
    if commissioning is not None:
        records.update(commissioning=commissioning, cavity_scale=cavity_scale)

    for index, case in enumerate(CASES, 1):
        if case not in cases:
            continue
        values = material(case, fine.centers, cavity_scale)
        chi_true, chi_null = (coarsen(values[key]) for key in ("chi", "alternate"))
        coupled = fine.solve(values["chi"])
        removed = fine.solve(values["alternate"])
        offline = dict(chi_true=chi_true, chi_null=chi_null, U_true=coarsen(coupled["U"]),
                       J_true=coarsen(coupled["J"]), chi_fine=values["chi"].reshape(FINE, FINE),
                       Y_clean=coupled["Y"], Y_null=removed["Y"],
                       Y_coarse=coarse.forward(chi_true)[0], Y_null_coarse=coarse.forward(chi_null)[0],
                       E2_map=np.mean(abs(coupled["U"])**2, axis=1).reshape(FINE, FINE),
                       source_angles=tx, receivers_xy=rx)
        for key in ("support", "feature", "annulus", "strong", "cavity"):
            offline[f"{key}_fraction"] = coarsen(values[key])
            offline[f"{key}_fine"] = values[key].reshape(FINE, FINE)
        records["solves"][case] = {}

        def remember(label, solved):
            records["solves"][case][label] = {key: solved[key] for key in (
                "gmres_iterations", "max_relative_residual", "wall_s", "cpu_s")}

        remember("coupled", coupled)
        remember("matched_null", removed)
        if case in ("strong_weak", "closed_shell"):
            strong, weak, cavity = (values[key] for key in ("strong", "feature", "cavity"))
            alone = fine.solve(np.where(weak, values["chi"], 0))
            remember("isolated_weak", alone)
            if case == "closed_shell":
                # Test the air topology while retaining the weak core exactly.
                filled_material = values["chi"] + 4.5 * cavity
                filled = fine.solve(filled_material)
                remember("filled_cavity", filled)
                offline["Y_filled"] = filled["Y"]
                offline["Y_filled_coarse"] = coarse.forward(coarsen(filled_material))[0]
                micro_material, tile_count = core_microstructure(values["chi"], weak)
                micro = fine.solve(micro_material)
                remember("weak_core_microstructure", micro)
                offline["Y_micro"] = micro["Y"]
                offline["Y_micro_coarse"] = coarse.forward(coarsen(micro_material))[0]
                offline["micro_chi_fine"] = micro_material.reshape(FINE, FINE)
                offline["micro_tiles"] = tile_count
            offline.update(Y_strong=fine.port[:, strong] @ coupled["J"][strong],
                           Y_weak=fine.port[:, weak] @ coupled["J"][weak],
                           Y_weak_alone=alone["Y"], Y_host_delta=fine.port[:, strong] @ (
                               coupled["J"][strong] - removed["J"][strong]),
                           J2_strong=np.sum(abs(coupled["J"][strong])**2, axis=0) * fine.h**2,
                           J2_weak=np.sum(abs(coupled["J"][weak])**2, axis=0) * fine.h**2,
                           J2_weak_alone=np.sum(abs(alone["J"][weak])**2, axis=0) * fine.h**2,
                           E2_core=np.mean(abs(coupled["U"][weak])**2, axis=0),
                           E2_host_core=np.mean(abs(removed["U"][weak])**2, axis=0),
                           E2_incident_core=np.mean(abs(fine.incident[weak])**2, axis=0),
                           E2_air=np.mean(abs(coupled["U"][cavity])**2, axis=0) if cavity.any() else np.empty(0),
                           E2_incident_air=np.mean(abs(fine.incident[cavity])**2, axis=0) if cavity.any() else np.empty(0))

        seed = 2026120200 + index
        rng = np.random.default_rng(seed)
        shape = (32, 16)
        unit = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
        offline["standardized_noise_full"] = unit
        for aperture, (rows, cols) in VIEWS.items():
            clean = coupled["Y"][rows, cols]
            sigma = .10 * np.sqrt(power(clean) / clean.size)
            noise = sigma * unit[rows, cols]
            observation_id = f"{case}__{aperture}"
            np.savez_compressed(public_dir / f"{observation_id}.npz", Y=clean + noise,
                                tx_angles=tx[cols], rx_xy=rx[rows], n=COARSE, width=WIDTH, k=K,
                                noise_sigma=sigma, noise_relative=.10, observation_id=observation_id)
            records["observations"].append(dict(id=observation_id, seed=seed, aperture=aperture,
                                                 noise_sigma=sigma, realized_relative_noise=np.sqrt(power(noise) / power(clean)),
                                                 shape=list(clean.shape)))
        np.savez_compressed(private_dir / f"{case}.npz", **offline)
        print(f"{case} fine equilibrium: {coupled['max_relative_residual']:.2e}", flush=True)
        if case == "open_cavity":
            cavity_inputs = values, coupled

    records["observations"].sort(key=lambda entry: (CASES.index(entry["id"].split("__")[0]), entry["aperture"]))
    manifest.write_text(json.dumps(records, indent=2) + "\n")
    if "open_cavity" in cases:
        cavity_values, cavity_solution = cavity_inputs
        sweep = sweep_cavity(tx, cavity_scale, cavity_solution, cavity_values, fine)
        (data_dir / "cavity_frequency.json").write_text(json.dumps(sweep, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    generate(args.root, tuple(args.cases))
