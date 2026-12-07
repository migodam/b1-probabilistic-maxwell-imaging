"""Post-scoring forward diagnostic from the published cylinder and fit-only PP."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from batched_vie import bicgstab_rows, restarted_gmres
from fourier_local import FourierLocal, project_proxy_passivity, support_reference, support_weighted_symbol
from fresnel_dbim import Calibration, FIT_MHZ, FresnelPorts, StateSolution, load_online, wave_number
from fresnel_geometry_score import FRAMES, TARGETS, nominal_fraction
from kernel3 import Kernel3


class CPUState:
    def __init__(self, kernel, use_support=False):
        self.kernel = kernel
        self.use_support = use_support
        self.cp = np
        self.mvp = 0
        self.bulk = 0

    def apply(self, rows, *, spectrum=None):
        self.bulk += len(rows) if spectrum is not None else 0
        self.mvp += len(rows) if spectrum is None else 0
        return self.kernel.apply(np.ascontiguousarray(rows.T), spectrum=spectrum).T

    def solve(self, contrast, incident, *, mode_ids):
        n = self.kernel.n
        x = np.repeat(contrast.ravel(), 3)
        f = incident.transpose(0, 2, 3, 4, 1).reshape(len(mode_ids), -1)
        b = f * x
        scale = np.linalg.norm(b, axis=1)
        diagonal = 1 / (1 - x * self.kernel.self_term)

        def original(rows):
            return rows - self.apply(rows) * x

        def right_action(rows):
            return rows * diagonal

        if self.use_support:
            proxy, _, _ = project_proxy_passivity(support_weighted_symbol(self.kernel, x))
            reference, _, _ = support_reference(x)
            right_action = FourierLocal(self, self.kernel, x, reference, proxy).apply

        def preconditioned(rows):
            return original(right_action(rows))

        currents, totals, residuals = [], [], []
        for start in range(0, len(b), 4):
            rhs = slice(start, start + 4)
            if self.use_support:
                solution, _ = restarted_gmres(np, preconditioned, b[rhs], restart=64, max_steps=384, rtol=2e-7)
            else:
                solution = bicgstab_rows(np, preconditioned, b[rhs], max_steps=192, rtol=2e-7)
            current = right_action(solution)
            field = self.apply(current)
            relative = np.linalg.norm(b[rhs] - current + x * field, axis=1) / scale[rhs]
            bad = (~np.isfinite(relative)) | (relative > 1e-5)
            if np.any(bad):
                restart, steps = (96, 640) if self.use_support else (64, 512)
                repair, _ = restarted_gmres(np, preconditioned, b[rhs][bad],
                                            restart=restart, max_steps=steps, rtol=2e-7)
                current[bad] = right_action(repair)
                field[bad] = self.apply(current[bad])
                relative[bad] = np.linalg.norm(
                    b[rhs][bad] - current[bad] + x * field[bad], axis=1
                ) / scale[rhs][bad]
            currents.append(current)
            totals.append(f[rhs] + field)
            residuals.append(relative)

        def grid(blocks):
            return np.concatenate(blocks).reshape(-1, n, n, n, 3).transpose(0, 4, 1, 2, 3)

        return StateSolution(grid(currents), grid(totals), np.concatenate(residuals))


def mirror_height(calibration, keys, measured):
    """Estimate physical z of the mirror plane from upper/lower PP ray pairs."""
    heights = np.arange(-60., 60.01, .25) * 1e-3
    wave = dict(zip(map(tuple, keys), measured, strict=True))
    diagnostics = {}
    for frequency in np.unique(keys[:, 0]):
        pairs = []
        for f, source_az, source_polar, rx_az, pol in keys[(keys[:, 0] == frequency) & (keys[:, 2] < 90)]:
            pair = (f, source_az, 180 - source_polar, rx_az, pol)
            if pair in wave:
                pairs.append((source_polar, wave[(f, source_az, source_polar, rx_az, pol)], wave[pair]))
        angles, upper, lower = map(np.array, zip(*pairs, strict=True))
        sign = 1 if calibration.by_frequency[frequency].conjugate_model else -1
        slope = sign * 2 * wave_number(frequency) * np.cos(np.deg2rad(angles.real))
        numerator = np.sum(abs(upper - lower * np.exp(1j * heights[:, None] * slope))**2, axis=1)
        denominator = np.sum(abs(upper)**2 + abs(lower)**2)
        all_energy = np.sum(abs(measured[keys[:, 0] == frequency])**2)
        diagnostics[int(frequency)] = (numerator, denominator, len(pairs), all_energy)
    development = [v for f, v in diagnostics.items() if f <= 5000]
    dev_num = sum(v[0] for v in development)
    dev_den = sum(v[1] for v in development)
    best = int(np.argmin(dev_num))
    center = int(np.argmin(abs(heights)))
    centered_mismatch_energy = sum(v[0][center] for v in diagnostics.values()) / 2
    all_energy = sum(v[3] for v in diagnostics.values())
    return {
        "height_m": float(heights[best]), "calibration_id": calibration.id,
        "fit_rows": len(keys), "mirror_pairs": sum(v[2] for v in diagnostics.values()),
        "centered_symmetric_model_all_fit_l2_floor": float(np.sqrt(centered_mismatch_energy / all_energy)),
        "development_frequencies_MHz": [f for f in diagnostics if f <= 5000],
        "dev_centered_pair_error": float(np.sqrt(dev_num[center] / dev_den)),
        "dev_shifted_pair_error": float(np.sqrt(dev_num[best] / dev_den)),
        "by_frequency": [{
            "frequency_MHz": f, "pairs": pairs,
            "centered_pair_error": float(np.sqrt(num[center] / den)),
            "shifted_pair_error": float(np.sqrt(num[best] / den)),
            "centered_symmetric_model_fit_l2_floor": float(np.sqrt(num[center] / (2 * energy))),
            "best_height_at_this_frequency_mm": float(1000 * heights[np.argmin(num)]),
        } for f, (num, den, pairs, energy) in diagnostics.items()],
    }


def predict_nominal(calibration, keys, measured, contrast, kernel, height_m, use_support):
    frequency = int(keys[0, 0])
    geometry = calibration.geometry(kernel.n, kernel.side, center_z_m=height_m)
    backend = CPUState(kernel, use_support)
    ports = FresnelPorts(geometry, keys, np, np.complex128)
    field = ports.physical(contrast, backend)
    predicted = calibration.by_frequency[frequency].map_wave(field.waveform, keys[:, 4])
    norm = np.linalg.norm(measured)
    rel = np.linalg.norm(predicted - measured) / norm
    # Test a global gain mismatch as a diagnostic. It must never be used as a calibration.
    gain = np.vdot(predicted, measured) / np.vdot(predicted, predicted).real
    return {
        "original_vie_residual_max": field.residual_max,
        "relative_complex_l2": float(rel),
        "absolute_complex_rms": float(np.sqrt(np.mean(abs(predicted - measured)**2))),
        "prediction_to_measurement_norm_ratio": float(np.linalg.norm(predicted) / norm),
        "posthoc_fit_only_gain": [float(gain.real), float(gain.imag)],
        "posthoc_fit_only_gain_relative_l2": float(np.linalg.norm(gain * predicted - measured) / norm),
        "mvp": backend.mvp,
        "preconditioner_fft_columns": backend.bulk,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, required=True, help="Official drift-corrected online view")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid", nargs="+", type=int, default=(24, 48), choices=(24, 48))
    parser.add_argument("--pose", choices=("centered", "mirror_height"), default="centered")
    parser.add_argument("--frequencies", nargs="+", type=int, choices=FIT_MHZ, default=(4000, 5000, 6000, 7250))
    parser.add_argument("--solver", choices=("diagonal", "support"), default="diagonal")
    parser.add_argument("--height-only", action="store_true", help="Measure parity from either online view")
    parser.add_argument("--target", choices=tuple(TARGETS), default="target-02")
    parser.add_argument("--standard-pp", type=Path, help="Use the independent TwoSpheres PP standard for the height-only control")
    args = parser.parse_args()
    if (args.target != "target-02" or args.standard_pp is not None) and not args.height_only:
        parser.error("Other acquisitions are only used as parity controls")
    args.out.mkdir(parents=True, exist_ok=True)
    calibration = Calibration.load(args.online / "calibration.json")
    if not calibration.id.startswith("TwoSpheres-treams-full-helicity-"):
        raise ValueError("The diagnostic requires corrected TwoSpheres calibration")
    label = TARGETS[args.target]
    if args.standard_pp is None:
        keys, measured, _ = load_online(args.online, args.target, calibration)
    else:
        label = "TwoSpheres"
        with np.load(args.standard_pp, allow_pickle=False) as packet:
            selected = np.isin(packet["keys"][:, 0], FIT_MHZ) & ~packet["saturation"]
            keys = packet["keys"][selected]
            measured = (packet["total"] - packet["incident"] if calibration.observation == "raw_difference"
                        else packet["iop_scatter"])[selected]
    height_m = 0.0
    if args.pose == "mirror_height" or args.height_only:
        parity = mirror_height(calibration, keys, measured)
        parity["target"] = label
        suffix = "" if label == "Cylinder" else f"_{label}"
        path = args.out / f"mirror_height_{calibration.observation}{suffix}.json"
        partial = path.with_suffix(".part")
        partial.write_text(json.dumps(parity, allow_nan=False) + "\n")
        partial.replace(path)
        height_m = parity["height_m"]
        print(json.dumps({"kind": "mirror_height", **parity}, allow_nan=False), flush=True)
    if args.height_only:
        return
    if calibration.observation != "iop_processed":
        raise ValueError("The nominal-body comparison uses the same official view as the main benchmark")
    epsilon = FRAMES["Cylinder"]["epsilon"]
    variants = ("figure", "chaumet_y_axis")
    for full_grid in args.grid:
        # Nominal support fits in a centered half-width box whose cell centers align with
        # the full grid. All discarded current rows are exact zero for a state solve.
        n = full_grid // 2
        width = .080
        contrast = {v: (epsilon - 1) * nominal_fraction("Cylinder", n, width * 1000, v) for v in variants}
        for frequency in args.frequencies:
            use = keys[:, 0] == frequency
            kernel = Kernel3(n, side=width, k=wave_number(frequency))
            for variant in variants:
                pose_suffix = "" if args.pose == "centered" else "_mirror_height"
                solver_suffix = "" if args.solver == "diagonal" else "_support"
                path = args.out / f"nominal_cylinder_n{full_grid}_{frequency}_{variant}{pose_suffix}{solver_suffix}.json"
                if path.is_file():
                    continue
                tick = perf_counter()
                row = {
                    "calibration_id": calibration.id, "variant": variant, "known_geometry_diagnostic": True,
                    "full_grid": full_grid, "support_grid": n, "frequency_MHz": frequency,
                    "nominal_permittivity": epsilon, "loss_tangent": 0., "pp_fit_rows": int(use.sum()),
                    "device": "CPU complex128 original operator", "center_z_m": height_m, "solver": args.solver,
                    "fit_only_mirror_height": args.pose == "mirror_height", "held_observation_access": False,
                }
                try:
                    row.update(predict_nominal(calibration, keys[use], measured[use], contrast[variant], kernel,
                                               height_m, args.solver == "support"))
                except ArithmeticError as error:
                    row["error"] = str(error)
                row["solve_wall_seconds"] = perf_counter() - tick
                partial = path.with_suffix(".part")
                partial.write_text(json.dumps(row, allow_nan=False) + "\n")
                partial.replace(path)
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
