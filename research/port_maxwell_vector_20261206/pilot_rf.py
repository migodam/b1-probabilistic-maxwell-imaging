"""Exercise five background shunts on saved three-dimensional modal DUTs."""

from argparse import ArgumentParser
import json
from pathlib import Path
from runpy import run_path

import numpy as np


DIR = Path(__file__).resolve().parent
ORIGINAL = Path(
    "research/theory_packages_20261203/active_calibration_20261203/package/code/verify_active_calibration.py"
)


def ring_load(n, sequences):
    laplacian = np.zeros((n, n))
    for sequence in sequences:
        for i, j in zip(sequence, np.roll(sequence, 1)):
            difference = np.zeros(n)
            difference[i] = 1
            difference[j] = -1
            laplacian += np.outer(difference, difference)
    return 0.7 * np.eye(n) + 0.35 * laplacian


def symmetric_noise(rng, n, sigma):
    i, j = np.triu_indices(n)
    draw = (rng.normal(size=len(i)) + 1j * rng.normal(size=len(i))) * sigma / np.sqrt(2)
    wave = np.zeros((n, n), dtype=complex)
    wave[i, j] = draw
    wave[j, i] = draw
    return wave


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DIR / "pilot_data")
    parser.add_argument("--calibration-source", type=Path)
    args = parser.parse_args()
    dependency = args.calibration_source
    if dependency is None:
        options = [DIR.parents[1] / ORIGINAL, DIR / "baseline" / "verify_active_calibration.py"]
        dependency = next((path for path in options if path.is_file()), None)
    if dependency is None:
        parser.error("provide the existing active calibration baseline with --calibration-source")
    base = run_path(str(dependency))
    frame, lft, inverse, error_network = (
        base["homogeneous_frame"], base["lft"], base["inv"], base["passive_error"],
    )
    records = json.loads((args.data / "cavity_contract.json").read_text())["records"]
    acquisition = np.load(args.data / "cavity_inputs.npz")
    scoring = np.load(args.data / "cavity_scoring.npz")
    n = acquisition["empty_z"].shape[-1]
    identity = np.eye(n)
    bridge = ring_load(n, [np.arange(n)])
    split_bridge = ring_load(n, [np.arange(0, n, 2), np.arange(1, n, 2)])
    loads = [np.zeros_like(identity), identity, 2 * identity, np.diag(np.linspace(0.4, 1.7, n)), bridge]
    polarity = np.diag([1, -1] * (n // 2))
    gauge = np.block([[polarity, np.zeros_like(polarity)], [np.zeros_like(polarity), polarity]])
    rng = np.random.default_rng(2026120625)
    sigma = 2e-5
    results = []
    wave_rows, noisy_rows, target_rows, noisy_targets, decoded, decoded_noisy = [], [], [], [], [], []
    for index, contract in enumerate(records):
        normalized_z = acquisition["empty_z"][index] / contract["reference_impedance"]
        normalized_diff = scoring["delta"][index] * contract["reference_impedance"]
        u = inverse(normalized_z)
        chain = base["cayley"](n) @ error_network(n, rng)
        waves = np.stack([lft(chain, inverse(u + y)) for y in loads])
        target = lft(chain, inverse(u + normalized_diff))
        net_hat, singular = frame(loads, waves)
        net_inv = inverse(net_hat)
        d_u = lft(net_inv, target)
        noisy_waves = waves + np.stack([symmetric_noise(rng, n, sigma) for _ in waves])
        noisy_target = target + symmetric_noise(rng, n, sigma)
        noisy_hat, _ = frame(loads, noisy_waves)
        d_u_noisy = lft(inverse(noisy_hat), noisy_target)
        split_loads = [*loads[:-1], split_bridge]
        ambiguous_waves = np.stack([lft(chain, inverse(u + y)) for y in split_loads])
        _, split_singular = frame(split_loads, ambiguous_waves)
        u_flipped = polarity @ u @ polarity
        alternate = chain @ gauge
        alt_waves = np.stack([lft(alternate, inverse(u_flipped + y)) for y in split_loads])
        alt_bridge = lft(alternate, inverse(u_flipped + bridge))
        flipped_target = lft(alternate, inverse(polarity @ (u + normalized_diff) @ polarity))
        results.append({
            "observation_id": contract["observation_id"],
            "clean_relative_admittance_error": base["rel"](d_u, normalized_diff),
            "noise_relative_admittance_error": base["rel"](d_u_noisy, normalized_diff),
            "connected_nullity": int(np.sum(singular / singular[0] < 1e-11)),
            "split_nullity": int(np.sum(split_singular / split_singular[0] < 1e-11)),
            "smallest_nonzero_connected_relative_singular": float(singular[-2] / singular[0]),
            "split_gauge_max_wave_absolute_difference": float(np.max(abs(alt_waves - ambiguous_waves))),
            "split_gauge_target_max_wave_absolute_difference": float(np.max(abs(flipped_target - target))),
            "connected_bridge_gauge_separation_frobenius": float(np.linalg.norm(alt_bridge - waves[-1])),
            "maximum_raw_power_wave_spectral_norm": max(
                float(np.linalg.norm(w, 2)) for w in (*waves, target)
            ),
        })
        wave_rows.append(waves)
        noisy_rows.append(noisy_waves)
        target_rows.append(target)
        noisy_targets.append(noisy_target)
        decoded.append(d_u)
        decoded_noisy.append(d_u_noisy)
    assert max(r["clean_relative_admittance_error"] for r in results) < 1e-9
    assert max(r["maximum_raw_power_wave_spectral_norm"] for r in results) < 1.0
    assert all(r["connected_nullity"] == 1 and r["split_nullity"] == 2 for r in results)
    np.savez_compressed(args.data / "cavity_rf_inputs_and_decodes.npz", ids=acquisition["ids"],
                        connected_loads=loads, split_loads=split_loads,
                        background_clean=wave_rows, background_noisy=noisy_rows,
                        target_clean=target_rows, target_noisy=noisy_targets,
                        delta_normalized_clean=decoded, delta_normalized_noisy=decoded_noisy)
    summary = {"mode": "synthetic reciprocal error cascades applied to saved Yee DUT matrices",
               "complex_noise_rms": sigma, "cases": results}
    (args.data / "cavity_rf_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "cases": len(results),
        "clean_max": max(r["clean_relative_admittance_error"] for r in results),
        "noisy_median": float(np.median([r["noise_relative_admittance_error"] for r in results])),
        "split_max_difference": max(r["split_gauge_max_wave_absolute_difference"] for r in results),
        "connected_min_separation": min(r["connected_bridge_gauge_separation_frobenius"] for r in results),
    }, indent=2))


if __name__ == "__main__":
    main()
