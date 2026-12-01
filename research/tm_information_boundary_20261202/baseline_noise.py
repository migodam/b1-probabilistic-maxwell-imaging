"""Offline receiver-mode analysis with paired public noise levels and sealed CIE endpoints."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .baseline_sweep import DEFAULT_INPUT, DEFAULT_OUTPUT, PRIMARY_SIZES, read_online
from .baseline_methods import norm2

import numpy as np
from scipy.fft import fft2, fftfreq
from scipy.linalg import svd


def noise_pair(hi_file):
    """Recover the fixed zero-noise intercept of the three observed noise levels."""
    stem = hi_file.stem[:-3]
    lo_file = hi_file.parent / f"{stem}n01.npz"
    mid_file = hi_file.parent / f"{stem}n10.npz"
    op, y, hi = read_online(hi_file)
    _, ylo, lo = read_online(lo_file)
    _, ymid, mid = read_online(mid_file)
    slope = (y-ylo) / (hi["noise"] - lo["noise"])
    clean = y - hi["noise"] * slope
    noise = hi["noise"] * slope
    closure = norm2(ymid - clean - mid["noise"] * slope)**0.5 / norm2(ymid)**0.5
    if closure > 1e-12:
        raise ValueError(f"Noise partnership is inconsistent at {hi_file} ({closure:.3e})")
    return op, y, hi, clean, noise, closure


def noise_rows(input_dir, results_dir):
    rows = []
    for hi_file in sorted(input_dir.glob("*__n25.npz")):
        if hi_file.stem.split("__")[1] not in PRIMARY_SIZES:
            continue
        stem = hi_file.stem[:-3]
        lo_file = input_dir / f"{stem}n01.npz"
        mid_file = input_dir / f"{stem}n10.npz"
        if not lo_file.is_file() or not mid_file.is_file():
            continue
        op, _, hi, clean, paired_noise, discrepancy = noise_pair(hi_file)
        u, singulars, vstar = svd(op.S, full_matrices=False, check_finite=False)
        rank = int(np.count_nonzero(singulars >= .1 * singulars[0]))
        measured_noise = u[:, :rank].T.conj() @ paired_noise.T
        noise_coeff = measured_noise / singulars[:rank, None]
        clean_coeff = (u[:, :rank].T.conj() @ clean.T) / singulars[:rank, None]
        noisy_coeff = clean_coeff + noise_coeff
        noise_l2 = norm2(noise_coeff)**0.5
        truth_l2 = norm2(clean_coeff)**0.5
        row = dict(
            obs_id=hi["obs_id"], diameter_wavelengths=hi["diameter_wavelengths"],
            aperture=hi["aperture"], rank=rank, noise_pair_closure=discrepancy,
            retained_noise_fraction=norm2(measured_noise) / norm2(paired_noise),
            projected_noise_relative_to_clean=noise_l2 / truth_l2,
            relative_amplification=singulars[0] * noise_l2 / norm2(measured_noise)**0.5,
            dpcs_relative_amplification=(noise_l2/truth_l2) / (norm2(paired_noise)/norm2(clean))**0.5,
        )
        visible = vstar[:rank].T.conj().reshape(op.side, op.side, rank)
        spectrum = fft2(visible, axes=(0, 1), norm="ortho", workers=1)
        indices = fftfreq(op.side) * op.side
        radial2 = indices[:, None]**2 + indices[None, :]**2
        for band in (3, 6, 10):
            block = spectrum[radial2 <= band**2 + 1e-8]
            overlap = svd(block, compute_uv=False, check_finite=False)
            projected = np.sqrt(np.maximum(0, 1 - overlap**2))
            threshold = 1e-5
            active = projected >= threshold
            row[f"projected_fourier_rank_{band}"] = int(len(block) - np.count_nonzero(~active))
            row[f"projected_fourier_smin_nonzero_{band}"] = float(np.min(projected[active])) if np.any(active) else 1.0
        for arm in ("hard_cie", "soft_cie"):
            path = results_dir / "main" / hi["obs_id"] / f"{arm}.npz"
            if not path.is_file() or not path.with_suffix(".json").is_file():
                row[f"{arm}_aux_drift_over_noise"] = ""
                row[f"{arm}_noise_removed_fraction"] = ""
                row[f"{arm}_aux_error_over_noise"] = ""
                row[f"{arm}_physical_error_over_noise"] = ""
                continue
            with np.load(path, allow_pickle=False) as result:
                raw = (u[:, :rank].T.conj() @ result["raw_native_data"].T) / singulars[:rank, None]
                selected = (u[:, :rank].T.conj() @ result["selected_data"].T) / singulars[:rank, None]
            drift = raw - noisy_coeff
            row[f"{arm}_aux_drift_over_noise"] = norm2(drift)**0.5 / noise_l2
            row[f"{arm}_noise_removed_fraction"] = -float(np.vdot(noise_coeff, drift).real) / norm2(noise_coeff)
            row[f"{arm}_aux_error_over_noise"] = norm2(raw-clean_coeff)**0.5 / noise_l2
            row[f"{arm}_physical_error_over_noise"] = norm2(selected-clean_coeff)**0.5 / noise_l2
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "dpcs_noise.csv")
    args = parser.parse_args()
    rows = noise_rows(args.input, args.results)
    if not rows:
        raise ValueError("No complete public noise pairs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} projected noise pairs in {args.output}")


if __name__ == "__main__":
    main()
