"""Nominal empty and uniform-material sensitivity using public geometry only."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd, svdvals

from inverse_methods import Fit
from run_inverse import OPTIONS

GEOMETRY_KEYS = ("observation_id", "object_id", "domain_width", "coarse_side",
                 "wavenumber", "port_positions", "Goo", "d_nominal", "rx_coupling",
                 "incident_amplitude")


def real_columns(data):
    flat = data.reshape(-1, data.shape[-1])
    return np.vstack([flat.real, flat.imag])


def spectrum(public, contrast):
    fit = Fit(public, "oracle", OPTIONS, public["d_nominal"])
    x = np.full(fit.n, contrast)
    h, total = fit.current.state(x)
    _, k = fit.response(fit.goo + h, fit.d_oracle)
    receiver = k * fit.coupling
    fields = total @ receiver
    material = 1j * fit.launch * fit.current.coeff * np.einsum("qi,qj->ijq", fields, fields)
    diagonal = -1j * fit.launch * np.einsum("qi,qj->ijq", receiver, receiver)
    jchi = real_columns(material)
    jd = np.column_stack([real_columns(diagonal), real_columns(1j * diagonal)])
    basis, singular_d, _ = svd(jd, full_matrices=False, check_finite=False)
    keep = singular_d > singular_d[0] * 1e-12
    u = basis[:, keep]
    profiled = jchi - u @ (u.T @ jchi)
    singular_chi = svdvals(jchi, check_finite=False)
    singular_profile = svdvals(profiled, check_finite=False)
    return singular_chi, singular_profile, singular_d, int(np.count_nonzero(keep))


def describe(singular, r):
    return {
        "spectral_norm": float(singular[0]),
        "singular_values_above_relative": {
            str(t): int(np.count_nonzero(singular > t * singular[0]))
            for t in (1e-12, 1e-4, 1e-3, 1e-2, 1e-1)
        },
        "singular_values_above_real_receiver_sigma_per_displacement": {
            str(eta): {str(move): int(np.count_nonzero(singular * move > eta / (r * np.sqrt(2))))
                       for move in (1, 4, 16)}
            for eta in (0.01, 0.03, 0.05, 0.10)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public-dir", type=Path, required=True)
    p.add_argument("--json", type=Path, required=True)
    p.add_argument("--npz", type=Path, required=True)
    args = p.parse_args()
    report = {}
    spectra = {}
    for r in (16, 24):
        path = sorted(args.public_dir.glob(f"*__r{r}__*.npz"))[0]
        with np.load(path, allow_pickle=False) as data:
            public = {name: data[name] for name in GEOMETRY_KEYS}
        # Dummy raw data satisfies the model constructor. No measured, clean
        # or held-out observation array is read by this diagnostic.
        public.update(raw_obs=np.eye(r), raw_sigma=0.01 / r)
        for value in (0.0, 2.0):
            oracle, profile, d, rank_d = spectrum(public, value)
            key = f"r{r}_uniform_chi{int(value)}"
            report[key] = dict(
                rank_nuisance=rank_d, reciprocal_raw_real_rank_ceiling=r * (r + 1),
                profiled_real_rank_ceiling=r * (r + 1) - rank_d,
                oracle=describe(oracle, r), profiled=describe(profile, r),
            )
            spectra[f"{key}_raw_s"] = oracle
            spectra[f"{key}_profile_s"] = profile
            spectra[f"{key}_d_s"] = d
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.npz, **spectra)


if __name__ == "__main__":
    main()
