"""Replay target-free V7 tangents, covariance and selection against independent calculations."""

import json
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import cholesky, solve_triangular, svdvals
from threadpoolctl import threadpool_limits

import v7_scan as scan
from link_budget import differential, loaded_response, white, whitener
from network import load, real_rows, upper, z_to_s


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def verify_design(design, stored):
    model = scan.load_variant(design)
    material = np.zeros(model.shape)
    s, js = z_to_s(*model.forward(material, jac=True))
    options = design["load"]["state_series_reactance_ohm_at_3ghz"]
    codes = np.asarray(design["codes"])
    active = np.asarray(design["active"])
    gamma = scan.switch_gamma(codes, state_series_reactance_ohm_at_3ghz=options)
    recorded_gamma = np.asarray(design["gamma_3ghz_real"]) + 1j * np.asarray(design["gamma_3ghz_imag"])
    np.testing.assert_array_equal(gamma, recorded_gamma)
    if tuple(options) == scan.ORIGINAL_LOAD:
        v61 = scan.v61_design.loads(codes, ron=scan.RON, loss=2 * scan.FEED_LOSS)
        np.testing.assert_array_equal(gamma, v61)
    wave, j = scan.loaded_jacobian(s, js, gamma, active)
    w = scan.switch_uncertainty_columns(s, codes, gamma, active=active)
    archived_wave = loaded_response(s[None], active, gamma)[0]
    archived_j = differential(load(s, active, gamma, js)[1])
    archived_left, archived_values = whitener(w)

    selected_port, selected_state = 2, 1
    indices = codes[:, selected_port] == selected_state
    width = 1e-5
    components = []
    for phase in (False, True):
        plus, minus = gamma.copy(), gamma.copy()
        if phase:
            plus[indices, selected_port] *= np.exp(1j * width)
            minus[indices, selected_port] *= np.exp(-1j * width)
        else:
            plus[indices, selected_port] *= 1 + width
            minus[indices, selected_port] *= 1 - width
        measured = real_rows(upper((load(s, active, plus)[0] - load(s, active, minus)[0]) / (2 * width))[..., None])[:, 0]
        scale = np.deg2rad(scan.PHASE_DEGREES) if phase else scan.AMPLITUDE_FRACTION
        offset = 3 * codes.shape[1] if phase else 0
        expected = w[:, offset + 3 * selected_port + selected_state] * np.sqrt(3.) / scale
        components.append(relative(measured, expected))

    direction = np.zeros(material.size)
    direction[material.size // 2] = 1.
    space_d = []
    for sign in (-1, 1):
        scattering = z_to_s(model.forward(sign * width * direction)[0])[0]
        space_d.append(load(scattering, active, gamma)[0])
    physical_fd = real_rows(upper((space_d[1] - space_d[0]) / (2 * width))[..., None])[:, 0]
    material_error = relative(physical_fd, j @ direction)

    gap = {
        "v61_link_wave_relative_error": relative(wave, archived_wave),
        "v61_link_material_tangent_relative_error": relative(j, archived_j),
    }
    for snr in scan.SNRS:
        sigma = scan.thermal_sigma(snr)
        c = w @ w.T + sigma**2 * np.eye(len(w))
        direct = solve_triangular(cholesky(c, lower=True), j * scan.MATERIAL_AMPLITUDE, lower=True)
        spectrum = svdvals(direct, check_finite=False)
        key = design["id"] + f"__switch_{snr}"
        gap[f"spectrum_{snr}_relative_error"] = relative(spectrum, stored[key])
        gap[f"phi_{snr}_absolute_error"] = abs(np.log1p(spectrum**2).sum() - design[f"phi_{snr}"])
        archived_white = white(archived_j, archived_left, archived_values, sigma) * scan.MATERIAL_AMPLITUDE
        gap[f"v61_link_spectrum_{snr}_relative_error"] = relative(
            svdvals(archived_white, check_finite=False), spectrum)
    if max(*components, material_error, *gap.values()) > 2e-5:
        raise ArithmeticError(f'Tangent or covariance replay failed for {design["id"]}')
    return {"id": design["id"], "phase_fd_relative_error": components[1],
            "magnitude_fd_relative_error": components[0], "full_material_fd_relative_error": material_error, **gap}


def main():
    payload = json.loads((scan.EVIDENCE / "selected_candidates.json").read_text())
    if payload["selection_version"] != "closed_coverage_pre_target":
        raise RuntimeError("Wait for the frozen selection")
    with threadpool_limits(limits=1), np.load(scan.EVIDENCE / "pareto_spectra.npz", allow_pickle=False) as spectra:
        checks = [verify_design(design, spectra) for design in payload["baselines"] + payload["candidates"]]
    scan.write_json(scan.EVIDENCE / "scan_verification.json", {"rows": checks})
    for row in checks:
        print(row, flush=True)


if __name__ == "__main__":
    main()
