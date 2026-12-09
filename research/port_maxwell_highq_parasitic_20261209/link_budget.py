"""Forecast and measure material effective rank with a charged switch schedule."""

import argparse
from pathlib import Path

from window import ACTIVE, CODES, LOSSES, RESISTANCES, SNRS, hardware_loads, make_model, read_json, read_npz, write_json

import numpy as np
from scipy.linalg import svdvals
from threadpoolctl import threadpool_limits

from acquire import rms, save_npz
from design import REFERENCE_DWELL, material, time_budget
from network import load, passive_indices, real_rows, upper, upper_jac, z_to_s
from score_window import save_csv

RMS_MATERIAL = .10
TERMS = 64


def count(spectrum, cutoff=1.):
    return int(np.count_nonzero(spectrum >= cutoff))


def db(amplitude):
    return float(20 * np.log10(max(amplitude, 1e-30)))


def loaded_response(s, active, gammas):
    """Batched LFT for a stack of S matrices, independent of the tangent routine."""
    hidden = passive_indices(len(s[0]), active)
    b = s[:, active[:, None], hidden]
    d = s[:, hidden[:, None], hidden]
    a = s[:, active[:, None], active]
    gamma_d = gammas[None, :, :, None] * d[:, None]
    gamma_bt = gammas[None, :, :, None] * b.transpose(0, 2, 1)[:, None]
    transfer = np.linalg.solve(np.eye(len(hidden)) - gamma_d, gamma_bt)
    return a[:, None] + b[:, None] @ transfer


def differential(arrays, centered=False):
    if centered:
        arrays = arrays - arrays.mean(axis=0)
    return real_rows(upper_jac(arrays))


def neumann_map(s, active, gamma, jacobian, terms):
    hidden = passive_indices(len(s), active)
    b = s[np.ix_(active, hidden)]
    d = s[np.ix_(hidden, hidden)]
    g = gamma[:, :, None] * np.eye(len(hidden))
    t = g @ d
    q = g.copy()
    power = g.copy()
    for _ in range(terms - 1):
        power = t @ power
        q += power
    v = q @ b.T
    layer = np.zeros((len(gamma), len(s), len(active)), complex)
    layer[:, active] = np.eye(len(active))
    layer[:, hidden] = v
    jt = np.einsum("kia,ijm,kjb->kabm", layer, jacobian, layer, optimize=True)
    # (I-T)^-1 T^terms Gamma B^T bounds the missing incident transfer. All exact
    # matrices here are the nominal empty/design geometry, before acquiring any target.
    residual = t @ power @ b.T
    eta = np.linalg.norm(t, ord=2, axis=(1, 2))
    fallback = np.linalg.norm(np.linalg.inv(np.eye(len(hidden)) - t), ord=2, axis=(1, 2))
    beta = np.where(eta < .999999, 1 / np.maximum(1 - eta, 1e-16), fallback)
    transfer_error = beta * np.linalg.norm(residual, ord=2, axis=(1, 2))
    layer_norm = np.linalg.norm(layer, ord=2, axis=(1, 2))
    multiplier = transfer_error * (2 * layer_norm + transfer_error)
    return jt, multiplier, float(eta.max())


def component_std(s, active, codes, ron, loss):
    """One correlated column per random, session-fixed PIN component."""
    n = codes.shape[1]
    nominal = np.ones((n, 3, 3))
    columns = []
    for index in np.ndindex(nominal.shape):
        perturb = nominal.copy()
        perturb[index] += .005
        plus = load(s, active, hardware_loads(codes, ron=ron, loss=loss, tolerance=perturb))[0]
        perturb[index] -= .010
        minus = load(s, active, hardware_loads(codes, ron=ron, loss=loss, tolerance=perturb))[0]
        columns.append((plus - minus) / (2 * np.sqrt(3)))
    return np.stack(columns, axis=-1)


def whitener(tolerance):
    if np.linalg.norm(tolerance) == 0:
        return np.empty((len(tolerance), 0)), np.empty(0)
    left, singular, _ = np.linalg.svd(tolerance, full_matrices=False)
    keep = singular > 1e-15
    return left[:, keep], singular[keep]


def white(matrix, left, component, sigma):
    correction = 1 / np.sqrt(1 + (component / sigma)**2) - 1
    return (matrix + left @ (correction[:, None] * (left.T @ matrix))) / sigma


def finite_scattering(model, offset, x, scale=1e-4):
    """Full Maxwell solves in every material coordinate, with no exact Jacobian input."""
    plus, minus = [], []
    for index in range(x.size):
        trial = x.ravel().copy()
        trial[index] += scale
        plus.append(z_to_s(model.forward(trial)[0] + offset)[0])
        trial[index] -= 2 * scale
        minus.append(z_to_s(model.forward(trial)[0] + offset)[0])
    return np.asarray(plus), np.asarray(minus), scale


def network_basis(n):
    rows, cols = np.triu_indices(n)
    count = len(rows)
    basis = np.zeros((n, n, count), complex)
    basis[rows, cols, np.arange(count)] = basis[cols, rows, np.arange(count)] = 1
    return np.concatenate((basis, 1j * basis), axis=-1)


def effective(record, label, spectrum, spectra):
    record[f"{label}_rank"] = count(spectrum)
    record[f"{label}_s_first"] = float(spectrum[0])
    spectra[label] = spectrum


def required_reference_db(spectrum, material_amplitude, dwell, floor, rank):
    """Reference SNR at which a direction clears one real-component noise standard deviation."""
    if rank > len(spectrum) or spectrum[rank - 1] <= 0:
        return None
    available_variance = (material_amplitude * spectrum[rank - 1])**2 - floor**2
    if available_variance <= 0:
        return None
    return float(10 * np.log10(REFERENCE_DWELL / (2 * dwell * available_variance)))


def analyze(directories, output):
    rows, spectra, atlas, fd_audits, thresholds = [], {}, [], [], []
    weak_reference = {}
    for directory in directories:
        law = read_json(directory / "contract.json")
        legal = read_npz(directory / "legal.npz")
        model = make_model(law["geometry"], geometry_config=law["geometry_config"])
        offset = legal["z_empty_fine"] - legal["z_empty_coarse"]
        floor_ref = z_to_s(legal["z_dev_fine"])[0]
        floor_model = z_to_s(legal["z_dev_coarse"] + offset)[0]
        amplitude = RMS_MATERIAL * np.sqrt(np.prod(model.shape))
        for anchor, x in (("empty", np.zeros(model.shape)), ("development", material(model, -1))):
            z, jz = model.forward(x, jac=True)
            s, js = z_to_s(z + offset, jz)
            full_mat = real_rows(js)
            full_operator = np.linalg.norm(full_mat, 2)
            fd = finite_scattering(model, offset, x)
            for na, active in ACTIVE.items():
                hidden = passive_indices(model.ports, active)
                b = s[np.ix_(active, hidden)]
                d = s[np.ix_(hidden, hidden)]
                p = f"p{na}"
                original_code = legal[f"{p}_code"]
                js_basis = network_basis(model.ports)
                for ron, loss in [(r, l) for r in RESISTANCES for l in LOSSES]:
                    codes = original_code[:max(CODES)]
                    gammas = hardware_loads(codes, ron=ron, loss=loss)
                    tolerance = component_std(s, active, codes, ron, loss)
                    waves, jac = load(s, active, gammas, js)
                    _, jnet = load(s, active, gammas, js_basis)
                    matched = load(s, active, np.zeros((1, len(hidden))))[0][0]
                    first_return_wave = np.einsum("ai,ki,bi->kab", b, gammas, b)
                    geometric, series_bound, eta = neumann_map(s, active, gammas, js, TERMS)
                    short, first_bound, _ = neumann_map(s, active, gammas, js, 1)
                    for k in CODES:
                        label = f"{directory.name}_{anchor}_p{na}_k{k}_r{ron:g}_l{loss:g}"
                        g = gammas[:k]
                        dev_f, dev_c = (load(matrix, active, g)[0] for matrix in (floor_ref, floor_model))
                        discrepancy = rms(dev_f - dev_c) / np.sqrt(2)
                        true_j = differential(jac[:k])
                        short_j = differential(short[:k])
                        geometric_j = differential(geometric[:k])
                        err_1 = np.linalg.norm(first_bound[:k])
                        err_64 = np.linalg.norm(series_bound[:k])
                        centered_j = differential(jac[:k], True)
                        short_centered = differential(short[:k], True)
                        tolerance_real = differential(tolerance[:k])
                        left, component = whitener(tolerance_real)
                        raw_singular, center_singular = svdvals(true_j), svdvals(centered_j)
                        network_singular = svdvals(differential(jnet[:k]))
                        centered_path = rms(waves[:k] - waves[:k].mean(axis=0))
                        first_rms = rms(first_return_wave[:k])
                        return_rms = rms(waves[:k] - matched)
                        resolvent = np.linalg.norm(np.linalg.inv(np.eye(len(hidden)) - g[:, :, None] * d),
                                                  ord=2, axis=(1, 2)).max()
                        contrast = np.max(abs(g[:, None] - g[None, :]))
                        bare_bound = float(np.linalg.norm(b, 2)**2 * resolvent**2 * contrast)
                        path_facts = dict(
                            fixture=directory.name, anchor=anchor, na=na, k=k, ron=ron, loss=loss,
                            first_path_db=db(first_rms), centered_path_db=db(centered_path),
                            all_path_db=db(return_rms), median_one_way_db=db(np.median(abs(b))),
                            paired_path_bound_db=db(bare_bound), gamma_delta_max=float(contrast),
                            resolvent_norm_max=float(resolvent), material_model_component_sigma=discrepancy)
                        atlas.append(path_facts)
                        dwell = time_budget(na, k, 80)["dwell_s"]
                        for target in (20, 40, 60, 80, 100):
                            thresholds.append(dict(path_facts, target_rank=target, dwell_s=dwell,
                                thermal_required_reference_dB=required_reference_db(
                                    raw_singular, amplitude, dwell, 0., target),
                                with_isotropic_model_floor_required_reference_dB=required_reference_db(
                                    raw_singular, amplitude, dwell, discrepancy, target)))
                        atlas_key = (anchor, na, k, ron, loss)
                        if directory == directories[0]:
                            weak_reference[atlas_key] = center_singular, centered_path
                        template, template_path = weak_reference[atlas_key]
                        fd_j = None
                        if ron == 2. and loss == 1.:
                            plus, minus, step = fd
                            fd_tensor = ((loaded_response(plus, active, g) - loaded_response(minus, active, g))
                                         / (2 * step)).transpose(1, 2, 3, 0)
                            fd_j = differential(fd_tensor)
                            fd_error = float(np.linalg.norm(fd_j - true_j) / np.linalg.norm(true_j))
                            fd_audits.append(dict(path_facts, relative_jacobian_error=fd_error))
                        for snr in SNRS:
                            thermal = time_budget(na, k, snr)["thermal_sigma"]
                            modeled = np.hypot(thermal, discrepancy)
                            key = f"{label}_s{snr}"
                            row = dict(path_facts, snr=snr, thermal_sigma=float(thermal),
                                       network_numeric=count(network_singular, network_singular[0] * 1e-10),
                                       material_numeric=count(raw_singular, raw_singular[0] * 1e-10),
                                       count_ceiling=min(model.ports * (model.ports + 1),
                                                         k * na * (na + 1), x.size),
                                       centered_path_snr_db=db(centered_path / (thermal * np.sqrt(2))),
                                       nominal_feedback_norm_bound=eta)
                            values = {}
                            thermal_scale = amplitude / thermal
                            effective(row, "thermal", raw_singular * thermal_scale, values)
                            effective(row, "centered_thermal", center_singular * thermal_scale, values)
                            effective(row, "scalar_forecast", template * thermal_scale * centered_path / template_path,
                                      values)
                            effective(row, "first_return_centered", svdvals(short_centered) * thermal_scale, values)
                            effective(row, "tol", svdvals(white(true_j, left, component, thermal)) * amplitude, values)
                            effective(row, "effective", svdvals(white(true_j, left, component, modeled)) * amplitude,
                                      values)
                            first = svdvals(white(short_j, left, component, modeled)) * amplitude
                            series = svdvals(white(geometric_j, left, component, modeled)) * amplitude
                            effective(row, "forecast_first", first, values)
                            effective(row, "forecast_64", series, values)
                            for kind, approximation, error in (("first", first, err_1), ("series", series, err_64)):
                                eps = float(error * full_operator * amplitude / modeled)
                                row[f"{kind}_epsilon_bound"] = eps
                                row[f"{kind}_rank_low"] = count(approximation, 1 + eps)
                                row[f"{kind}_rank_high"] = min(row["count_ceiling"], count(approximation, 1 - eps))
                                if not row[f"{kind}_rank_low"] <= row["effective_rank"] <= row[f"{kind}_rank_high"]:
                                    raise ArithmeticError(f"effective-rank bound violated at {key} ({kind})")
                            if fd_j is not None:
                                effective(row, "maxwell_fd", svdvals(white(fd_j, left, component, modeled)) * amplitude,
                                          values)
                            spectra.update({f"{key}_{name}": values[name] for name in values})
                            rows.append(row)
            print(directory.name, anchor, "link budget,", len(rows), "cells", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "rank_budget.csv", rows)
    save_csv(output / "radiative_paths.csv", atlas)
    save_csv(output / "maxwell_fd.csv", fd_audits)
    save_csv(output / "snr_thresholds.csv", thresholds)
    save_npz(output / "rank_spectra.npz", spectra)
    write_json(output / "rank_receipt.json",
               {"n_rows": len(rows), "fd_audits": len(fd_audits),
                "fd_max_relative_error": max(row["relative_jacobian_error"] for row in fd_audits),
                "series_terms": TERMS, "rms_per_cell": RMS_MATERIAL})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="weak first, then new geometries")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        analyze(args.directories, args.output)


if __name__ == "__main__":
    main()
