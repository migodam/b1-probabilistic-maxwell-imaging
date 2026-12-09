"""Select a physical PEC fixture on empty fields and one development material."""

import argparse
from dataclasses import asdict, replace
import csv
from itertools import product
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.linalg import svdvals
from scipy.optimize import least_squares, root
from threadpoolctl import threadpool_limits

import geometry as g


sys.path.insert(0, str(g.PARENT))
import design
from network import gamma_to_z, load, passive_indices, upper_jac, real_rows, z_to_s


OUT = g.SELECTION.parent


def archive_codes():
    with np.load(g.PARENT / "evidence/legal_3d.npz", allow_pickle=False) as legal:
        return {int(n): (legal[f"p{n}_active"], legal[f"p{n}_code"]) for n in (2, 4)}


def rms(x):
    return float(np.sqrt(np.mean(abs(x)**2)))


def db(value):
    return float(20 * np.log10(max(float(value), np.finfo(float).tiny)))


def path_metrics(scattering, count, codes, *, freq=1., ron=3.5, insertion=1.):
    active, code = codes[count]
    gamma = design.loads(code[:30], frequency=freq, ron=ron, loss=insertion)
    hidden = passive_indices(len(scattering), active)
    sab = scattering[np.ix_(active, hidden)]
    sba = scattering[np.ix_(hidden, active)]
    saa = scattering[np.ix_(active, active)]
    sbb = scattering[np.ix_(hidden, hidden)]
    path = (sab[None] * gamma[:, None]) @ sba
    recurrent = load(scattering, active, gamma)[0] - saa
    denominator = np.eye(len(hidden))[None] - gamma[:, :, None] * sbb
    return dict(launch=db(np.median(abs(sab))), single_channel_return=db(np.median(abs(sab))**2),
                first_return=db(rms(path)), all_return=db(rms(recurrent)),
                differential_return=db(rms(recurrent - recurrent.mean(0))),
                max_feedback_gain=float(svdvals(np.linalg.inv(denominator)).max()),
                min_feedback_sigma=float(svdvals(denominator).min()),
                rms_gamma=rms(gamma))


def network_checks(z):
    s = z_to_s(z)[0]
    defect = np.eye(len(s)) - s.conj().T @ s
    return s, dict(z_reciprocity=float(np.linalg.norm(z-z.T) / np.linalg.norm(z)),
                   s_reciprocity=float(np.linalg.norm(s-s.T) / np.linalg.norm(s)),
                   minimum_hermitian_z=float(np.linalg.eigvalsh((z+z.conj().T)/2)[0]),
                   minimum_power_defect=float(np.linalg.eigvalsh(defect)[0]),
                   maximum_sigma_s=float(svdvals(s)[0]))


def empty_record(geometry, codes):
    start = perf_counter()
    z = g.empty_impedance(geometry=geometry)
    s, qa = network_checks(z)
    name = geometry if isinstance(geometry, str) else geometry.name
    paths = {str(p): path_metrics(s, p, codes) for p in (2, 4)}
    return dict(name=name, geometry=asdict(geometry) if not isinstance(geometry, str) else None,
                empty=qa, paths=paths, seconds=perf_counter()-start), z, s


def geometry_pool():
    apertures = tuple(g.PRESETS[key] for key in ("near_open", "near_shell", "near_axial", "broader_open"))
    rows = list(apertures)
    for original in apertures:
        for gain in (.085, .13, .22, .31, .46, .62):
            for r in (.040, .085):
                rows.append(replace(original, name=f"{original.name}_g{gain:g}_r{r:g}",
                                    transformer_power=gain, series_resistance=r))
    base = g.PRESETS["closed_loaded"]
    for conductivity in (.005, .009, .015, .025, .04, .065):
        for gain in (.04, .10, .20, .34):
            rows.append(replace(base, name=f"closed_l{conductivity:g}_g{gain:g}",
                                conductivity=conductivity, transformer_power=gain))
    return rows


def schur(z, active, gamma):
    rest = passive_indices(len(z), active)
    loads = np.diag(gamma_to_z(gamma))
    return z[np.ix_(active, active)] - z[np.ix_(active, rest)] @ np.linalg.solve(
        z[np.ix_(rest, rest)] + loads, z[np.ix_(rest, active)])


def check_arrangement(row, codes, arrays):
    started = perf_counter()
    geometry = g.Geometry(**g.selection_parameters(row["geometry"]))
    name = geometry.name
    active, code = codes[4]
    gamma = design.loads(code[:20], ron=3.5, loss=1.)
    a, b = tuple(np.triu_indices(len(active)))
    base = g.build(geometry=geometry)
    fine = g.build(geometry=geometry, fine=True)
    xlo = design.material(base, -1)
    xhi = design.material(fine, -1)
    z0, _ = base.forward(np.zeros(base.shape))
    zh0, _ = fine.forward(np.zeros(fine.shape))
    zl, jac = base.forward(xlo, jac=True, audit=True)
    coarse_residual = base.last_audit["relative_state_residual"]
    zh, _ = fine.forward(xhi, audit=True)
    fine_residual = fine.last_audit["relative_state_residual"]
    full, qa12 = network_checks(zh)
    model, _ = z_to_s(zl + zh0 - z0)
    blank, _ = z_to_s(zh0)
    _, s_tangent = z_to_s(zl + zh0 - z0, jac)
    loaded, _ = load(full, active, gamma)
    raw, tangent = load(model, active, gamma, s_tangent)
    blank_wave, _ = load(blank, active, gamma)
    signal = rms((loaded-blank_wave)[:, a, b])
    error_fit = rms((loaded-raw)[:, a, b])
    full_signal = rms((full-blank)[np.triu_indices(len(full))])
    full_error = rms((full-model)[np.triu_indices(len(full))])
    timing = design.time_budget(4, 20, 80)
    std_complex = np.sqrt(2.) * timing["thermal_sigma"]
    singular = svdvals(real_rows(upper_jac(tangent)))
    mode_shift = []
    for freq in (.995, 1.005, 1.12):
        perturbed = g.empty_impedance(freq, geometry=geometry)
        s, q = network_checks(perturbed)
        mode_shift.append(dict(frequency=freq, metrics=path_metrics(s, 4, codes, freq=freq), **q))
    parity = []
    for admittance in gamma[:4]:
        raw_z, _ = base.loaded_volume(xlo, active, gamma_to_z(admittance), audit=True)
        from_s, _ = load(z_to_s(zl)[0], active, admittance)
        parity.append(max(float(np.linalg.norm(raw_z - schur(zl, active, admittance))),
                          float(np.linalg.norm(z_to_s(raw_z)[0] - from_s[0]))))
    arrays.update({f"{name}__{key}": values for key, values in dict(z_empty_coarse=z0, z_empty_fine=zh0,
                   z_dev_coarse=zl, z_dev_fine=zh, z_dev_calibrated=zl+zh0-z0, development_singular_values=singular,
                   wave_dev_fine=loaded, wave_dev_coarse_calibrated=raw).items()})
    return dict(name=name, boundary=geometry.boundary, clearances=base.clearances, n_coarse=base.n, n_fine=fine.n,
                development_signal_rms=signal, relative_nominal_loaded_grid_bias=error_fit/signal,
                loaded_grid_bias_rms=error_fit, full_grid_bias_rms=full_error,
                full_relative_grid_bias=full_error/full_signal,
                loaded_grid_bias_over_80dB_thermal_rms=error_fit/std_complex,
                development_rms_80dB=std_complex,
                passivity_12=qa12, directly_augmented_schur_max_difference=max(parity),
                coarse_state_residual=coarse_residual, fine_state_residual=fine_residual,
                development_jac_rank_numerical=int(np.count_nonzero(singular>1e-10*singular[0])),
                development_jac_rank_noise_only_x_scale1=int(np.count_nonzero(singular>timing["thermal_sigma"])),
                port_frequency_check=mode_shift, seconds=perf_counter()-started)


def write_json(path, obj):
    temp = path.with_suffix(".part.json")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def shortlist(rows, count=3):
    ranked = sorted(rows, key=lambda r: r["paths"]["4"]["differential_return"], reverse=True)
    for family in ("open", "closed"):
        pool = [r for r in ranked if r["geometry"] is not None and r["geometry"]["boundary"] == family
                and -26 <= r["paths"]["4"]["first_return"] <= -12]
        available = sorted({r["geometry"]["conductivity"] for r in pool})
        levels = available if family == "closed" else [g.PRESETS["near_open"].conductivity]
        chosen = []
        for level in levels:
            candidates = [row for row in pool if row["geometry"]["conductivity"] == level]
            if candidates:
                chosen.append(candidates[0])
        if family == "closed":
            ids = np.linspace(0, len(chosen) - 1, min(len(chosen), count)).round().astype(int)
            yield from (chosen[i] for i in ids)
        else:
            yield from pool[:count]


def selection(qualified, empty_rows):
    table = {row["name"]: row for row in empty_rows}
    options = [row for row in qualified if row["passivity_12"]["minimum_power_defect"] > 0
               and row["directly_augmented_schur_max_difference"] < 1e-9]
    if not options:
        raise ValueError("No passive and audited candidate reference-plane model")
    for row in options:
        parent_gain = (table[row["name"]]["paths"]["4"]["first_return"]
                       - table["parent"]["paths"]["4"]["first_return"])
        row["first_return_gain_over_parent_db"] = parent_gain
        shift = row["port_frequency_check"][:2]
        reference = table[row["name"]]["paths"]["4"]["differential_return"]
        loss = min(d["metrics"]["differential_return"] for d in shift) - reference
        row["worst_differential_return_change_over_pm_half_pct_db"] = loss
    regular = [row for row in options if row["first_return_gain_over_parent_db"] >= 10.
               and row["relative_nominal_loaded_grid_bias"] < .20
               and row["worst_differential_return_change_over_pm_half_pct_db"] > -6.]
    if regular:
        winner = min(regular, key=lambda row: (-row["development_jac_rank_noise_only_x_scale1"],
                                                row["loaded_grid_bias_rms"]))
        rule = "first-return improvement ≥10 dB, development cross-grid discrepancy <20% of signal, ±0.5% detune loses <6 dB, select highest development thermal-only Jacobian rank then smallest absolute mismatch"
    else:
        winner = min(options, key=lambda row: row["relative_nominal_loaded_grid_bias"])
        rule = "development quality gate unmet; choose smallest relative loaded model discrepancy for provisional comparison"
    return dict(selected=table[winner["name"]]["geometry"], selection=winner, rule=rule)


def run(out, empty_only):
    started = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    codes = archive_codes()
    rows, arrays = [], {}
    for geometry in ("parent", *geometry_pool()):
        row, z, s = empty_record(geometry, codes)
        rows.append(row)
        arrays[f"{row['name']}__Z_empty"] = z
        arrays[f"{row['name']}__S_empty"] = s
    summary = sorted(rows, key=lambda row: row["paths"]["4"]["differential_return"], reverse=True)
    write_json(out / "geometry_empty.json", {"parent_formula": "first return RMS of S_AB Γ S_BA", "rows": summary})
    for row in summary[:8]:
        print("empty", row["name"], {key: round(row["paths"]["4"][key], 3) for key in ("first_return", "differential_return")}, flush=True)
    if empty_only:
        return
    results = []
    for row in shortlist(rows):
        record = check_arrangement(row, codes, arrays)
        results.append(record)
        write_json(out / "geometry_development.json", {"rows": results})
        print("development", record["name"], "rel mismatch", round(record["relative_nominal_loaded_grid_bias"], 4),
              "jac rank", record["development_jac_rank_noise_only_x_scale1"],
              "seconds", round(record["seconds"], 3), flush=True)
    chosen = selection(results, rows)
    write_json(out / "geometry_selection.json", chosen | {"elapsed_s": perf_counter()-started})
    write_json(out / "geometry_development.json", {"rows": results})
    np.savez_compressed(out / "geometry_scan_arrays.npz", **arrays)
    print("selected", chosen["selected"]["name"], flush=True)


def intrinsic_pole(geometry, mode=(1, 0, 1)):
    """Empty analytic PEC pole for a constant-conductivity homogeneous fill."""
    f2 = np.sum((np.asarray(mode) / geometry.lengths)**2) / 4
    e, sigma = geometry.epsilon_real, geometry.conductivity
    pole = (np.sqrt(4*e*f2 - sigma**2) - 1j*sigma) / (2*e)
    return [float(pole.real), float(pole.imag)], float(pole.real/(-2*pole.imag))


def closed_mode_check(geometry, n):
    pole, q = intrinsic_pole(geometry)
    frequency = pole[0]
    mode = np.array([1, 0, 1])
    box = g._closed_box(geometry, n, frequency, "spectral")
    k = np.pi*mode / box.lengths
    x, _, z = [(np.arange(q) + .5)*h for q, h in zip(box.shape, box.spacing)]
    source = np.zeros(box.shape + (3,))
    source[..., 1] = np.sin(k[0] * x)[:, None, None] * np.sin(k[2] * z)[None, None, :]
    window = np.prod(np.sinc(k*box.spacing/(2*np.pi))**2)
    multiplier = 1j*box.omega*window/(np.dot(k, k) - box.omega**2*box.epsilon_b)
    actual = box.apply(source)
    expected = multiplier * source
    return dict(grid=n, relative_mode_error=float(np.linalg.norm(actual - expected)/np.linalg.norm(expected)),
                tracked_mode=mode.tolist(), analytic_frequency=pole, unloaded_intrinsic_q=q)


def loaded_pole_fit(frequency, scattering, center, active):
    """Fit an operational one-pole complex S_AB line, including a smooth baseline."""
    keep = abs(frequency-center) <= .022
    x = frequency[keep] - center
    hidden = passive_indices(scattering.shape[-1], active)
    y = scattering[keep][:, active][:, :, hidden].reshape(len(x), -1)
    spread = np.linalg.norm(y - y.mean(0))

    def fit_columns(p, residual=True):
        design = np.column_stack((np.ones_like(x), x, 1/(x-p[0]+1j*np.exp(p[1]))))
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        error = design @ coefficients - y
        if residual:
            return np.r_[error.real.ravel(), error.imag.ravel()] / max(spread, 1e-20)
        return error, coefficients

    options = [least_squares(fit_columns, [offset, np.log(width)],
               bounds=([-0.022, np.log(1e-4)], [.022, np.log(.08)]), max_nfev=60)
               for offset, width in product((-.01, 0., .01), (.004, .012, .030))]
    best = min(options, key=lambda item: item.cost)
    offset, logarithm = best.x
    pole_width = np.exp(logarithm)
    error, coefficients = fit_columns(best.x, residual=False)
    norm_error = float(np.linalg.norm(error) / spread)
    span = max(abs(offset)+pole_width, pole_width)
    reliable = bool(best.success and norm_error <= .10 and span < .022 and pole_width > .001)
    return dict(fit_relative_band_variation_error=norm_error, fit_pole_real=float(center + offset),
                fit_pole_imag=float(-pole_width), operational_loaded_q=float((center + offset)/(2*pole_width))
                if reliable else None,
                fit_within_resolved_linewidth=reliable,
                residue_norm=float(np.linalg.norm(coefficients[-1])), samples=int(len(x)))


def scan_q(out):
    codes = archive_codes()
    samples = []
    checks, loaded = [], []
    for conductivity in (.005, .009, .015, .025, .04, .065):
        geom = replace(g.PRESETS["closed_loaded"], name=f"Q_loss_{conductivity:g}", conductivity=conductivity)
        pole, q = intrinsic_pole(geom)
        checks.extend(dict(name=geom.name, **closed_mode_check(geom, n)) for n in (6, 12))
        freqs = np.unique(np.r_[.97, .98, 1., 1.02, 1.04, 1.12,
                                pole[0]+np.linspace(-.022, .022, 23)])
        effective_s = []
        for freq in freqs:
            z = g.empty_impedance(float(freq), geometry=geom)
            s, physics = network_checks(z)
            effective_s.append(s)
            paths = path_metrics(s, 4, codes, freq=float(freq))
            samples.append(dict(name=geom.name, frequency=float(freq), conductivity=conductivity,
                                unloaded_intrinsic_q=q, pole_real=pole[0], pole_imag=pole[1], **paths, **physics))
        line = loaded_pole_fit(freqs, np.stack(effective_s), pole[0], codes[4][0])
        loaded.append(dict(name=geom.name, intrinsic_material_loss_q=q,
                           definition="all twelve terminal power waves, other ports matched", **line))
    with (out / "geometry_q_window.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    write_json(out / "geometry_cavity_modes.json", {"mode_audits": checks, "loaded_line_shape": loaded})


def dual_matching_scan(out):
    codes = archive_codes()
    rows = []
    for layout, q, gain, pole in product(("near_open", "near_shell", "near_axial", "broader_open"),
                                         (60, 90, 120, 150, 200, 250),
                                         (.08, .12, .16, .20, .24, .32),
                                         (1.045, 1.052, 1.0583, 1.064, 1.072)):
        geometry = replace(g.PRESETS[layout], match_secondary=1.12, matching_q=q,
                           matching_pole=pole, transformer_power=gain, series_resistance=.04)
        row = dict(layout=layout, matching_q=q, gain=gain, pole=pole)
        for label, f in (("train", 1.), ("H2", 1.12)):
            s, qa = network_checks(g.empty_impedance(f, geometry=geometry))
            d = path_metrics(s, 4, codes, freq=f)
            row.update({f"{label}_{k}": value for k, value in (d | qa).items()})
        row["worst_band_first_return"] = min(row["train_first_return"], row["H2_first_return"])
        rows.append(row)
    rows.sort(key=lambda row: row["worst_band_first_return"], reverse=True)
    with (out / "geometry_dual_matching.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    geometry = g.PRESETS["dual_broad_q150"]
    band = []
    for freq in (.995, 1., 1.005, geometry.matching_pole, 1.115, 1.12, 1.125):
        z = g.empty_impedance(freq, holdout=True, geometry=geometry)
        _, qa = network_checks(z)
        s12 = z_to_s(z[:12, :12])[0]
        band.append(dict(frequency=freq, wave_14=qa, path_12=path_metrics(s12, 4, codes, freq=freq)))
    selected = dict(rule="Choose the best worstband first return within the Q≤150 comparison cap",
                    selected=asdict(geometry), circuit=g.matching_components(geometry, holdout=True), bands=band)
    write_json(out / "geometry_dual_matching_selection.json", selected)


def scan_modal_candidates(out):
    codes = archive_codes()
    rows, rejected = [], []
    for epsilon, conductivity in product((1., 1.015, 1.03, 1.05), (.003,.005,.009,.015,.025,.04)):
        form = replace(g.PRESETS["closed_modal_sharp"], epsilon_real=epsilon,
                       conductivity=conductivity, modal_feed_density=65)
        freqs = (.995, 1., 1.005, 1.12)
        radiation = {f:g.closed_modal_radiation(form, f) for f in freqs}
        for gain, q in product((.020,.035,.055,.080,.10,.16), (0,100,150,200)):
            geometry = replace(form, transformer_power=gain, match_secondary=1.12 if q else 0.,
                               matching_q=float(q or 150), matching_pole=1.052)
            row = dict(epsilon_real=epsilon, conductivity=conductivity, gain=gain, dual_q=q)
            try:
                for freq in freqs:
                    z = g._tuning(gain*radiation[freq], gain*radiation[1.], freq, geometry,
                                  gain*radiation[1.12] if q else None)
                    s, qa = network_checks(z)
                    metrics = path_metrics(s, 4, codes, freq=freq)
                    row[f"first_return_f{freq}"] = metrics["first_return"]
                    row[f"differential_return_f{freq}"] = metrics["differential_return"]
                    row[f"power_defect_f{freq}"] = qa["minimum_power_defect"]
            except ValueError as exc:
                rejected.append(row | {"reason":str(exc)})
                continue
            rows.append(row)
        print("closed modal prescreen", epsilon, conductivity, flush=True)
    with (out / "closed_modal_prescreen.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    single = sorted((r for r in rows if r["dual_q"] == 0), key=lambda r:r["first_return_f1.0"], reverse=True)
    dual = sorted((r for r in rows if r["dual_q"] > 0), key=lambda r:min(r["first_return_f1.0"],
                  r["first_return_f1.12"]), reverse=True)
    write_json(out / "closed_modal_prescreen.json", {"single_best":single[:20], "dual_best":dual[:20],
                                                     "passive_matching_rejections":rejected})


def certified_loaded_pole(geometry, mode=(1,0,1)):
    """Track an actual loaded S pole after removing the intrinsic rank-one pole."""
    tracked = np.asarray(mode)
    if np.count_nonzero(tracked) != 2:
        raise ValueError("Choose a singly polarized cavity mode")
    intrinsic, q = intrinsic_pole(geometry, mode)
    k2 = np.sum((np.pi*tracked/geometry.lengths)**2)
    kz, _, profiles, _ = g._modal_aperture_profiles(geometry.sites, geometry.aperture_side,
             geometry.polarizations, geometry.lengths, geometry.modal_feed_density, False)
    at = np.flatnonzero(np.all(np.isclose(kz, np.pi*tracked/geometry.lengths), axis=1)).item()
    b = profiles[at]
    z1 = g.closed_modal_radiation(geometry, 1., density=geometry.tuner_modal_density)
    z2 = (g.closed_modal_radiation(geometry, geometry.match_secondary, density=geometry.tuner_modal_density)
          if geometry.match_secondary else None)
    ident = np.eye(len(b))
    rows = []
    guess = np.asarray(intrinsic)
    for fraction in (.01,.05,.15,.30,.55,.80,1.):
        gain = geometry.transformer_power*fraction

        def unloaded_excluded(f):
            now = g.closed_modal_radiation(geometry, f, omit=mode)
            return g._tuning(gain*now, gain*z1, f, geometry, gain*z2 if z2 is not None else None)

        def equation(value):
            f = complex(*value)
            omega = 2*np.pi*f
            kb2 = (2*np.pi)**2*(geometry.epsilon_real*f*f+1j*geometry.conductivity*f)
            reaction = b @ np.linalg.solve(unloaded_excluded(f)+ident, b)
            z = k2 - kb2 - gain*1j*omega*reaction
            return [z.real, z.imag]

        answer = root(equation, guess, tol=1e-9)
        residue = float(np.linalg.norm(equation(answer.x)))
        success = residue < 1e-8 and answer.x[1] < 0
        rows.append(dict(fraction=fraction, pole=answer.x.tolist(), residual=residue, success=bool(success)))
        if not success:
            break
        guess = answer.x
    success = len(rows) == 7 and rows[-1]["success"]
    pole = complex(*guess)
    normalized_witness = None
    if success:
        gain = geometry.transformer_power
        full = g._tuning(gain*g.closed_modal_radiation(geometry, pole), gain*z1, pole, geometry,
                         gain*z2 if z2 is not None else None)
        sv = svdvals(full+ident)
        normalized_witness = float(sv[-1]/sv[0])
        success = normalized_witness < 1e-8
    return dict(mode=list(mode), intrinsic_pole=intrinsic, intrinsic_q=q,
                exact_matched_ports_loaded_pole=[float(pole.real),float(pole.imag)] if success else None,
                exact_matched_ports_loaded_q=(-pole.real/(2*pole.imag)) if success else None,
                normalized_full_impedance_pole_witness=normalized_witness, continuation=rows)


def modal_poles(out):
    rows = []
    for name in ("closed_modal_sharp","closed_modal_balanced","closed_modal_dual"):
        setting = g.PRESETS[name]
        geometry = replace(setting, modal_feed_density=65)
        for mode in ((1,0,1),(1,1,0),(0,1,1)):
            pole = certified_loaded_pole(geometry, mode=mode)
            rows.append(dict(name=name, modal_density=65, tuning_density=geometry.tuner_modal_density, **pole))
            print(name, mode, pole["exact_matched_ports_loaded_q"], flush=True)
    write_json(out/"closed_modal_loaded_poles.json", {"rows":rows})


def loss_gram(model):
    bare = g.closed_modal_radiation(model.geometry, model.frequency, holdout=model.ports == 14)
    coupling = -model.voxel*np.sqrt(model.gain)*model._b
    energy = np.block([[-model.voxel*model._g, coupling],
                       [coupling.T, model.gain*bare]])
    hermitian = (energy+energy.conj().T)/2
    values = np.linalg.eigvalsh(hermitian)
    return dict(minimum=float(values[0]), maximum=float(values[-1]), states=len(values),
                relative_reciprocity=float(np.linalg.norm(energy-energy.T)/np.linalg.norm(energy)))


def direct_modal_entries(model):
    """Audit cube and aperture FFT blocks against direct continuum mode sums."""
    form = model.geometry
    k, k2, source, polarization = g._modal_aperture_profiles(form.sites, form.aperture_side,
                    form.polarizations, form.lengths, form.modal_feed_density, False)
    origin = g.CENTER - np.asarray(form.lengths)/2
    normalization = np.sqrt(np.prod(np.where(k==0, 1., 2.)/form.lengths, axis=1))
    volume_average = np.prod(np.sinc(k*g.WIDTH/model.n/(2*np.pi)), axis=1)
    prefactor = normalization*volume_average
    omega = 2*np.pi*model.frequency
    kb2 = omega**2*(form.epsilon_real + 1j*form.conductivity/model.frequency)
    multiplier = 1j*omega/(k2-kb2)
    points = model.grid.reshape(-1,3)

    def projected(cell, component):
        phase = k*(points[cell]-origin)
        basis = np.sin(phase)
        basis[:,component] = np.cos(phase[:,component])
        return prefactor*basis.prod(axis=1)

    def interaction(i,j):
        return multiplier*(float(i==j)-k[:,i]*k[:,j]/kb2)

    errors = {}
    for a,b,i,j in ((0,2,0,0),(1,11,0,2),(10,12,1,0),(50,77,2,2),(11,11,1,0)):
        exact = model.voxel*(projected(a,i)*interaction(i,j))@projected(b,j)
        errors[f"G_{a}_{b}_{i}_{j}"] = float(abs(exact-model._g[3*a+i,3*b+j]))
    for a,i,p in ((0,1,0),(15,0,1),(14,2,7),(123,1,8)):
        exact = (projected(a,i)*interaction(i,polarization[p]))@source[:,p]
        errors[f"B_{a}_{i}_{p}"] = float(abs(exact-model._b[3*a+i,p]))
    return errors


def repaired_development(out):
    """One exposed development phantom used to compare predeclared repairs."""
    codes, rows = archive_codes(), []
    for name in ("closed_modal_sharp", "closed_modal_dual"):
        fixture = g.build(geometry=name)
        x = design.material(fixture, -1)
        z, derivative = fixture.forward(x, jac=True, audit=True)
        scattering, tangent = z_to_s(z, derivative)
        ranks = {}
        for count in (2,4):
            active, words = codes[count]
            gamma = design.loads(words[:20], ron=3.5, loss=1.)
            _, observed_tangent = load(scattering, active, gamma, tangent)
            singular = svdvals(real_rows(upper_jac(observed_tangent)))
            timing = design.time_budget(count, 20, 80)
            ranks[count] = dict(fit_condition_time=timing,
                                numerical=int(np.count_nonzero(singular>1e-10*singular[0])),
                                thermal_80dB=int(np.count_nonzero(singular>timing["thermal_sigma"])),
                                smax=float(singular[0]))
        rows.append(dict(geometry=name, development_pixel_tangent=ranks,
                         joint_volume_aperture_radiative_loss_Gram=loss_gram(fixture),
                         direct_modal_entry_absolute_errors=direct_modal_entries(fixture)))
    write_json(out/"geometry_repaired_development.json", {"rows":rows})


def audit_selected(out, explicit=None):
    if explicit is None:
        selected = json.loads((out / "geometry_selection.json").read_text())["selected"]
        geometry = g.Geometry(**g.selection_parameters(selected))
        prefix = "geometry_selected_validation"
    else:
        geometry = g.active_geometry(explicit)
        selected = asdict(geometry)
        prefix = f"geometry_{geometry.name}_validation"
    cases = (-2, -1, *range(6))
    stages = (("coarse12", 1., False, False, "spectral"),
              ("fine12", 1., True, False, "spectral"),
              ("H1", 1., True, True, "spectral"), ("H2", 1.12, True, False, "spectral"))
    if geometry.modal_feed_density:
        stages += (("independent", 1., True, False, "higher modal cutoff"),)
    elif geometry.boundary == "closed":
        stages += (("independent", 1., True, False, "yee"),)
    else:
        stages += (("independent", 1., 12, False, "spectral"),)
    physical, arrays = {}, {}
    codes = archive_codes()
    started = perf_counter()
    for stage, f, fine, ho, engine in stages:
        variant = geometry
        if engine == "higher modal cutoff":
            variant = replace(geometry, modal_feed_density=135)
            engine = "spectral"
        model = g.build(f, fine=fine, holdout=ho, geometry=variant, engine=engine)
        report, datasets, materials = [], [], []
        for case in cases:
            x = np.zeros(model.shape) if case == -2 else design.material(model, case)
            z, _ = model.forward(x, audit=True)
            s, qa = network_checks(z)
            row = {"case":case, "grid":model.n, "model":model.discretization, "full_ports":len(z),
                   **qa, **model.last_audit}
            native_s = z_to_s(z[:12, :12])[0] if len(s) > 12 else s
            row["paths"] = {str(n): path_metrics(native_s, n, codes, freq=f) for n in (2, 4)}
            report.append(row)
            datasets.append(z)
            materials.append(x)
        arrays[stage + "_Z"] = np.stack(datasets)
        arrays[stage + "_material"] = np.stack(materials)
        arrays[stage + "_axes"] = np.stack(model.axes)
        phase = dict(rows=report, sampling_resolution=model.n, setup_seconds=model.setup_seconds,
                     location=model.port_sites.tolist(), polarizations=model.port_polarizations.tolist(),
                     modal_density=variant.modal_feed_density)
        if stage == "coarse12":
            active, patterns = codes[4]
            waves = design.loads(patterns[:4], ron=3.5, loss=1.)
            differences = []
            dev_x = materials[1]
            for gamma in waves:
                direct_z, _ = model.loaded_volume(dev_x, active, gamma_to_z(gamma))
                schur_z = schur(datasets[1], active, gamma)
                differences.append(float(np.linalg.norm(direct_z-schur_z)/np.linalg.norm(schur_z)))
            phase["direct_augmented_vs_impedance_Schur_relative"] = differences
            if variant.modal_feed_density:
                phase["joint_volume_aperture_radiative_loss_Gram"] = loss_gram(model)
                phase["direct_modal_entry_absolute_errors"] = direct_modal_entries(model)
        physical[stage] = phase
        print("audit", stage, "n", model.n, "min defect", min(row["minimum_power_defect"] for row in report), flush=True)
    zc, zf, zi = [arrays[key + "_Z"] for key in ("coarse12", "fine12", "independent")]
    h1 = arrays["H1_Z"]
    principal_error = float(np.max(abs(h1[:, :12, :12]-zf)))
    if principal_error > 1e-10:
        raise ArithmeticError("Adding open H1 probes changed the original port block")
    gamma = design.loads(codes[4][1][:20], ron=3.5, loss=1.)
    active = codes[4][0]
    truth_grid = []
    for i, case in enumerate(cases[1:], start=1):
        s_base = z_to_s(zf[0])[0]
        s_f, s_c, s_i = [z_to_s(z)[0] for z in (zf[i], zc[i]+zf[0]-zc[0], zi[i]+zf[0]-zi[0])]
        waves = [load(s, active, gamma)[0] for s in (s_base, s_f, s_c, s_i)]
        base, observed, inverse, audit = waves
        signal = rms(observed - base)
        truth_grid.append(dict(case=case, fine_target_signal=signal, coarse_to_fine_calibrated_rms=rms(inverse-observed),
                               independent_to_fine_calibrated_rms=rms(audit-observed),
                               coarse_to_fine_rel=rms(inverse-observed)/signal,
                               independent_to_fine_rel=rms(audit-observed)/signal))
    calibration = {"actual_first_12_Z_in_H1_max_difference":principal_error,
                   "same_physical_material_grid_bias":truth_grid}
    circuit = g.matching_components(geometry, holdout=True) if geometry.match_secondary else None
    write_json(out / f"{prefix}.json", dict(geometry=selected, validation=physical, circuit=circuit,
                                  arrays=list(arrays), case_order=list(cases), calibration=calibration,
                                  seconds=perf_counter()-started))
    arrays["cases"] = np.array(cases)
    np.savez_compressed(out / f"{prefix}.npz", **arrays)


def plot_physical_audit(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(name):
        return json.loads((out/(name+".json")).read_text())

    def paths(name, stage):
        return read(name)["validation"][stage]["rows"][0]["paths"]["4"]["first_return"]

    parent = next(r for r in read("geometry_empty")["rows"] if r["name"]=="parent")
    proc = "geometry_selected_validation"
    failed = "geometry_closed_balanced_validation"
    sharp = "geometry_closed_modal_sharp_validation"
    dual = "geometry_closed_modal_dual_validation"
    data = (("Parent open PEC", parent["paths"]["4"]["first_return"], None),
            ("Compact open PEC", paths(proc,"fine12"), paths(proc,"H2")),
            ("Original closed / coarse", paths(failed,"coarse12"), None),
            ("Original closed / refined", paths(failed,"fine12"), paths(failed,"H2")),
            ("Modal closed / one band", paths(sharp,"fine12"), paths(sharp,"H2")),
            ("Modal closed / dual band", paths(dual,"fine12"), paths(dual,"H2")))
    fig, (left,right)=plt.subplots(1,2,figsize=(10.2,4.2), layout="constrained",
                                  gridspec_kw={"width_ratios":(1.66,1.)})
    left.axvspan(-25,-15,color="#e5efed",zorder=0)
    for idx, (label, science, hold) in enumerate(data):
        if hold is not None:
            left.plot([hold,science],[idx,idx],color="#b8c5cc",linewidth=1.2,zorder=2)
            left.scatter(hold,idx,color="#d88537",marker="D",s=35,zorder=4,
                         label="H2, $f/f_0=1.12$" if idx==1 else None)
        left.scatter(science,idx,color="#247f81",s=49,zorder=5,
                     label="Training, $f/f_0=1$" if idx==0 else None)
    left.set_yticks(np.arange(len(data)),[r[0] for r in data])
    left.set_ylim(len(data)-.45,-.55)
    left.set_xlim(-90,-13)
    left.set_xlabel("Empty coherent first-return RMS (dB)")
    left.legend(loc="lower left",fontsize=8,frameon=False)
    colors=("#536c87","#288887","#d17f36")
    order=("closed_modal_balanced","closed_modal_sharp","closed_modal_dual")
    labels=("Higher loss","Low loss","Dual band")
    rows=read("closed_modal_loaded_poles")["rows"]
    for i, (name,label,color) in enumerate(zip(order,labels,colors)):
        items=[r for r in rows if r["name"]==name]
        x=np.arange(len(items))+i*.24-.24
        loaded=[r["exact_matched_ports_loaded_q"] for r in items]
        right.bar(x,loaded,width=.2,color=color,label=label)
        right.scatter(x,[r["intrinsic_q"] for r in items],linewidth=1.,facecolor="white",edgecolor=color,
                      marker="o",s=22,zorder=4, label="Intrinsic Q" if i==0 else None)
    right.set_xticks((0,1,2),("(1,0,1)","(1,1,0)","(0,1,1)"))
    right.set_xlabel("Closed PEC mode indices")
    right.set_ylabel("Pole Q")
    right.legend(loc="lower left",bbox_to_anchor=(0,1.004),fontsize=8,frameon=False,ncol=2)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x" if ax is left else "y",alpha=.16)
    target=g.HERE/"figures"/"geometry_physical_audit.png"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target,dpi=180,facecolor="white")
    plt.close(fig)


def audit_fine_mesh(out):
    """Hold the physical circuit and modal cutoff fixed on a 12→18 spatial replay."""
    preset = g.PRESETS["closed_modal_dual"]
    src = out/"geometry_closed_modal_dual_validation.npz"
    with np.load(src, allow_pickle=False) as source:
        z12, cases = source["fine12_Z"], source["cases"]
    fixture = g.build(1., fine=18, geometry=preset)
    active, patterns = archive_codes()[4]
    gamma = design.loads(patterns[:20], ron=3.5, loss=1.)
    rng = (0, 1, 3)
    selected = (-2, -1, *rng)
    recovered, rows = {}, []
    for case in selected:
        x = np.zeros(fixture.shape) if case == -2 else design.material(fixture, case)
        z, _ = fixture.forward(x, audit=True)
        recovered[case] = z
        print("mesh 18",case,fixture.last_audit["seconds"],flush=True)
        if case == -2:
            continue
        old = z12[np.flatnonzero(cases==case).item()]
        ref = z_to_s(z)[0]
        approximate = z_to_s(old+recovered[-2]-z12[0])[0]
        blank = z_to_s(recovered[-2])[0]
        waves = [load(p,active,gamma)[0] for p in (ref,approximate,blank)]
        delta, signal = rms(waves[0]-waves[1]), rms(waves[0]-waves[2])
        rows.append(dict(case=case, grid_calibrated_rel=delta/signal, grid_calibrated_rms=delta,
                         signal_rms=signal, **fixture.last_audit, **network_checks(z)[1]))
    write_json(out/"closed_modal_dual_spatial_validation.json", {"cases":rows,"modal_density":100,
               "coarse":12,"refined":18,"role":"fixed geometry, additional post-freeze volume refinement"})
    np.savez_compressed(out/"closed_modal_dual_spatial_validation.npz", cases=np.array(selected),
                        Z18=np.stack([recovered[case] for case in selected]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--empty-only", action="store_true")
    parser.add_argument("--q-window", action="store_true")
    parser.add_argument("--validate-selected", action="store_true")
    parser.add_argument("--dual-match-window", action="store_true")
    parser.add_argument("--closed-modal-window", action="store_true")
    parser.add_argument("--closed-modal-poles", action="store_true")
    parser.add_argument("--repaired-development", action="store_true")
    parser.add_argument("--figure", action="store_true")
    parser.add_argument("--fine-mesh-audit", action="store_true")
    parser.add_argument("--geometry", choices=sorted(g.PRESETS))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        args.out.mkdir(parents=True, exist_ok=True)
        if args.q_window:
            scan_q(args.out)
        elif args.validate_selected:
            audit_selected(args.out, args.geometry)
        elif args.dual_match_window:
            dual_matching_scan(args.out)
        elif args.closed_modal_window:
            scan_modal_candidates(args.out)
        elif args.closed_modal_poles:
            modal_poles(args.out)
        elif args.repaired_development:
            repaired_development(args.out)
        elif args.figure:
            plot_physical_audit(args.out)
        elif args.fine_mesh_audit:
            audit_fine_mesh(args.out)
        else:
            run(args.out, args.empty_only)
