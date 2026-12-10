"""Empty-fixture Q, layout and passive three-state load scan for Port–Maxwell V7."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy.linalg import cholesky, svd, svdvals
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V61 = HERE.parent / "port_maxwell_highq_parasitic_20261209"
PARENT = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
ARTIFACT = ROOT / ".artifacts" / HERE.name
EVIDENCE = HERE / "evidence"
sys.path.extend((str(V61), str(PARENT)))

import design as v61_design
import geometry as v61_geometry
from network import load, passive_indices, real_rows, upper, upper_jac, z_to_s

ACTIVE = np.array([1, 4, 7, 8])
HIDDEN = passive_indices(12, ACTIVE)
Q_VALUES = (15, 30, 50, 80, 120, 150, 250)
CLOSED_ASPECTS = {
    "v61": (.80, .72, .64),
    "long_x": (.88, .64, .56),
    "long_y": (.72, .80, .56),
    "crowded": (1.12, 1.04, .56),
}
LAYOUT_NAMES = ("legacy", "shell", "broad")
LOAD_OPTIONS = tuple(product((-25., 0., 25.), repeat=3))
ORIGINAL_LOAD = (0., 0., 0.)
K = 20
TRAIN = 1.
PHASE_DEGREES = 1.
AMPLITUDE_FRACTION = .005
MATERIAL_AMPLITUDE = .10 * np.sqrt(6**3)
RON = 2.
FEED_LOSS = 1.
SELECTION_TIE = 1e-10
SNRS = (70, 80)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def geometry_kwargs(config):
    return v61_geometry.selection_parameters(config)


def load_variant(design, grid=6, frequency=1., holdout=False):
    """Make a nonlinear V6.1 fixture with this V7 design and a specified cubical grid."""
    setting = v61_geometry.Geometry(**geometry_kwargs(design["geometry"]))
    return v61_geometry.build(frequency, fine=grid, holdout=holdout, geometry=setting)


def switch_gamma(codes, frequency=1., state_series_reactance_ohm_at_3ghz=ORIGINAL_LOAD,
                 tolerance=None, phase_degrees=None, amplitude_fraction=None):
    """Same PIN RLC circuit with one optional passive series reactance per state.

    Positive X at 3 GHz is a series capacitor, negative X a series inductor,
    in the inherited exp(-i ω t) convention. Phase and amplitude factors, when
    supplied, have shape (hidden ports, 3 states).
    """
    codes = np.asarray(codes, dtype=int)
    base = v61_design.loads(codes, frequency=frequency, ron=RON, loss=0., tolerance=tolerance)
    nominal_x = np.asarray(state_series_reactance_ohm_at_3ghz, dtype=float)
    if np.any(nominal_x):
        impedance = 50 * (1 + base) / (1 - base)
        reactance = np.minimum(nominal_x, 0) * frequency + np.maximum(nominal_x, 0) / frequency
        impedance += 1j * reactance[codes]
        base = (impedance - 50) / (impedance + 50)
    ports = np.arange(codes.shape[1])[None, :]
    if phase_degrees is not None:
        base *= np.exp(1j * np.deg2rad(np.asarray(phase_degrees)[ports, codes]))
    if amplitude_fraction is not None:
        base *= 1 + np.asarray(amplitude_fraction)[ports, codes]
    return base * 10.**(-FEED_LOSS / 10.)


def loaded_jacobian(s, js, gamma, active=ACTIVE):
    wave, derivative = load(s, active, gamma, js)
    return wave, real_rows(upper_jac(derivative))


def switch_uncertainty_columns(s, codes, gamma, phase_degrees=PHASE_DEGREES,
                               amplitude_fraction=AMPLITUDE_FRACTION, active=ACTIVE):
    """Real correlated noise columns from analytic per-port/state load tangents.

    gamma is (K, N_hidden), aligned with integer codes. Each uniform error
    persists for every occurrence of the same physical port and three-state branch.
    """
    codes = np.asarray(codes, dtype=int)
    hidden = passive_indices(len(s), active)
    receiver, source = np.triu_indices(len(active))
    sbb = s[np.ix_(hidden, hidden)]
    sba = s[np.ix_(hidden, active)]
    factors = np.linalg.solve(
        np.eye(len(hidden)) - sbb[None, :, :] * gamma[:, None, :],
        np.broadcast_to(sba, (len(gamma), *sba.shape)),
    )
    d_wave = factors[:, :, receiver] * factors[:, :, source]
    tangent = d_wave.transpose(0, 2, 1) * gamma[:, None, :]
    state = (codes[..., None] == np.arange(3))
    tangent = (tangent[..., None] * state[:, None]).reshape(len(codes), len(receiver), -1)
    d_amp = tangent * (amplitude_fraction / np.sqrt(3.))
    d_phase = 1j * tangent * (np.deg2rad(phase_degrees) / np.sqrt(3.))
    return real_rows(np.concatenate((d_amp, d_phase), axis=-1))


def empty_fixture(setting):
    """Exact empty tangent on the V6.1 discretization, skipping the unused volume Green."""
    v61_geometry._geometry_check(setting)
    n = 6
    h = v61_geometry.WIDTH / n
    if setting.boundary == "closed":
        z, b, _ = v61_geometry._modal_galerkin(setting, n, TRAIN, False, volume=False)
    else:
        sites, station, pol = v61_geometry._port_layout(setting, False)
        offsets = (np.arange(n) - (n - 1) / 2) * h
        coords = np.stack(np.meshgrid(*(offsets + c for c in v61_geometry.CENTER),
                                      indexing="ij"), axis=-1)
        pilot = v61_geometry.open_pilot(TRAIN, setting.conductivity)
        field = pilot.background_green(coords.reshape(-1, 3), sites, h,
                                       setting.aperture_side, 5, True)
        b = field[:, station, :, pol].transpose(1, 2, 0).reshape(3*n**3, 12)
        z = v61_geometry._open_feed(setting, TRAIN, False)
    incident = b.reshape(-1, 3, 12)
    jz = (2j * np.pi * TRAIN * setting.transformer_power * h**3
          * np.einsum("mci,mcj->ijm", incident, incident))
    return z, jz


def rms(value):
    return float(np.sqrt(np.mean(abs(value)**2)))


def db(value):
    return float(20 * np.log10(max(float(value), np.finfo(float).tiny)))


def thermal_sigma(snr):
    return v61_design.time_budget(len(ACTIVE), K, snr)["thermal_sigma"]


def covariance_subspace(w):
    u, s, _ = svd(w, full_matrices=False, check_finite=False)
    keep = s > 1e-15
    return u[:, keep], s[keep]


def whiten(j, u, s, sigma):
    change = 1 / np.hypot(1., s / sigma) - 1.
    return (j + u @ (change[:, None] * (u.T @ j))) / sigma


def phi(j):
    precision = j.T @ j
    precision.flat[::len(precision)+1] += 1
    return float(2 * np.log(np.diag(cholesky(precision, lower=True, check_finite=False))).sum())


def spectrum_fields(result, spectra, name, singular_values):
    result[f"{name}_phi"] = float(np.log1p(singular_values**2).sum())
    result[f"{name}_rank"] = int(np.count_nonzero(singular_values >= 1))
    result[f"{name}_max_singular"] = float(singular_values[0])
    spectra[name] = singular_values


def evaluate_load(s, js, codes, x, detailed=False):
    gamma = switch_gamma(codes, state_series_reactance_ohm_at_3ghz=x)
    waves, j = loaded_jacobian(s, js, gamma)
    j *= MATERIAL_AMPLITUDE
    w = switch_uncertainty_columns(s, codes, gamma)
    u, singular = covariance_subspace(w)
    if detailed:
        # Covariance has the same amplitude floor at both phase sensitivity endpoints.
        u_low, s_low = covariance_subspace(switch_uncertainty_columns(s, codes, gamma, phase_degrees=0.))
        u_high, s_high = covariance_subspace(switch_uncertainty_columns(s, codes, gamma, phase_degrees=2.))
    record = {}
    spectra = {}
    for snr in SNRS:
        sigma = thermal_sigma(snr)
        primary = whiten(j, u, singular, sigma)
        record[f"switch_{snr}_phi"] = phi(primary)
        if detailed:
            thermal = svdvals(j / sigma, check_finite=False)
            for label, values in (("thermal", thermal),
                                  ("switch", svdvals(primary, check_finite=False)),
                                  ("phase0", svdvals(whiten(j, u_low, s_low, sigma), check_finite=False)),
                                  ("phase2", svdvals(whiten(j, u_high, s_high, sigma), check_finite=False))):
                spectrum_fields(record, spectra, f"{label}_{snr}", values)
    record["phi_sum_70_80"] = sum(record[f"switch_{snr}_phi"] for snr in SNRS)
    if detailed:
        centered = waves - waves.mean(axis=0)
        sab = s[np.ix_(ACTIVE, HIDDEN)]
        saa = s[np.ix_(ACTIVE, ACTIVE)]
        first = (sab[None] * gamma[:, None]) @ sab.T
        recirculation = np.eye(len(HIDDEN)) - gamma[:, :, None] * s[np.ix_(HIDDEN, HIDDEN)]
        actual_margin = np.linalg.eigvalsh(np.eye(len(ACTIVE)) - waves.conj().swapaxes(-1, -2) @ waves)
        record.update(
            echo_rms=rms(centered), echo_db=db(rms(centered)), echo_unique_rms=rms(upper(centered)),
            all_return_rms=rms(waves - saa), first_return_rms=rms(first),
            accessible_to_hidden_median_rms=float(np.median(abs(sab))),
            max_gamma=float(np.max(abs(gamma))), min_loaded_passivity=float(np.min(actual_margin)),
            min_feedback_singular=float(np.min(np.linalg.svd(recirculation, compute_uv=False))),
            correlated_switch_rank=int(len(singular)),
            phase_min_separation_degrees=float(np.min(phase_separations(gamma, codes))),
        )
        if record["max_gamma"] >= 1 or record["min_loaded_passivity"] < -1e-10:
            raise ArithmeticError("A scanned switched termination is outside the passive set")
    return record, spectra


def phase_separations(gamma, codes):
    states = [gamma[np.argwhere(codes[:, p] == state)[0, 0], p]
              for p in range(codes.shape[1]) for state in range(3)]
    phases = np.asarray(states).reshape(-1, 3)
    first, second = np.triu_indices(3, 1)
    return np.abs(np.rad2deg(np.angle(phases[:, first] / phases[:, second])))


def modal_overlap(setting):
    if setting.boundary == "open":
        return {}
    lengths = np.asarray(setting.lengths)
    eps = setting.epsilon_real
    sigma = setting.conductivity
    radius = .20
    upper_mode = np.ceil(2 * (TRAIN + radius) * lengths * np.sqrt(eps)).astype(int)
    indices = np.array(list(product(*(range(value+1) for value in upper_mode))))
    nonzero = np.count_nonzero(indices, axis=1)
    keep = nonzero >= 2
    indices, multiplicity = indices[keep], nonzero[keep] - 1
    squared = np.sum((indices / lengths)**2, axis=1) / 4.
    frequency = np.sqrt(4 * eps * squared - sigma**2) / (2 * eps)
    local = abs(frequency - TRAIN) <= radius
    freq, mult, mode = frequency[local], multiplicity[local], indices[local]
    nearest = np.argmin(abs(freq - TRAIN))
    linewidth = sigma / eps
    modes = [
        {"mode": index.tolist(), "polarization_multiplicity": int(m), "frequency_normalized": float(f)}
        for f, m, index in sorted(zip(freq, mult, mode), key=lambda item: item[0])
    ]
    return dict(
        cavity_volume_lambda3=float(np.prod(lengths)), nearest_bare_mode=mode[nearest].tolist(),
        nearest_bare_frequency_ghz=float(3 * freq[nearest]),
        nearest_intrinsic_q=float(freq[nearest] / linewidth),
        intrinsic_linewidth_ghz=float(3 * linewidth), modal_window_halfwidth_ghz=3 * radius,
        local_polarized_mode_count=int(mult.sum()),
        overlap_local=float(mult.sum() / (2 * radius) * linewidth),
        overlap_weyl=float(8 * np.pi * np.prod(lengths) * eps**1.5 * TRAIN**2 * linewidth),
        overlap_lorentz_local=float(np.sum(mult / (1 + (2 * (freq - TRAIN) / linewidth)**2))),
        local_modes=modes,
    )


@lru_cache(maxsize=2)
def archived_setting(boundary):
    source = "config_near.json" if boundary == "open" else "config_closed_modal_dual.json"
    return v61_geometry.Geometry(**geometry_kwargs(json.loads((V61 / source).read_text())))


@lru_cache(maxsize=1)
def codebook():
    # Read only two public design arrays. The archive's material and wave keys stay unopened.
    with np.load(PARENT / "evidence" / "legal_3d.npz", allow_pickle=False) as archive:
        codes = archive["p4_code"][:K].copy()
        np.testing.assert_array_equal(archive["p4_active"], ACTIVE)
    return codes


def cases():
    for boundary in ("open", "closed"):
        baseline = archived_setting(boundary)
        short = "near" if boundary == "open" else "closed"
        yield f"{short}_v61", baseline, "archive", "legacy", None
        aspects = {"open_halfspace": baseline.lengths} if boundary == "open" else CLOSED_ASPECTS
        for aspect, lengths in aspects.items():
            for layout in LAYOUT_NAMES:
                sites = {"legacy": baseline.sites, "shell": v61_geometry.SHELL,
                         "broad": v61_geometry.BROAD}[layout]
                for q in Q_VALUES:
                    key = f"{short}_{aspect}_{layout}_q{q}"
                    setting = replace(baseline, name=key, lengths=lengths, sites=sites,
                                      conductivity=baseline.epsilon_real / q)
                    yield key, setting, aspect, layout, q


def tie_best(entries, key, score):
    maximum = max(map(score, entries))
    return min((entry for entry in entries if maximum - score(entry) <= SELECTION_TIE), key=key)


@lru_cache(maxsize=1)
def archived_matching():
    setting = archived_setting("closed")
    bare = setting.transformer_power * v61_geometry.closed_modal_radiation(setting, TRAIN)
    return v61_geometry.empty_impedance(TRAIN, geometry=setting) - bare


def evaluate_case(job):
    key, setting, aspect, layout, q = job
    started = perf_counter()
    codes = codebook()
    z, jz = empty_fixture(setting)
    s, jac = z_to_s(z, jz)
    overlap = modal_overlap(setting)
    frequent_shape = {
        "boundary": setting.boundary, "aspect": aspect, "layout": layout, "q_control": q,
        "conductivity": setting.conductivity, "length_x": setting.lengths[0],
        "length_y": setting.lengths[1], "length_z": setting.lengths[2],
        "matching_circuit_q": setting.matching_q if setting.match_secondary else None,
        **{k: v for k, v in overlap.items() if k not in ("local_modes", "nearest_bare_mode")},
        "nearest_bare_mode": ",".join(map(str, overlap.get("nearest_bare_mode", []))),
    }
    options, detailed, spectra, designs = [], [], {}, {}
    for x in (LOAD_OPTIONS if q is not None else (ORIGINAL_LOAD,)):
        result, _ = evaluate_load(s, jac, codes, x)
        options.append({"state_series_reactance_ohm_at_3ghz": x, **result})
    best = tie_best(options, key=lambda row: row["state_series_reactance_ohm_at_3ghz"],
                    score=lambda row: row["phi_sum_70_80"])

    predictions = [("fixed", ORIGINAL_LOAD, s, jac)]
    if q is not None:
        predictions.append(("optimized", best["state_series_reactance_ohm_at_3ghz"], s, jac))
    if setting.boundary == "closed" and aspect == "v61" and layout == "legacy" and q is not None:
        bare = setting.transformer_power * v61_geometry.closed_modal_radiation(setting, TRAIN)
        fixed_s, fixed_j = z_to_s(bare + archived_matching(), jz)
        predictions.append(("fixed_archived_foster", ORIGINAL_LOAD, fixed_s, fixed_j))

    for arm, x, ss, jj in predictions:
        t = perf_counter()
        row, saved = evaluate_load(ss, jj, codes, x, detailed=True)
        variant = f"{key}_{arm}" if q is not None else key
        nominatable = q is not None and arm != "fixed_archived_foster"
        loads = switch_gamma(codes, state_series_reactance_ohm_at_3ghz=x)
        designs[variant] = {
            "id": variant, "fixture_id": key, "geometry": asdict(setting),
            "load": {"ron_ohm": RON, "one_way_loss_db": FEED_LOSS,
                     "state_series_reactance_ohm_at_3ghz": x},
            "codes": codes.tolist(), "active": ACTIVE.tolist(),
            "gamma_3ghz_real": loads.real.tolist(), "gamma_3ghz_imag": loads.imag.tolist(),
            "phi_70": row["switch_70_phi"], "phi_80": row["switch_80_phi"],
            "phi_sum_70_80": row["phi_sum_70_80"],
        }
        row.update(frequent_shape, id=variant, fixture_id=key, load_design=arm,
                   eligible_for_selection=nominatable, x_state0_ohm=x[0],
                   x_state1_ohm=x[1], x_state2_ohm=x[2],
                   bare_min_port_passivity=float(np.min(np.linalg.eigvalsh(np.eye(len(ss)) - ss.conj().T @ ss))),
                   detailed_metrics_seconds=perf_counter()-t)
        detailed.append(row)
        spectra.update({f"{variant}__{label}": value for label, value in saved.items()})
    elapsed = perf_counter() - started
    return {"key": key, "details": detailed, "designs": designs, "options": options,
            "modal": overlap, "seconds": elapsed}, spectra


def freeze():
    return {
        "claim": "Empty-fixture gain in material Fisher information need not be monotone in centered switch echo.",
        "thermal_reference": "unit incident wave at 0.100 s; V6.1 time_budget, 6 calibration patterns, one reciprocal upper-triangle row",
        "training_frequency_ghz": 3.00, "h2_frequency_ghz": 3.36,
        "h2_usage": "held-out waves excluded from selection; an empty match pivot only for closed circuits",
        "material_scale": MATERIAL_AMPLITUDE, "material_grid": [6, 6, 6],
        "na": 4, "nb": 8, "k": K, "active": ACTIVE.tolist(), "codes": codebook().tolist(),
        "q_values": Q_VALUES, "closed_aspects": CLOSED_ASPECTS, "layout_names": LAYOUT_NAMES,
        "crowded_aspect_mesh_correction": (
            "The proposed 1.08 lambda y-length requires 27 cells on the centered coarse mesh. "
            "The predeclared 1.04 lambda alternative uses 26 and was substituted after the "
            "geometry rejected the original proposal, before computing any crowded fixture."
        ),
        "q_definition": "epsilon_real/conductivity at normalized 3 GHz; no cavity poles for open half-space",
        "mode_overlap_definition": "bare modes with polarization multiplicity, ±0.20 normalized local window; local, Weyl and Lorentz-weighted",
        "load_options_ohm": LOAD_OPTIONS, "ron_ohm": RON, "one_way_feed_loss_db": FEED_LOSS,
        "primary_phase_degrees_half_range": PHASE_DEGREES,
        "primary_magnitude_fraction_half_range": AMPLITUDE_FRACTION,
        "switch_error_dependence": "uniform independent per port/state and phase/magnitude; shared across codes",
        "score": "Phi_70 + Phi_80, Phi=logdet(I+M.T @ M), M=C^(-1/2) J * .10 sqrt(216)",
        "roundoff_tie_tolerance": SELECTION_TIE,
        "original_selection": [
            "Within each trial geometry maximize score over lexicographically ordered passive reactance triplets.",
            "Candidate 1 is the highest score among the independently optimized trial rows (id resolves ties).",
            "If Candidate 1 modifies the original loads, Candidate 2 uses its exact geometry with the original loads.",
            "Otherwise Candidate 2 is the highest score among optimized trial rows at a distinct fixture id.",
            "Exact V6.1 baselines and archived-Foster attribution rows are ineligible.",
        ],
        "selection_amendment_before_target_release": (
            "When the overall winner is open, candidate 2 is the best independently optimized "
            "closed row under the identical score and tie rule. Retain the original rule's "
            "candidate identifiers. A closed overall winner leaves the two original rules unchanged."
        ),
    }


def scan(workers):
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    write_json(EVIDENCE / "scan_freeze.json", freeze())
    started = perf_counter()
    jobs = list(cases())
    for _, setting, _, _, _ in jobs:
        v61_geometry._geometry_check(setting)
        if setting.boundary == "closed":
            for grid in (6, 12):
                v61_geometry._dimensions(grid, setting)
    parts = ARTIFACT / "scan_parts"
    parts.mkdir(exist_ok=True)
    jobs_left = [job for job in jobs if not (parts / f"{job[0]}.json").is_file()]
    print(f"frozen: {len(jobs)} geometries, {len(jobs_left)} unfinished", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for result, spectra in executor.map(evaluate_case, jobs_left):
            key = result["key"]
            np.savez_compressed(parts / f"{key}.npz", **spectra)
            write_json(parts / f"{key}.json", result)
            text = ", ".join(f'{r["load_design"]} {r["phi_sum_70_80"]:.2f}' for r in result["details"])
            print(f'{key} {result["seconds"]:.2f}s {text}', flush=True)
    finalize(jobs, parts, workers=workers, started=started)


def finalize(jobs, parts, *, workers=None, started=None):
    results = [json.loads((parts / f"{key}.json").read_text()) for key, *_ in jobs]
    records = [row for result in results for row in result["details"]]
    options = []
    for result in results:
        for source in result["options"]:
            x = source["state_series_reactance_ohm_at_3ghz"]
            options.append({key: val for key, val in source.items()
                            if key != "state_series_reactance_ohm_at_3ghz"} |
                           dict(fixture_id=result["key"], x_state0_ohm=x[0],
                                x_state1_ohm=x[1], x_state2_ohm=x[2]))
    designs = {key: value for result in results for key, value in result["designs"].items()}
    optimized = [row for row in records if row["eligible_for_selection"] and row["load_design"] == "optimized"]
    score = lambda row: row["phi_sum_70_80"]
    best = tie_best(optimized, key=lambda row: row["id"], score=score)
    best_id = best["id"]
    if tuple(designs[best_id]["load"]["state_series_reactance_ohm_at_3ghz"]) != ORIGINAL_LOAD:
        second_id = f'{best["fixture_id"]}_fixed'
        role = "same_fixture_original_loads"
    else:
        distinct = [row for row in optimized if row["fixture_id"] != best["fixture_id"]]
        second_id = tie_best(distinct, key=lambda row: row["id"], score=score)["id"]
        role = "highest_scoring_distinct_fixture"
    original_ids = [best_id, second_id]
    if best["boundary"] == "open":
        closed = [row for row in optimized if row["boundary"] == "closed"]
        second_id = tie_best(closed, key=lambda row: row["id"], score=score)["id"]
        role = "highest_scoring_closed_fixture"
    baseline_ids = ("near_v61", "closed_v61")
    payload = {"selection_version": "closed_coverage_pre_target",
               "initial_rule_candidate_ids": original_ids,
               "baselines": [designs[key] for key in baseline_ids],
               "candidates": [designs[best_id] | {"role": "highest_joint_information"},
                              designs[second_id] | {"role": role}]}
    comparable = [row for row in records if row["load_design"] != "fixed_archived_foster"]
    for row in records:
        row["first_return_db"] = db(row["first_return_rms"])
        row["all_return_db"] = db(row["all_return_rms"])
        row["q_equivalent_at_3ghz"] = designs[row["id"]]["geometry"]["epsilon_real"] / row["conductivity"]
        row["global_pareto_echo_phi"] = (row in comparable and not any(
            other["echo_rms"] >= row["echo_rms"] and score(other) >= score(row)
            and (other["echo_rms"] > row["echo_rms"] or score(other) > score(row))
            for other in comparable))
    write_csv(EVIDENCE / "pareto_echo_vs_logdet.csv", records)
    write_csv(EVIDENCE / "phase_load_scan.csv", options)
    write_json(EVIDENCE / "mode_overlap.json",
               {result["key"]: result["modal"] for result in results if result["modal"]})
    all_spectra = {}
    for key, *_ in jobs:
        with np.load(parts / f"{key}.npz", allow_pickle=False) as data:
            all_spectra.update({name: data[name] for name in data.files})
    np.savez_compressed(EVIDENCE / "pareto_spectra.npz", **all_spectra)
    if started is not None:
        write_json(EVIDENCE / "scan_receipt.json",
                   {"n_fixtures": len(jobs), "n_pareto_rows": len(records), "n_load_trials": len(options),
                    "sum_fixture_wall_seconds": sum(result["seconds"] for result in results),
                    "last_run_elapsed_seconds": perf_counter()-started, "workers": workers,
                    "dwell_seconds": v61_design.time_budget(len(ACTIVE), K, 70)["dwell_s"],
                    "thermal_sigma_70": thermal_sigma(70), "thermal_sigma_80": thermal_sigma(80),
                    "python_version": sys.version.split()[0], "numpy_version": np.__version__})
    write_json(EVIDENCE / "selected_candidates.json", payload)
    print("selected", best_id, score(best), second_id, designs[second_id]["phi_sum_70_80"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--finalize", action="store_true", help="Reassemble the completed empty-fixture parts")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.freeze_only:
            write_json(EVIDENCE / "scan_freeze.json", freeze())
        elif args.finalize:
            finalize(list(cases()), ARTIFACT / "scan_parts")
        else:
            scan(args.workers)


if __name__ == "__main__":
    main()
