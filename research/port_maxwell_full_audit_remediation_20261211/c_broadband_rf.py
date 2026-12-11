"""C2 error decomposition and matched, finite-switch array scaling experiments."""

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STORE = ROOT / ".artifacts" / HERE.name / "rf"
V3 = ROOT / ".artifacts/active_calibration_v3_20261203"
PHASE2 = ROOT / ".artifacts/active_calibration_phase2_20261203"
WS4 = ROOT / ".artifacts/port_maxwell_20261203/report_v3/ws4_envelope_and_audit"
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(STORE.parent / "mpl"))

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

sys.path[:0] = [str(PHASE2), str(V3), str(WS4)]
import rf_phase2_core as c2
from run_phase2_benchmark import add_vna_noise
import ws4_run_analysis as scaling

R = scaling.rf
Z0 = 50.0
RON = 1.6
CAP = 40e-15
LEAD = .55e-9
BASE_NOISE = 1e-4


def write_csv(path, items):
    fields = list(dict.fromkeys(key for row in items for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(items)


def branch_increment(frequency, ohm, ron, capacitance, inductance):
    """Difference of the ON/OFF branch admittances over a physical resistor."""
    jw = 2j * np.pi * frequency
    off = Z0 / (ohm + jw * inductance + 1 / (1e-9 + jw * capacitance))
    on = Z0 / (ohm + ron + jw * inductance)
    return on - off, off


def pcb_loads(ideal, series, frequency, seed, drifted):
    n = len(series)
    generator = np.random.default_rng(seed)
    ron = RON + (.25 if drifted else 0.)
    capacitance = CAP * (1.20 if drifted else 1.)
    common = np.zeros_like(series)
    deltas = []
    jw = 2j * np.pi * frequency
    identity = np.eye(n)
    for y in ideal:
        delta = np.zeros_like(y)
        grounded = y.real.sum(axis=1)
        for port, conductance in enumerate(grounded):
            if conductance > 1e-12:
                actual_r = Z0 / conductance * (1 + generator.uniform(-.01, .01))
                delta[port, port], off = branch_increment(frequency, actual_r, ron, capacitance, 2 * LEAD)
                common[port, port] += off
        for i, j in zip(*np.triu_indices(n, 1)):
            if -y[i, j].real > 1e-12:
                actual_r = Z0 / -y[i, j].real * (1 + generator.uniform(-.01, .01))
                activated, off = branch_increment(frequency, actual_r, 2 * ron, capacitance / 2, 4 * LEAD)
                R.edge(delta, i, j, activated)
                R.edge(common, i, j, off)
        deltas.append(delta)
    z_path = np.diag(series).real * Z0 * (1 + generator.uniform(-.01, .01, n)) + ron + jw * 2 * LEAD
    true_series = np.diag(1 / (1 / z_path + jw * capacitance) / Z0)
    # All absolute circuit states remain passive since each changed branch is switched
    # from its own OFF impedance, which is included in the cumulative common matrix.
    if min(np.linalg.eigvalsh((common + load + (common + load).conj().T) / 2)[0] for load in deltas) < -1e-12:
        raise ArithmeticError("Nonpassive physical load")
    return deltas, true_series, common + 50 * jw * 15e-15 * identity


def embed_admittance(z, y):
    return c2.sym(c2.right_solve(z, np.eye(len(y)) + y @ z))


def load_bank(z, loads, series):
    return [embed_admittance(z, y) for y in loads] + [z + series]


def iid_calibration(loads, series, data, z0, m0):
    """The parent reciprocal fit with one unit-weight residual per observed entry."""
    n = len(z0)
    m_triangle = n * (n + 1)
    matrix_size = 2 * n * n
    off_diag_end = m_triangle + matrix_size
    second_block_end = off_diag_end + m_triangle
    upper = np.triu_indices(n)
    e11, e12, e21, e22 = c2.m_to_redheffer(m0)
    vector = np.r_[c2._pack_sym(c2.sym(e11)), c2._pack_full((e12 + e21.T) / 2),
                   c2._pack_sym(c2.sym(e22)), c2._pack_sym(c2.sym(z0))]

    def unpack(parameters):
        return (c2._unpack_sym(parameters[:m_triangle], n),
                c2._unpack_full(parameters[m_triangle:off_diag_end], n),
                c2._unpack_sym(parameters[off_diag_end:second_block_end], n),
                c2._unpack_sym(parameters[second_block_end:], n))

    def residual(parameters):
        a, b, d, z = unpack(parameters)
        predicted = np.stack([c2.redheffer_obs(a, b, b.T, d, c2.z_to_s(inner))
                              for inner in load_bank(z, loads, series)])
        independent = (predicted - data)[:, upper[0], upper[1]]
        return np.r_[independent.real.ravel(), independent.imag.ravel()] / (BASE_NOISE * np.sqrt(3))

    result = least_squares(residual, vector, method="lm", max_nfev=18, xtol=1e-7, ftol=1e-7, gtol=1e-7)
    a, b, d, z = unpack(result.x)
    return z, c2.redheffer_to_m(a, b, b.T, d), {"nfev": result.nfev, "success": result.success,
                                                 "cost": result.cost, "stop": result.message}


def fit_pair(loads, series, data, expected, weight_mode):
    z_initial, m_initial = c2.six_state_algebraic(loads, series, data, use_svd=expected)
    if weight_mode == "frobenius":
        return c2.six_state_eiv_refine(loads, series, data, z_initial, m_initial, max_nfev=18)
    return iid_calibration(loads, series, data, z_initial, m_initial)


def decode(wave, forward):
    return c2.sym(c2.lft(c2.inv(forward), wave))


def calc_errors(z_true, z_bare, z_estimate, m_estimate, front, holdout, declared_off, measurements, noise, estimates):
    s_true = np.stack([c2.z_to_s(z) for z in z_true])
    s_fit = np.stack([c2.z_to_s(z) for z in z_estimate])
    wave_error = s_fit - s_true
    e_b, e_t = wave_error
    delta = s_true[1] - s_true[0]
    delta_norm = np.linalg.norm(delta)
    delta_err = np.linalg.norm(e_t - e_b)
    result = dict(absolute_s_pct=100 * c2.rel(s_fit[1], s_true[1]),
                  absolute_empty_s_pct=100 * c2.rel(s_fit[0], s_true[0]),
                  differential_s_pct=100 * delta_err / delta_norm,
                  delta_s_norm=delta_norm, target_s_norm=np.linalg.norm(s_true[1]),
                  delta_to_target_s_fraction=delta_norm / np.linalg.norm(s_true[1]),
                  differential_residual_norm=delta_err, empty_s_residual_norm=np.linalg.norm(e_b),
                  target_s_residual_norm=np.linalg.norm(e_t),
                  absolute_s_error_real_correlation=np.vdot(e_t, e_b).real /
                  max(np.linalg.norm(e_t) * np.linalg.norm(e_b), 1e-30),
                  absolute_wave_rms=np.sqrt(np.mean(abs(noise) ** 2)),
                  modeled_dut_resistance_min=min(c2.herm_min_eig(z) for z in z_estimate),
                  heldoff_raw_delta_norm=np.linalg.norm(measurements[1, 0] - measurements[0, 0]))
    z_bare_est = np.stack([embed_admittance(z, -declared_off) for z in z_estimate])
    bare_pred = np.stack([c2.z_to_s(z) for z in z_bare_est])
    bare_ref = np.stack([c2.z_to_s(z) for z in z_bare])
    result["bare_differential_s_pct"] = 100 * c2.rel(bare_pred[1] - bare_pred[0], bare_ref[1] - bare_ref[0])
    for hold_id, load in holdout.items():
        wave = c2.lft(front, embed_admittance(z_true[1], load))
        predicted = c2.lft(m_estimate[1], embed_admittance(z_estimate[1], load))
        result[f"holdout_{hold_id}_pct"] = 100 * c2.rel(predicted, wave)
    for label, info in zip(("blank", "target"), estimates):
        for key in ("nfev", "success", "cost", "stop"):
            result[f"{label}_{key}"] = info.get(key)
    return result


def run_c2(align_phasor=False):
    tables = json.loads((PHASE2 / "phase2_results.json").read_text())["exp1"]
    archive = []
    for regime in ("R2_general", "R3a_char_parasitic", "R3b_unmodeled_2pct"):
        for method, values in tables[f"n4__{regime}__sig1e-04"].items():
            archive.append(dict(regime=regime, method=method, **values))
    if not align_phasor:
        write_csv(HERE / "evidence/c_c2_archived_stats.csv", archive)
    rows = []
    stem = "c_c2_phasor" if align_phasor else "c_c2"
    directory = STORE / ("c2_phasor_captures" if align_phasor else "c2_captures")
    directory.mkdir(parents=True, exist_ok=True)
    n = 4
    repeats = (0,) if align_phasor else range(3)
    for dut, fi, seed in itertools.product(range(3), range(11), repeats):
        frequency = (1 + .5 * fi) * 1e9
        z_bare = np.stack([c2.coupled_array_dut(n, frequency, 540 + dut, with_target=target)
                           for target in (False, True)])
        if align_phasor:
            # The parent uses +iωL for its local circuit terms but Hankel-1
            # with lossy +Im(χ) for coupling and the target. Put the latter
            # into the RF e^+iωt convention before adding them.
            self_term = np.diag(z_bare[0].diagonal())
            z_empty = self_term + (z_bare[0] - self_term).conj()
            z_bare = np.stack([z_empty, z_empty + (z_bare[1] - z_bare[0]).conj()])
        params = c2.build_rf_error_params(n, rng_seed=3400 + dut, regime="R2_general")
        front = c2.cayley(n) @ c2.eval_rf_error_box(params, frequency, drifted=True)
        ideal, series, off, _, _ = c2.build_switch_patterns_physical(n, frequency, rng_seed=777 + n)
        physical = pcb_loads(ideal, series, frequency, 61211400, False)
        shifted = pcb_loads(ideal, series, frequency, 61211400, True)
        generator = np.random.default_rng(261211310 + dut * 1000 + fi * 10 + seed)
        noise = np.array([[add_vna_noise(np.zeros((n, n), complex), BASE_NOISE * np.sqrt(6), generator)
                           for _ in range(6)] for _ in range(2)])
        arrays = {"noise": noise, "bare_z": z_bare, "front_matrix": front}
        for name, present in {"ideal": (ideal, series, off), "finite_switch": physical, "contact_drift": shifted}.items():
            loads, series_now, common = present
            z_eff = np.stack([embed_admittance(z, common) for z in z_bare])
            clean = np.array([[c2.lft(front, x) for x in load_bank(z, loads, series_now)] for z in z_eff])
            data = clean + noise
            arrays[f"{name}_raw"] = data
            arrays[f"{name}_true_loads"] = loads
            arrays[f"{name}_true_series"] = series_now
            arrays[f"{name}_common_off"] = common
            legacy_holdout = .65 * np.eye(n) + .20 * loads[4]
            independent_holdout = np.diag(Z0 / (np.array([39.2, 93.1, 19.6, 130.]) + 2j * np.pi * frequency * .76e-9))
            R.edge(independent_holdout, 0, 2, 50 / (115 + 2j * np.pi * frequency * .32e-9))
            R.edge(independent_holdout, 0, 3, 50 / (75 + 1 / (2j * np.pi * frequency * .35e-12)))
            holdout = {"parent": legacy_holdout, "new": independent_holdout}
            arrays[f"{name}_held_parent_load"] = legacy_holdout
            arrays[f"{name}_held_independent_load"] = independent_holdout
            variants = [("iid_characterized", present, name != "ideal", "iid")]
            if name == "ideal" and not align_phasor:
                variants.append(("parent_frobenius", present, False, "frobenius"))
            if name == "finite_switch":
                variants.append(("iid_assumed_ideal", (ideal, series, off), False, "iid"))
            if name == "contact_drift":
                variants.append(("iid_stale_board", physical, True, "iid"))
            phasor_suffix = "_phasor_aligned" if align_phasor else ""
            row_id = dict(observation_id=f"c2_dut{dut + 1}_f{frequency / 1e9:g}_noise{seed}{phasor_suffix}",
                          dut=dut + 1, frequency_ghz=frequency / 1e9, noise_repeat=seed, board=name)

            def record(label, estimates, declared_common, elapsed):
                z_estimated, m_estimated, receipts = zip(*estimates)
                current_frames = [c2.cayley(n) @ m for m in m_estimated]
                rows.append(dict(**row_id, method=label, wall_seconds=elapsed, **calc_errors(
                    z_eff, z_bare, np.stack(z_estimated), current_frames, front, holdout, declared_common, data,
                    noise, receipts)))
                arrays[f"{name}_{label}_estimated_z"] = np.stack(z_estimated)
                arrays[f"{name}_{label}_estimated_frame"] = np.stack(current_frames)

            for label, (declared, declared_series, declared_common), generic, weight in variants:
                started = perf_counter()
                try:
                    estimates = [fit_pair(declared, declared_series, waves, generic, weight) for waves in data]
                    record(label, estimates, declared_common, perf_counter() - started)
                    if label == "iid_characterized":
                        z_empty, m_empty, receipt = estimates[0]
                        shared_z = decode(data[1, 0], c2.cayley(n) @ m_empty)
                        record("iid_fixed_blank_chart", [(z_empty, m_empty, receipt), (shared_z, m_empty, {})],
                               declared_common, None)
                except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
                    rows.append(dict(**row_id, method=label, wall_seconds=perf_counter() - started, error=str(error)))
            true_m = c2.inv(c2.cayley(n)) @ front
            record("known_feed_same_off_dwell", [(decode(waves[0], front), true_m, {}) for waves in data], common, None)
            record("known_feed_noiseless", [(decode(waves[0], front), true_m, {}) for waves in clean], common, None)
        np.savez_compressed(directory / f"d{dut + 1}_f{fi:02d}_s{seed}.npz", **arrays)
        if seed == list(repeats)[-1] and fi % 5 == 0:
            print(f"C2: target {dut+1}, {frequency / 1e9:.1f} GHz", flush=True)
    write_csv(HERE / f"evidence/{stem}_endpoints.csv", rows)
    summaries(rows, "board", "method", fields=("absolute_s_pct", "differential_s_pct", "bare_differential_s_pct",
              "holdout_parent_pct", "holdout_new_pct", "delta_to_target_s_fraction", "target_s_residual_norm",
              "absolute_s_error_real_correlation"), name=f"{stem}_summary")


def passive_ring(frequency, n, resistance, capacitor, enabled, half_trace=.006):
    """Ring with traces, finite bridge contacts, common pad shunts and local loads."""
    connections = R.ring_edges(n)
    y = np.zeros((n + 2 * len(connections),) * 2, complex)
    w = 2 * np.pi * frequency
    for k, (i, j) in enumerate(connections):
        left, right = n + 2 * k, n + 2 * k + 1
        half = R.line_gamma(frequency, 3.08) * half_trace * (1 + .035 * np.sin(1.7 * k))
        R.line(y, i, left, half, 61. / Z0)
        R.line(y, j, right, half, 61. / Z0)
        contact = 2 * (resistance if enabled else 1 / (1e-9 + 1j * w * capacitor))
        R.edge(y, left, right, Z0 / (82 + contact + 1j * w * (.47e-9 + 4 * LEAD)))
        y[left, left] += Z0 * 1j * w * .071e-12
        y[right, right] += Z0 * 1j * w * .063e-12
    return R.eliminate(y, n)


def diag_resistors(n, count, lower, upper):
    if count == 1:
        return [np.geomspace(lower, upper, n)]
    size = int(np.ceil(np.sqrt(n)))
    levels = np.geomspace(lower, upper, size)
    index = np.arange(n)
    return [levels[index // size], levels[index % size]]


def physical_bank(frequency, n, diagonal, scalar, mode, rng, half_trace=.006):
    identity = np.eye(n, dtype=complex)
    ron = RON + (.25 if mode == "relaxed" else 0)
    cap = CAP * (1.2 if mode == "relaxed" else 1)
    gain, off = branch_increment(frequency, scalar, ron, cap, 2 * LEAD)
    states = [np.zeros_like(identity), gain * identity, 2 * gain * identity]
    common_off = 2 * off * identity.copy()
    for resistance in diagonal:
        if mode == "tolerance":
            resistance = resistance * (1 + rng.uniform(-.01, .01, n))
        change, off = branch_increment(frequency, resistance, ron, cap, 2 * LEAD)
        states.append(np.diag(change))
        common_off += np.diag(off)
    off_ring = passive_ring(frequency, n, ron, cap, False, half_trace)
    common_off += off_ring
    states.append(passive_ring(frequency, n, ron, cap, True, half_trace) - off_ring)
    return states, common_off


def captures(frame, loads, target_wave, noise_bank, nstates):
    sigma = BASE_NOISE / np.sqrt(6.0 / nstates)
    state_names = ["off", "g", "2g", "diag1"] + (["diag2"] if len(loads) == 6 else []) + ["ring"]
    standards = np.stack([R.action(frame, load) for load in loads])
    return standards + sigma * np.stack([noise_bank[name] for name in state_names]), target_wave + sigma * noise_bank["target"]


def score_array(frame, measurements, target_wave, true_delta, hold_y, reference, accepted_loads):
    middle = slice(3, len(accepted_loads) - 1)
    start = perf_counter()
    fitted, _ = scaling.reciprocal_frame_multi_diag(accepted_loads[:3], accepted_loads[middle], accepted_loads[-1],
                                                      measurements[:3], measurements[middle], measurements[-1])
    estimate = scaling.eval_diff_err_noisy_target(fitted, measurements[0], target_wave, true_delta)
    estimated_target = R.action(R.inv(fitted), target_wave)
    # The holdout applies a separately known shunt with the target still connected.
    holdout_known = R.action(frame, true_delta + hold_y)
    holdout_estimate = R.action(fitted, estimated_target + hold_y)
    held_error = R.rel(holdout_estimate, holdout_known)
    exact_box = scaling.eval_diff_err_noisy_target(frame, measurements[0], target_wave, true_delta)
    return dict(diff_y_pct=100 * estimate, known_frame_target_off_pct=100 * exact_box,
                holdout_pct=100 * held_error, wall_seconds=perf_counter() - start,
                true_delta_y_norm=np.linalg.norm(true_delta), raw_delta_norm=np.linalg.norm(reference - R.action(frame, true_delta)),
                min_denom_singular=min(np.linalg.svd(R.blocks(frame)[2] @ y + R.blocks(frame)[3], compute_uv=False)[-1]
                                       for y in accepted_loads)), fitted, estimated_target


def run_scaling():
    rows = []
    history = json.loads((WS4 / "ws4_n64_scaling_and_envelope.json").read_text())["remedies_425MHz_pcb"]
    (STORE / "array_captures").mkdir(parents=True, exist_ok=True)
    for n, f_ghz, repeat in itertools.product((4, 16, 64), (.425, 1., 3., 6.), range(15)):
        frequency = f_ghz * 1e9
        seed = 71000 + 100 * n + repeat
        generator = np.random.default_rng(seed + 920000)
        shared_noise = {name: scaling.sample_sym_noise(n, 1., generator)
                        for name in ("off", "g", "2g", "diag1", "diag2", "ring", "target")}
        raw = {f"noise_{name}": value for name, value in shared_noise.items()}
        for k, span in itertools.product((1, 2), ("narrow", "wide")):
            scalar, lower, upper = (50., 25., 350.) if span == "wide" else (220., 148., 650.)
            old_problem = scaling.make_pcb_problem(n, frequency, seed, r_scalar=scalar, r_min=lower, r_max=upper)
            diagonal = (scaling.make_grid_diagonal_loads(n, frequency, r_min=lower, r_max=upper) if k == 2
                        else [old_problem["y3_single"]])
            old_loads = old_problem["y012"] + diagonal + [old_problem["y4"]]
            hold_y = np.diag(np.geomspace(.34, 1.48, n).astype(complex))
            R.edge(hold_y, 0, n - 1, .16 - .04j)
            if f_ghz == .425:
                original_noise = np.random.default_rng(seed + 88888)
                keys = ["off", "g", "2g", "diag1"] + (["diag2"] if k == 2 else []) + ["ring", "target"]
                legacy_noise = {name: scaling.sample_sym_noise(n, 1., original_noise) for name in keys}
                raw["legacy_noise"] = np.stack(list(legacy_noise.values()))
                cases = [("archive_draw_order", "archive", legacy_noise), ("paired_archive", "archive", shared_noise)]
            else:
                cases = [("paired_archive", "archive", shared_noise)]
            if span == "wide":
                cases += [("finite_characterized", "nominal", shared_noise), ("drift_characterized", "relaxed", shared_noise),
                          ("drift_stale", "relaxed", shared_noise), ("label_tolerance_stale", "tolerance", shared_noise)]
            for case, mode, noise_bank in cases:
                if mode == "archive":
                    true_loads, accepted_loads = old_loads, old_loads
                    frame, delta = old_problem["n0"], old_problem["true_diff"]
                else:
                    values = diag_resistors(n, k, lower, upper)
                    nominal, _ = physical_bank(frequency, n, values, scalar, "nominal", generator)
                    true_loads, off_model = physical_bank(frequency, n, values, scalar, mode, generator)
                    accepted_loads = nominal if case.endswith("stale") else true_loads
                    # The active transfer element is in the fixed path over all states.
                    # Subtract the already-modeled historical common OFF offset only once.
                    series = (RON + 2j * np.pi * frequency * 2 * LEAD) / Z0
                    through = np.block([[np.eye(n), np.zeros((n, n))], [series * np.eye(n), np.eye(n)]])
                    at_p = old_problem["u"] - R.fixed_off(frequency, n) + off_model
                    frame = R.up_fixture(frequency, n) @ through @ R.shift(at_p)
                    delta = old_problem["true_diff"]
                clean_target = R.action(frame, delta)
                standards, target_wave = captures(frame, true_loads, clean_target, noise_bank, 5 + k)
                case_key = f"{span}_{k}_{case}"
                raw[f"{case_key}_raw"] = standards
                raw[f"{case_key}_target_wave"] = target_wave
                raw[f"{case_key}_declared"] = accepted_loads
                raw[f"{case_key}_true_loads"] = true_loads
                raw[f"{case_key}_true_frame"] = frame
                raw[f"{case_key}_true_delta"] = delta
                identity = dict(observation_id=f"array_n{n}_f{f_ghz:g}_dut{repeat:02d}", n=n, frequency_ghz=f_ghz,
                                repeat=repeat, states=5 + k, diag_states=k, range=span, model=case)
                try:
                    values, fitted, estimated_target = score_array(frame, standards, target_wave, delta, hold_y,
                                                                   R.action(frame, np.zeros((n, n))), accepted_loads)
                    raw[f"{case_key}_estimated_frame"] = fitted
                    raw[f"{case_key}_estimated_target"] = estimated_target
                    rows.append(dict(identity, **values))
                except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
                    rows.append(dict(identity, error=str(error)))
        # The raw noise directions for each named standard and noise seed are stored once.
        np.savez_compressed(STORE / "array_captures" / f"n{n}_g{f_ghz:g}_s{repeat:02d}.npz", **raw)
        if repeat == 14:
            print(f"Array {n} ports, {f_ghz:g} GHz complete", flush=True)
    write_csv(HERE / "evidence/c_array_endpoints.csv", rows)
    summaries(rows, "n", "frequency_ghz", "range", "diag_states", "model", fields=("diff_y_pct", "holdout_pct",
              "known_frame_target_off_pct", "min_denom_singular"), name="c_array_summary")
    replay = []
    for n, span, k in itertools.product((4, 16, 64), ("narrow", "wide"), (1, 2)):
        tag = {("narrow", 1): "5+1_baseline_eq", ("narrow", 2): "6+1_grid_sameR_eq",
               ("wide", 1): "5+1_wideR_eq", ("wide", 2): "6+1_grid_wideR_eq"}[span, k]
        expected = next(row["eq_budget_med_pct"] for row in history[tag]["rows"] if row["n"] == n)
        source = [row["diff_y_pct"] for row in rows if (row["n"], row["range"], row["diag_states"], row["model"])
                  == (n, span, k, "archive_draw_order") and "diff_y_pct" in row]
        actual = float(np.median(source))
        if not np.isclose(actual, expected, rtol=1e-9, atol=1e-10) or len(source) != 15:
            raise ArithmeticError(f"Failed historical array replay {n}/{span}/{k}: {actual} vs {expected}")
        replay.append(dict(n=n, range=span, diag_states=k, archived_pct=expected, replay_pct=actual,
                           absolute_difference_pp=abs(actual - expected)))
    write_csv(HERE / "evidence/c_array_archive_replay.csv", replay)


def summaries(rows, *keys, fields, name):
    summaries = []
    for signature in dict.fromkeys(tuple(row[key] for key in keys) for row in rows):
        items = [row for row in rows if tuple(row[key] for key in keys) == signature]
        good = [row for row in items if "error" not in row]
        summary = dict(zip(keys, signature), fits=len(items), valid=len(good))
        for field in fields:
            if good:
                v = [row[field] for row in good]
                summary.update({field + "_median": np.median(v), field + "_p95": np.percentile(v, 95),
                                field + "_max": max(v)})
        summaries.append(summary)
    write_csv(HERE / f"evidence/{name}.csv", summaries)


def diagnose_6ghz():
    """After observing a failure, separate noise gain from a noiseless inverse error."""
    n = 64
    frequency = 6e9
    rows = []
    for repeat, k in itertools.product(range(15), (1, 2)):
        archive = STORE / "array_captures" / f"n64_g6_s{repeat:02d}.npz"
        key = f"wide_{k}_finite_characterized"
        with np.load(archive, allow_pickle=False) as packet:
            delta = packet[key + "_true_delta"]
            frame = packet[key + "_true_frame"]
            loads = packet[key + "_true_loads"]
            noise = {label[6:]: packet[label] for label in packet.files if label.startswith("noise_")}
            old = scaling.make_pcb_problem(n, frequency, 71000 + 100 * n + repeat, r_scalar=50., r_min=25., r_max=350.)
        if len(loads) != k + 4:
            raise ValueError(f"Unexpected load bank {key}")
        holdout = np.diag(np.geomspace(.34, 1.48, n).astype(complex))
        R.edge(holdout, 0, n-1, .16-.04j)
        shortened, off = physical_bank(frequency, n, diag_resistors(n, k, 25., 350.), 50., "nominal",
                                       np.random.default_rng(0), half_trace=.002)
        z_through = (RON + 2j * np.pi * frequency * 2 * LEAD) / Z0
        through = np.block([[np.eye(n), np.zeros((n, n))], [z_through * np.eye(n), np.eye(n)]])
        at_p = old["u"] - R.fixed_off(frequency, n) + off
        compact_frame = R.up_fixture(frequency, n) @ through @ R.shift(at_p)
        for length, matrix, physical_loads in ((12, frame, loads), (4, compact_frame, shortened)):
            w_b = R.action(matrix, np.zeros_like(delta))
            w_t = R.action(matrix, delta)
            clean = np.stack([R.action(matrix, load) for load in physical_loads])
            born_raw_signal = np.linalg.norm(w_t - w_b) / n
            sigma = BASE_NOISE / np.sqrt(6.0 / (5 + k))
            singular = np.linalg.svd(w_t, compute_uv=False)[0]
            noisy, observed_target = captures(matrix, physical_loads, w_t, noise, 5 + k)
            exact, _, _ = score_array(matrix, clean, w_t, delta, holdout, w_b, physical_loads)
            measured, _, _ = score_array(matrix, noisy, observed_target, delta, holdout, w_b, physical_loads)
            rows.append(dict(repeat=repeat, diagonal_states=k, trace_total_mm=length, frequency_ghz=6,
                             noiseless_estimated_pct=exact["diff_y_pct"], noisy_estimated_pct=measured["diff_y_pct"],
                             noisy_known_frame_pct=measured["known_frame_target_off_pct"],
                             true_delta_wave_rms=born_raw_signal, sigma_complex=sigma, max_raw_singular=singular,
                             delta_wave_amplitude_snr_db=20 * np.log10(born_raw_signal / sigma)))
    write_csv(HERE / "evidence/c_array_6ghz_diagnosis.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("c2", "phasor", "array", "diagnose", "all"), default="all", nargs="?")
    options = parser.parse_args()
    STORE.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if options.experiment in ("c2", "all"):
            run_c2()
        if options.experiment in ("phasor", "all"):
            run_c2(align_phasor=True)
        if options.experiment in ("array", "all"):
            run_scaling()
        if options.experiment in ("diagnose", "all"):
            diagnose_6ghz()
