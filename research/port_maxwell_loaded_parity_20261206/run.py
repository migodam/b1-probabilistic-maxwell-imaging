"""Replay and extend a single-readout vector Port–Maxwell witness.

All network computations use normalized admittance, reciprocity by transpose,
and exp(-iωt). Inputs are previously saved or newly independently solved
complex DUT matrices. Load- and drift-derived scalar waves are synthetic.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "port_maxwell_vector_20261206"
INPUTS = HERE / "inputs"
RESULTS = HERE / "evidence"
Y = 0.30 + 0.35j
Y_HELD = 0.37 - 0.27j
HIDDEN = 0.7
HIDDEN_HELD = 1.6
ANCHORS = (0.0, 0.55, 1.55)
NOISE = (0.0, 2e-5, 2e-4)
Y_SWEEP = np.array([0, 0.12, 0.26 + 0.22j, Y, Y_HELD, 0.84 - 0.41j, 1.35 + 0.11j])
CAYLEY = np.array([[-1., 1.], [1., 1.]])
SIGN = np.diag([1.0, -1.0])


def mobius(matrix, x):
    rows = np.asarray(matrix)
    return (rows[0, 0] * x + rows[0, 1]) / (rows[1, 0] * x + rows[1, 1])


def error_matrix(directivity, tracking, source_match):
    return np.array([
        [tracking * tracking - directivity * source_match, directivity], [-source_match, 1],
    ], dtype=complex)


STALE = error_matrix(0.016 + 0.018j, 0.60 * np.exp(-0.17j), 0.11 - 0.036j)
DRIFT = error_matrix(-0.041 + 0.052j, 0.55 * np.exp(0.36j), -0.12 + 0.14j)


def reciprocal_adapter(matrix):
    """Convert a raw reflection projectivity back to a reciprocal S two-port."""
    if abs(matrix[1, 1]) < 1e-14:
        return None
    m = matrix / matrix[1, 1]
    directivity, source_match = m[0, 1], -m[1, 0]
    tracking = np.sqrt(m[0, 0] + directivity * source_match)
    return np.array([[directivity, tracking], [tracking, source_match]])


def adapter_norm(matrix):
    scattering = reciprocal_adapter(matrix)
    return np.linalg.norm(scattering, 2) if scattering is not None else np.inf


def rf_wave(load, upstream=DRIFT):
    return mobius(upstream, mobius(CAYLEY, load))


def fit_projectivity(x, w):
    system = np.column_stack((x, np.ones(len(x)), -w * x, -w))
    _, _, vh = np.linalg.svd(system, full_matrices=True)
    return vh[-1].conj().reshape(2, 2)


def reduced_pair(matrix, keep=(0, 1), termination=HIDDEN):
    candidates = np.asarray(matrix)
    if candidates.shape == (2, 2):
        return candidates
    other = [j for j in range(len(candidates)) if j not in keep]
    a = candidates[np.ix_(keep, keep)]
    b = candidates[np.ix_(keep, other)]
    c = candidates[np.ix_(other, keep)]
    d = candidates[np.ix_(other, other)] + termination * np.eye(len(other))
    return a - b @ np.linalg.solve(d, c)


def intrinsic_load(u, bridge=0, hidden=HIDDEN, ground=0):
    a, b, d = u[0, 0], u[0, 1], u[1, 1] + hidden
    drive = a + ground - b * b / d
    return drive + bridge * (1 + b / d)**2 / (1 + bridge / d)


def direct_schur(u, bridge=0, hidden=HIDDEN, ground=0):
    load = u + bridge * np.array([[1, -1], [-1, 1]]) + np.diag([ground, hidden])
    vq = -load[1, 0] / load[1, 1]
    return (load @ np.array([1, vq]))[0], vq


def bridge_projectivity(u, hidden=HIDDEN):
    b = u[0, 1]
    d = u[1, 1] + hidden
    m0 = intrinsic_load(u, hidden=hidden)
    numerator = (1 + b / d)**2
    return np.array([[m0 / d + numerator, m0], [1 / d, 1]])


def anchored_wave(relative_admittance, w):
    """Direct inverse cross-ratio evaluation in the original raw-wave units."""
    g1, g2 = ANCHORS[1:]
    m0, m1, m2 = np.moveaxis(w, -1, 0)
    numerator = relative_admittance * (g1 - g2) * (m1 - m0)
    denominator = (relative_admittance - g2) * g1 * (m1 - m2)
    return (m0 * denominator - m2 * numerator) / (denominator - numerator)


def put_in_anchor_coordinates(w, anchor):
    g1, g2 = ANCHORS[1:]
    m0, m1, m2 = np.moveaxis(anchor, -1, 0)
    numerator = (w - m0) * (m1 - m2)
    denominator = (w - m2) * (m1 - m0)
    return -g1 * g2 * numerator / (denominator * (g1 - g2) - g1 * numerator)


def device_states(u):
    return np.asarray([
        *[intrinsic_load(u, ground=g) for g in ANCHORS],
        intrinsic_load(u, bridge=Y),
        intrinsic_load(u, bridge=Y_HELD),
        intrinsic_load(u, bridge=Y, hidden=HIDDEN_HELD),
        intrinsic_load(u, hidden=HIDDEN_HELD),
    ])


def swap_relative_axis(states):
    return states - states[..., :1]


def complex_list(values):
    return np.stack((np.asarray(values).real, np.asarray(values).imag), axis=-1).tolist()


def wave_error(predicted, target):
    return float(np.linalg.norm(predicted - target))


def noise_like(rng, sigma, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * sigma / np.sqrt(2)


def predict_all(anchor, candidates):
    return np.stack([
        np.stack([anchored_wave(x, anchor) for x in c], axis=-1)
        for c in candidates
    ])


def predict_from_stale(candidate_u):
    return np.asarray([rf_wave(device_states(u)[3], upstream=STALE) for u in candidate_u])


@dataclass
class Pair:
    pair_id: str
    family: str
    row_ids: tuple
    u: np.ndarray
    candidate: np.ndarray
    alternative: dict
    ablation_reference: np.ndarray
    is_null: bool = False


def legacy_pairs(prior):
    local = prior / "pilot_data"
    s = np.load(local / "cavity_scoring.npz")
    z = np.load(local / "cavity_inputs.npz")["empty_z"]
    old = json.loads((local / "cavity_offline.json").read_text())["records"]
    scale = json.loads((local / "cavity_contract.json").read_text())["records"]
    for name in ("ellipsoid", "split", "sheet"):
        ordinals = [next(i for i, d in enumerate(old)
                         if f"parity_{name}__" in d["observation_id"] and d["anisotropy"] == t)
                    for t in (-0.8, 0.8)]
        re, bare = scale[ordinals[0]]["reference_impedance"], np.linalg.inv(z[ordinals[0]])
        target = np.stack([reduced_pair(re * (bare + s["delta"][j])) for j in ordinals])
        no_feedback = np.stack([
            reduced_pair(re * (bare + s["dropped_feedback"][j])) for j in ordinals
        ])
        yield Pair("cavity_" + name, "legacy_replay", tuple(s["ids"][ordinals]), target,
                   target, {"no_feedback": no_feedback}, target)


def new_pairs(filename, family):
    with np.load(filename) as data:
        reference = np.broadcast_to(data["reference_impedance"], (len(data["ids"]),))
        ids = [str(value) for value in data["ids"]]
        signs = np.asarray(data["branch_sign"], dtype=int)

        def reduced(key, rows):
            return np.stack([reduced_pair(data[key][i] * reference[i]) for i in rows])

        def group(rows, null=False):
            truth = reduced("u_target", rows)
            candidate = reduced("u_candidate", rows)
            optional = {"no_longitudinal": "u_no_longitudinal", "point": "u_point",
                        "no_feedback": "u_no_feedback", "D_coordinates": "u_d"}
            arms = {name: reduced(key, rows) for name, key in optional.items() if key in data}
            ref = reduced("u_ablation_full", rows) if "u_ablation_full" in data else candidate
            return Pair(ids[rows[0]], family, tuple(ids[i] for i in rows), truth, candidate, arms,
                        ref, null)

        start = 0
        while start < len(signs):
            if signs[start] == 0:
                yield group([start, start], True)
                start += 1
            else:
                pair = [start, start + 1]
                if sorted(signs[pair]) != [-1, 1]:
                    raise ValueError(f"{filename} has no consecutive sign pair at {ids[start]}")
                yield group(sorted(pair, key=lambda j: signs[j]))
                start += 2
        for ctl in ("control_u_target", "u_zero"):
            if ctl not in data:
                continue
            for case_id, control in zip(data["control_ids"], data[ctl]):
                matrix = reduced_pair(control * reference[0])
                twin = np.stack([matrix, matrix])
                yield Pair(str(case_id) + "_null", family, (str(case_id), str(case_id)),
                           twin, twin, {}, twin, True)


def shrink_pairs(filename):
    with np.load(filename) as data:
        z_b = data["z_b"]
        for i, size in enumerate(data["scales"]):
            name = f"ellipse_shrink_{size:.2f}"
            full = np.linalg.inv(z_b + data["delta_z_full"][-1, i])
            truth = np.linalg.inv(z_b + data["delta_z_hz"][i])
            without = np.linalg.inv(z_b + data["delta_z_no_longitudinal"][-1, i])
            born = np.linalg.inv(z_b + data["delta_z_born"][-1, i])
            yield Pair(name, "2D_TE_shrink", (name + "_minus", name + "_plus"), truth, full,
                       {"no_longitudinal": without, "first_born": born}, full)


def normalized_phase_overlap(a, b):
    product = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.vdot(a, b).real / product) if product > 1e-24 else None


def recover_reduced(y, rho):
    intercept, slope = np.linalg.solve(
        np.column_stack((np.ones(2), y)), y / rho,
    )
    d = intercept / slope
    q = np.sqrt(1.0 / intercept)
    b = d * (q - 1.0)
    return b, d


def exact_witness(pair, truth, target_wave):
    n, p = pair.u
    wave_p = rf_wave(intrinsic_load(p, bridge=Y_SWEEP))
    wave_n = rf_wave(intrinsic_load(n, bridge=Y_SWEEP))
    equivalent = DRIFT @ CAYLEY @ bridge_projectivity(p) @ np.linalg.inv(
        bridge_projectivity(n)
    ) @ CAYLEY
    wave_alt = rf_wave(intrinsic_load(n, bridge=Y_SWEEP), equivalent)
    wrong_three = fit_projectivity(mobius(CAYLEY, truth[0, [0, 1, 3]]), target_wave[1, [0, 1, 3]])
    a3 = rf_wave(truth[0], wrong_three)

    relative = swap_relative_axis(truth)
    rho = relative[1, 3:5]
    b, d = recover_reduced(np.array([Y, Y_HELD]), rho)
    new_d = 1.12 * d
    same_one = np.sqrt(rho[0] / Y * (1.0 + Y / new_d))
    alt_b = new_d * (same_one - 1.0)
    alt_a = truth[1, 0] + alt_b**2 / new_d
    confounded = np.array([[alt_a, alt_b], [alt_b, new_d - HIDDEN]])
    held = rf_wave(device_states(confounded))
    q_minus, q_plus = 1 + n[0, 1] / (n[1, 1] + HIDDEN), 1 + p[0, 1] / (p[1, 1] + HIDDEN)
    slope_ratio = (q_plus / q_minus)**2
    witness = {
        "bare_bridged_separation_fit": float(abs(wave_p[3] - wave_n[3])),
        "swap_fit_same_bridge_sweep_max_abs": float(np.max(abs(wave_alt - wave_p))),
        "same_bridge_alternate_adapter_norm": float(adapter_norm(equivalent)),
        "same_bridge_affine_gain": complex_list(slope_ratio),
        "three_distinct_readings_fit_max_abs": float(np.max(abs(
            a3[[0, 1, 3]] - target_wave[1, [0, 1, 3]]
        ))),
        "three_reading_alternate_adapter_norm": float(adapter_norm(wrong_three)),
        "additional_ground_control_wrong_branch_error": float(abs(a3[2] - target_wave[1, 2])),
        "one_mixed_wave_hidden_parameter_trade_train_error": float(abs(held[3] - target_wave[1, 3])),
        "one_mixed_wave_hidden_parameter_trade_held_error": float(abs(held[4] - target_wave[1, 4])),
        "one_mixed_wave_hidden_parameter_trade_min_HermU": float(np.linalg.eigvalsh(
            (confounded + confounded.conj().T) / 2,
        )[0]),
        "two_phase_recovery_hidden_error": float(abs(d - (p[1, 1] + HIDDEN))),
        "two_phase_recovery_cross_error": float(abs(b - p[0, 1])),
        "co_only_data_separation": float(np.linalg.norm(target_wave[1, :3] - target_wave[0, :3])),
    }
    assert witness["swap_fit_same_bridge_sweep_max_abs"] < 2e-11
    assert witness["three_distinct_readings_fit_max_abs"] < 2e-11
    assert witness["one_mixed_wave_hidden_parameter_trade_train_error"] < 2e-11
    return witness, np.stack([wave_p, wave_n, wave_alt]), a3


def score_noise(pair, target_wave, rng):
    relative_candidates = swap_relative_axis(np.stack([device_states(u) for u in pair.candidate]))
    stale_prediction = predict_from_stale(pair.candidate)
    draws, observations, clean_predictions = {}, [], []
    for actual in range(2):
        predicted = predict_all(target_wave[actual, :3], relative_candidates)
        clean_predictions.append(predicted)
    for sigma in NOISE:
        counts = []
        for actual in range(2):
            repeats = 1 if sigma == 0 else 256
            observed = target_wave[actual] + noise_like(rng, sigma, (repeats, target_wave.shape[1]))
            predictions = predict_all(observed[:, :3], relative_candidates)
            distances = abs(predictions[:, :, 3] - observed[:, 3])
            choices = np.argmin(distances, axis=0)
            margin = (distances[1 - actual] - distances[actual])
            stale = np.argmin(abs(stale_prediction[:, None] - observed[:, 3]), axis=0)
            held = np.linalg.norm(predictions[actual, :, 4:6] - target_wave[actual, 4:6], axis=-1)
            wrong_held = np.linalg.norm(predictions[1 - actual, :, 4:6] - target_wave[actual, 4:6], axis=-1)
            selected = predictions[choices, np.arange(repeats)]
            equality = np.max(abs(predictions[0, :, 3] - predictions[1, :, 3])) < 1e-11
            counts.append({
                "actual_sign": -1 if actual == 0 else 1, "wave_repeats": repeats,
                "correct_with_anchors": (
                    int(np.count_nonzero(choices == actual)) if not (pair.is_null or equality) else None
                ),
                "correct_with_stale_upstream": int(np.count_nonzero(stale == actual)) if not pair.is_null else None,
                "branch_separation_wave_median": float(np.median(abs(predictions[0, :, 3] - predictions[1, :, 3]))),
                "decision_margin_wave_median": float(np.median(margin)),
                "correct_held_joint_error_median": float(np.median(held)),
                "wrong_held_joint_error_median": float(np.median(wrong_held)),
                "selected_held_joint_error_median": float(np.median(
                    np.linalg.norm(selected[:, 4:6] - target_wave[actual, 4:6], axis=-1),
                )),
                "correct_held_both_phases_rms": float(np.sqrt(np.mean(abs(
                    predictions[actual, :, 4:6] - target_wave[actual, 4:6]
                )**2))),
            })
            observations.append(observed[0])
        draws[str(sigma)] = counts
    return draws, np.asarray(clean_predictions), np.asarray(observations)


def ablate(pair, raw_truth):
    measurements = {}
    diag_only = pair.u * np.eye(2)[None, :, :]
    for name, values in dict(no_cross=diag_only, **pair.alternative).items():
        comparable = pair.u if name in ("no_feedback", "no_cross") else pair.ablation_reference
        reference = swap_relative_axis(np.stack([device_states(u) for u in comparable]))
        full = reference[1, 3:] - reference[0, 3:]
        alternative = swap_relative_axis(np.stack([device_states(u) for u in values]))
        difference = alternative[1, 3:] - alternative[0, 3:]
        full_raw = np.stack([anchored_wave(rel, obs[:3])
                             for rel, obs in zip(reference, raw_truth)])
        alternative_raw = np.stack([anchored_wave(rel, obs[:3])
                                    for rel, obs in zip(alternative, raw_truth)])
        raw_odd = raw_truth[1, 4:6] - raw_truth[0, 4:6]
        full_odd = full_raw[1, 4:6] - full_raw[0, 4:6]
        alternative_odd = alternative_raw[1, 4:6] - alternative_raw[0, 4:6]
        measurements[name] = {
            "fit_bridge_odd_wire_ratio": (
                float(abs(difference[0]) / abs(full[0])) if abs(full[0]) > 1e-12 else None
            ),
            "fit_bridge_odd_complex_ratio": (
                complex_list(difference[0] / full[0]) if abs(full[0]) > 1e-12 else None
            ),
            "held_odd_relative_error": (
                float(np.linalg.norm(difference[1:3] - full[1:3]) / np.linalg.norm(full[1:3]))
                if np.linalg.norm(full[1:3]) > 1e-12 else None
            ),
            "full_cross_admittance": complex_list(comparable[:, 0, 1]),
            "arm_cross_admittance": complex_list(values[:, 0, 1]),
            "reference_held_raw_odd_error": wave_error(full_odd, raw_odd),
            "arm_held_raw_odd_error": wave_error(alternative_odd, raw_odd),
            "arm_held_raw_joint_error": wave_error(alternative_raw[:, 4:6], raw_truth[:, 4:6]),
        }
    return measurements


def summarize(pair, rng):
    local = np.stack([device_states(u) for u in pair.u])
    target = rf_wave(local)
    mirror_error = float(np.linalg.norm(pair.u[0] - SIGN @ pair.u[1] @ SIGN))
    expanded = np.asarray([
        [direct_schur(u, bridge=Y, hidden=HIDDEN)[0],
         direct_schur(u, bridge=Y_HELD, hidden=HIDDEN)[0],
         direct_schur(u, bridge=Y, hidden=HIDDEN_HELD)[0]] for u in pair.u
    ])
    schur_error = float(np.max(abs(expanded - local[:, 3:6])))
    assert schur_error < 2e-11
    anchor_signals = abs(target[1, :3, None] - target[1, None, :3])
    spacing = float(np.min(anchor_signals[np.triu_indices(3, 1)]))
    minus, plus = pair.u
    estimates, algebraic_predictions, observed = score_noise(pair, target, rng)
    algebraic_gap = abs(4 * Y * plus[0, 1] / (plus[1, 1] + HIDDEN))
    observed_gap = abs(local[1, 3] - local[0, 3])
    weights = [
        np.prod([(target[1, 3] - target[1, l]) / (target[1, j] - target[1, l])
                 for l in range(3) if l != j])
        for j in range(3)
    ]
    if not pair.is_null and observed_gap > 1e-10:
        invariants, sweep_waves, a3 = exact_witness(pair, local, target)
    else:
        sweep_waves = np.stack([rf_wave(intrinsic_load(u, bridge=Y_SWEEP))
                                for u in (plus, minus, minus)])
        invariants, a3 = {}, target[0].copy()
    identical_model = predict_all(target[1, :3], swap_relative_axis(local))
    fields = np.stack([
        [direct_schur(u, bridge=y, hidden=h)[1]
         for y, h in ((Y, HIDDEN), (Y_HELD, HIDDEN), (Y, HIDDEN_HELD))] for u in pair.u
    ])
    stats = {
        "pair_id": pair.pair_id,
        "family": pair.family,
        "row_ids": pair.row_ids,
        "is_null": pair.is_null,
        "mirror_matrix_difference_abs": mirror_error,
        "direct_schur_error_abs": schur_error,
        "correct_anchoring_error_abs": wave_error(identical_model[1], target[1]),
        "minimum_anchor_spacing_raw": spacing,
        "b_reference": complex_list(plus[0, 1]),
        "d_reference_with_hidden": complex_list(plus[1, 1] + HIDDEN),
        "nonzero_bridge_branch_gap_admittance": float(observed_gap),
        "predicted_bridge_branch_gap_admittance": float(algebraic_gap),
        "bridge_branch_gap_raw": float(abs(target[1, 3] - target[0, 3])),
        "held_phase_branch_gap_raw": float(abs(target[1, 4] - target[0, 4])),
        "held_hidden_branch_gap_raw": float(abs(target[1, 5] - target[0, 5])),
        "local_anchor_noise_amplification": float(np.sqrt(1 + np.linalg.norm(weights)**2)),
        "held_candidate_odd_phase_alignment": normalized_phase_overlap(
            swap_relative_axis(local)[1, 4:6] - swap_relative_axis(local)[0, 4:6],
            swap_relative_axis(np.stack([device_states(u) for u in pair.candidate]))[1, 4:6]
            - swap_relative_axis(np.stack([device_states(u) for u in pair.candidate]))[0, 4:6],
        ),
        "analysis": invariants,
        "noise": estimates,
        "physical_ablation": ablate(pair, target),
    }
    return stats, {
        "local_admittance": local, "target_raw_wave": target, "fit_predicted_wave": algebraic_predictions,
        "wave_example_by_sigma_and_material": observed.reshape(len(NOISE), 2, -1),
        "single_topology_wave": sweep_waves, "three_state_wrong_branch_wave": a3,
        "known_source_hidden_voltage": fields,
    }


def circuit_counterexamples():
    a, b, d0 = 1.15, 0.15, 0.62
    plus = np.array([[a, b], [b, d0]])
    minus = SIGN @ plus @ SIGN
    truth = rf_wave(device_states(plus))
    opposite = rf_wave(device_states(minus))
    change = truth - opposite
    # A strictly passive state-dependent adapter can counterfeit the entire sequence.
    norm = []
    counterfeited = []
    for load, correction in zip(device_states(minus), change):
        disturbed = reciprocal_adapter(DRIFT).copy()
        disturbed[0, 0] += correction
        norm.append(np.linalg.norm(disturbed, 2))
        current = error_matrix(disturbed[0, 0], disturbed[0, 1], disturbed[1, 1])
        counterfeited.append(rf_wave(load, current))
    assert max(norm) < 1
    # A shunt slaved to bridge admittance: electrically equivalent to two passive
    # admittances in series for real b>0 and d0+HIDDEN>0 at this frequency.
    d = d0 + HIDDEN
    g_leak = 4 * b * Y_SWEEP / (d + Y_SWEEP)
    pure_bridge_plus = rf_wave(intrinsic_load(plus, bridge=Y_SWEEP))
    pure_bridge_with_leak = rf_wave(intrinsic_load(minus, bridge=Y_SWEEP) + g_leak)
    held_h = rf_wave(intrinsic_load(plus, bridge=Y, hidden=HIDDEN_HELD))
    held_h_leak = rf_wave(intrinsic_load(minus, bridge=Y, hidden=HIDDEN_HELD) + 4 * b * Y / (d + Y))
    gate = float(abs(held_h - held_h_leak))
    calibration = {
        "S_maximum_singular_value_for_state_dependent_counterexample": float(max(norm)),
        "state_dependent_upstream_counterfeit_max_wave_difference": float(np.max(
            abs(np.asarray(counterfeited) - truth),
        )),
        "synchronized_passive_leak_max_same_hidden_phase_sweep_difference": float(np.max(
            abs(pure_bridge_with_leak - pure_bridge_plus),
        )),
        "synchronized_passive_leak_error_when_hidden_termination_changed": gate,
        "smallest_real_leak_admittance_over_sweep": float(np.min(g_leak.real)),
    }
    assert calibration["state_dependent_upstream_counterfeit_max_wave_difference"] < 2e-14
    assert calibration["synchronized_passive_leak_max_same_hidden_phase_sweep_difference"] < 2e-14
    assert gate > 1e-5
    return calibration, np.stack([truth, opposite, counterfeited]), np.stack(
        [pure_bridge_plus, pure_bridge_with_leak],
    )


def replay(prior):
    open_data = np.load(prior / "pilot_data/pilot_open_pec_port_blocks.npz")
    error = {}
    for name in ("open", "pec"):
        k = f"n8_q8__{name}_g12__strong__"
        a, c = (open_data[k + arm + "_deltaS"] for arm in ("A", "C"))
        error[name] = float(np.linalg.norm(c - a) / np.linalg.norm(a))
    te = np.load(prior / "pilot_te_observables.npz")
    odd = {}
    for polarization in ("TE", "TM"):
        i, j = [tuple(np.argwhere(te["observation_id"] == (
            f"pmv2d_20261206_ellipse_a025ml_eps5_rot{h}_g38_base_{polarization}_pw2x2_clean"
        ))[0]) for h in ("+45", "-45")]
        odd[polarization] = complex_list((te["far"][i][0, 0, 0] - te["far"][j][0, 0, 0]) / 2)
    return {
        "archived_open_PEC_feedback_omission_relative_raw_wave": error,
        "archived_small_ellipse_angular_odd": odd,
        "archived_angular_odd_magnitude_ratio": float(np.linalg.norm(odd["TE"]) / np.linalg.norm(odd["TM"])),
    }


def physical_holdouts(inputs):
    checks = {}
    vector_file = inputs / "vector_hidden_holdout.npz"
    if vector_file.is_file():
        with np.load(vector_file) as data:
            direct = data["y_in"]
            states = [intrinsic_load(u, bridge=Y, hidden=HIDDEN_HELD) for u in data["u_target"]]
            discrepancy = float(np.max(abs(direct - states)))
            assert discrepancy < 2e-11
            inside = data["support_mask"]
            field = data["e_field"][:, inside, :]
            checks["3D_direct_hidden_holdout"] = {
                "ids": data["ids"].tolist(),
                "input_admittance": complex_list(direct),
                "intrinsic_reflection": complex_list(data["reflection"]),
                "raw_wave_from_direct_load": complex_list(rf_wave(direct)),
                "input_admittance_difference_direct_vs_reduction": discrepancy,
                "raw_wave_difference_mirror_branches": float(abs(np.diff(rf_wave(direct))[0])),
                "wrong_branch_inside_E_relative": wave_error(field[0], field[1]) / float(np.linalg.norm(field[1])),
            }
    te_file = inputs / "te_field_cases.npz"
    if te_file.is_file():
        with np.load(te_file) as fields, np.load(inputs / "te_physical.npz") as ports:
            ids = fields["ids"]
            index = [ports["ids"].tolist().index(tag) for tag in ids]
            y_in = 1.0 / fields["v_loaded"][:, 0]
            expected = np.array([intrinsic_load(ports["u_target"][i], bridge=Y) for i in index])
            discrepancy = float(np.max(abs(y_in - expected)))
            assert discrepancy < 2e-11
            field = fields["e_loaded"] / fields["v_loaded"][:, 0, None, None, None]
            footprint = fields["fraction"]
            details = []
            for start in range(0, len(ids), 2):
                outside = (footprint[start] + footprint[start + 1]) == 0
                left, right = field[start:start + 2]
                detail = {"ids": ids[start:start + 2].tolist()}
                for name, mask in (("within_union", ~outside), ("outside_union", outside)):
                    detail[name + "_wrong_sign_E_rel"] = (
                        wave_error(left[:, mask], right[:, mask]) / float(np.linalg.norm(right[:, mask]))
                    )
                details.append(detail)
            checks["2D_TE_loaded_state"] = {
                "ids": ids.tolist(), "input_admittance": complex_list(y_in),
                "loaded_port_relation_relative_error": discrepancy,
                "field_comparison_on_exported_cells_at_unit_left_voltage": details,
            }
    return checks


def vector_resistance_scan(inputs):
    """Matched fine/coarse fixed-current data, with a known series resistance."""
    file = inputs / "vector_physical.npz"
    if not file.is_file():
        return []
    rows = []
    with np.load(file) as data:
        for i, obj in enumerate(data["ids"]):
            if data["branch_sign"][i] != 1:
                continue
            fine_delta, coarse_delta = data["d_z_target"][i], data["d_z_candidate"][i]
            for resistance in (0.035, 0.12, 0.24, 0.8, 2.0):
                z_b = data["z_b"][i] + (resistance - 0.24) * np.eye(2)
                u_b = np.linalg.inv(z_b)
                fine = np.linalg.inv(z_b + fine_delta)
                coarse = np.linalg.inv(z_b + coarse_delta)
                no_fb = u_b - u_b @ coarse_delta @ u_b
                oracle = u_b - u_b @ fine_delta @ u_b
                state_truth = rf_wave(device_states(fine))
                predictions = [
                    anchored_wave(swap_relative_axis(device_states(candidate)), state_truth[:3])
                    for candidate in (coarse, no_fb, oracle)
                ]
                held = slice(4, 6)
                mesh = wave_error(predictions[0][held], state_truth[held])
                omission = wave_error(predictions[2][held], state_truth[held])
                gap = wave_error(predictions[1][held], predictions[0][held])
                rows.append({
                    "object": str(obj), "series_R": resistance,
                    "port_loop_norm": float(np.linalg.norm(u_b @ fine_delta, 2)),
                    "full_coarse_held_wave_error": mesh,
                    "without_feedback_coarse_held_wave_error": wave_error(
                        predictions[1][held], state_truth[held],
                    ),
                    "oracle_feedback_omission_held_wave_error": omission,
                    "coarse_full_vs_omit_held_wave_separation": gap,
                    "coarse_split_over_observed_mesh_error": gap / max(mesh, 1e-20),
                })
    return rows


def vector_mesh_feedback(inputs):
    archive = inputs / "vector_pec_near_refined.npz"
    if not archive.is_file():
        return []
    with np.load(archive) as data:
        state = np.stack([device_states(u) for u in data["u_target"]])
        reference = rf_wave(state)
        candidates = ("u_target_n9_same_z_b", "u_no_feedback", "u_no_feedback_n9_same_z_b")
        predicted = np.stack([
            np.stack([anchored_wave(swap_relative_axis(device_states(u)), anchor[:3])
                      for u, anchor in zip(data[key], reference)])
            for key in candidates
        ])
        grid, omitted, both = predicted - reference
        return [{
            "state_index": j, "raw_anchored_grid_error": float(np.linalg.norm(grid[:, j])),
            "raw_anchored_feedback_omission_error": float(np.linalg.norm(omitted[:, j])),
            "raw_anchored_grid_and_omission_error": float(np.linalg.norm(both[:, j])),
            "raw_anchored_omission_to_grid": float(
                np.linalg.norm(omitted[:, j]) / np.linalg.norm(grid[:, j]),
            ),
            "raw_anchored_grid_and_omission_alignment": normalized_phase_overlap(grid[:, j], omitted[:, j]),
        } for j in (3, 4, 5)]


def save_report(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    found = list(legacy_pairs(args.prior))
    if not args.replay_only:
        found.extend(new_pairs(args.inputs / "te_physical.npz", "new_2D_TE"))
        found.extend(new_pairs(args.inputs / "vector_physical.npz", "new_3D_vector"))
        if (args.inputs / "te_shrink.npz").is_file():
            found.extend(shrink_pairs(args.inputs / "te_shrink.npz"))
    assert len(set(pair.pair_id for pair in found)) == len(found)
    random = np.random.default_rng(5812606)
    detailed, arrays = zip(*(summarize(pair, random) for pair in found))
    false, rfs, leak = circuit_counterexamples()
    diagnostics = {
        "state_names": ["ground_0", "ground_055", "ground_155", "mixed_fit",
                        "mixed_phase_holdout", "mixed_hidden_holdout", "hidden_only_holdout"],
        "controls": list(ANCHORS),
        "fit_bridge": complex_list(Y),
        "held_bridge": complex_list(Y_HELD),
        "hidden_ground": HIDDEN,
        "held_hidden_ground": HIDDEN_HELD,
        "upstream_adapters_scattering_norm": {
            "previous_reference": float(adapter_norm(STALE)), "as_acquired": float(adapter_norm(DRIFT)),
        },
        "replay": replay(args.prior),
        "source_counterexamples": false,
        "direct_physical_comparison": physical_holdouts(args.inputs) if not args.replay_only else {},
        "vector_series_resistance_scan": vector_resistance_scan(args.inputs) if not args.replay_only else [],
        "vector_refined_feedback_test": vector_mesh_feedback(args.inputs) if not args.replay_only else [],
        "pairs": detailed,
    }
    assert max(diagnostics["upstream_adapters_scattering_norm"].values()) < 1
    save_report(args.output / "summary.json", diagnostics)
    archive = {key: np.stack([row[key] for row in arrays]) for key in arrays[0]}
    np.savez_compressed(
        args.output / "scalar_wave_replay.npz",
        pairs=np.array([pair.pair_id for pair in found]),
        state_names=np.array(diagnostics["state_names"]),
        bare_u=np.stack([pair.u for pair in found]),
        candidate_u=np.stack([pair.candidate for pair in found]),
        same_bridge_admittances=Y_SWEEP,
        hidden=np.array([HIDDEN, HIDDEN_HELD]),
        complete_nuisance_counterexamples=rfs,
        topology_leak_counterexample=leak,
        noise_rms=NOISE,
        **archive,
    )
    for row in detailed:
        failures = row["analysis"]
        w = row["noise"]["0.0"][1]
        print(f'{row["pair_id"]}: raw separation {row["bridge_branch_gap_raw"]:.3g}, '
              f'same-topology wrong-branch {failures.get("swap_fit_same_bridge_sweep_max_abs", 0):.3g}, '
              f'held correct/wrong {w["correct_held_joint_error_median"]:.3g}/'
              f'{w["wrong_held_joint_error_median"]:.3g}')
    if not (args.replay_only or args.no_figures):
        from plot import create_figures
        create_figures(args.output, args.inputs)


if __name__ == "__main__":
    main()
