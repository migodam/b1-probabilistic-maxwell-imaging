"""Offline Stage 1 acquisition and endpoint review using independent disk replay."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from independent_review import (
    cie_terms,
    disk_operators,
    exact_material_tangent,
    file_hash,
    solve_current_system,
    receiver_spaces,
    relative_error,
)


def save_json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


def original_operators(private):
    side, width, k = (private[key].item() for key in ("n", "width", "k"))
    operators = list(disk_operators(side, width, k, private["source_angles"], private["receivers_xy"]))
    operators[2] *= private["incident_scale"].item()
    return operators


def indices(private, label):
    return np.ix_(private[f"{label}_rx"], private[f"{label}_tx"])


def weighted_l2(values, weights):
    return np.linalg.norm(np.sqrt(weights) * values)


def materials_metrics(chi, private):
    truth = private["chi_true"].ravel()
    support = private["support_fraction"].ravel()
    scores = {"full_relative_l2": relative_error(chi, truth),
              "support_relative_l2": float(weighted_l2(chi - truth, support) / weighted_l2(truth, support)),
              "background_rms": float(weighted_l2(chi - truth, 1 - support) / np.sqrt((1 - support).sum()))}
    for label in ("strong", "feature", "cavity", "annulus"):
        mask = private[f"{label}_fraction"].ravel()
        if not np.any(mask):
            continue
        error = chi - truth
        scores[label + "_rms"] = float(weighted_l2(error, mask) / np.sqrt(mask.sum()))
        scores[label + "_contrast_mean"] = float((mask @ chi) / mask.sum())
        scores[label + "_truth_mean"] = float((mask @ truth) / mask.sum())
    if "feature_contrast_mean" in scores and "annulus_contrast_mean" in scores:
        denom = scores["feature_truth_mean"] - scores["annulus_truth_mean"]
        if denom:
            scores["feature_normalized_prominence"] = (scores["feature_contrast_mean"] - scores["annulus_contrast_mean"]) / denom
    return scores


def stage_acquisition(stage, parent_tm, ld_root):
    manifest = json.loads((stage / "manifest.json").read_text())
    results = []
    parent_set = {"closed_shell", "open_cavity", "strong_weak", "austria_eps5"}
    public_keys = {
        "Y", "tx_angles", "rx_xy", "n", "width", "k", "upper", "incident_scale",
        "noise_sigma", "noise_relative", "observation_id",
    }
    full_noise = {}
    for item in sorted(manifest["observations"], key=lambda item: (item["case"], item["aperture"])):
        case, aperture = item["case"], item["aperture"]
        obs_path = stage / "public" / (item["observation_id"] + ".npz")
        answer_path = stage / "private" / (case + ".npz")
        with np.load(obs_path) as obs, np.load(answer_path) as private:
            assert public_keys <= set(obs.files) <= public_keys | {"noise_family"}
            assert item["observation_id"] == obs["observation_id"].item()
            train_rx, train_tx = (private[f"train_{aperture}_{axis}"] for axis in ("rx", "tx"))
            np.testing.assert_array_equal(train_rx, item["train_rx"])
            np.testing.assert_array_equal(train_tx, item["train_tx"])
            np.testing.assert_array_equal(private["source_angles"][train_tx], obs["tx_angles"])
            np.testing.assert_array_equal(private["receivers_xy"][train_rx], obs["rx_xy"])
            cleanup = private["Y_clean"]
            observation = obs["Y"]
            training_clean = cleanup[np.ix_(train_rx, train_tx)]
            sigma_expected = .10 * np.sqrt(np.mean(abs(training_clean)**2))
            sigma_used = obs["noise_sigma"].item()
            np.testing.assert_allclose(sigma_used, sigma_expected, rtol=1e-13)
            realized_noise = relative_error(observation, training_clean)
            noise_direction = (observation - training_clean) / sigma_used
            shape = tuple(item["shape"])
            assert shape == observation.shape and shape == (train_rx.size, train_tx.size)
            assert not np.intersect1d(private["held_source_tx"], train_tx).size
            assert not np.intersect1d(private["held_receiver_rx"], train_rx).size
            assert not np.intersect1d(private["both_held_tx"], train_tx).size
            assert not np.intersect1d(private["both_held_rx"], train_rx).size
            assert np.all((0 <= private["chi_true"]) & (private["chi_true"] <= obs["upper"].item()))
            for region in ("support", "strong", "feature", "cavity", "annulus"):
                mask = private[f"{region}_fraction"]
                assert mask.shape == private["chi_true"].shape
                assert np.all((0 <= mask) & (mask <= 1))
            np.testing.assert_allclose(private["modes"] @ private["truth_scales"], private["chi_true"], atol=1e-14, rtol=0)
            if "chi_fine" in private:
                n = obs["n"].item()
                q = private["chi_fine"].reshape(n, 3, n, 3).mean(axis=(1, 3))
                np.testing.assert_allclose(q.ravel(), private["chi_true"], atol=1e-14, rtol=0)
            if aperture == "full":
                full_noise[case] = (train_rx, train_tx, noise_direction)
                pair_difference = None
            else:
                full_rows, full_cols, full_gaussian = full_noise[case]
                rpos = np.nonzero(full_rows[:, None] == train_rx)[0]
                cpos = np.nonzero(full_cols[:, None] == train_tx)[0]
                matched = full_gaussian[np.ix_(rpos, cpos)]
                pair_difference = float(np.max(abs(matched - noise_direction)))
                np.testing.assert_allclose(matched, noise_direction, rtol=0, atol=3e-14)
            if case in parent_set:
                saved_name = "austria" if case == "austria_eps5" else case
                with np.load(parent_tm / f"data/public/{saved_name}__{aperture}.npz") as old:
                    np.testing.assert_array_equal(observation, old["Y"])
            if case == "multibody_3p5l":
                with np.load(ld_root / "observations/ld26_multibody_3p5l__A__h50.npz") as old:
                    idx, = np.flatnonzero(old["f_ghz"] == 3.0)
                    np.testing.assert_array_equal(cleanup, old["clean"][idx])
            results.append({
                "id": item["observation_id"],
                "public_sha256": file_hash(obs_path),
                "private_sha256": file_hash(answer_path),
                "source_only_port_count_on_training_receivers": int(train_rx.size * private["held_source_tx"].size),
                "receiver_only_port_count_on_training_sources": int(train_tx.size * private["held_receiver_rx"].size),
                "both_held_port_count": int(private["both_held_rx"].size * private["both_held_tx"].size),
                "full_half_same_normalized_draw_max_abs_difference": pair_difference,
                "realized_noise_relative": realized_noise,
                "original_parent_y_identical": case in parent_set,
                "archived_multibody_clean_identical": case == "multibody_3p5l",
            })
    assert len(results) == 16 and len(full_noise) == 8 and len(set(manifest["specimen_family"].values())) == 5
    return results


ARMS = ("no_loss", "full_space", "free_complex", "selective", "multistart")
METHODS = ("cie_hard", "cie_soft", "dbim")


def external_port_metrics(prediction, private, aperture):
    clean = private["Y_clean"]
    regions = {
        "used_clean": indices(private, f"train_{aperture}"),
        "unseen_sources": np.ix_(private[f"train_{aperture}_rx"], private["held_source_tx"]),
        "unseen_receivers": np.ix_(private["held_receiver_rx"], private[f"train_{aperture}_tx"]),
        "unseen_both": indices(private, "both_held"),
    }
    result = {name: relative_error(prediction[subset], clean[subset]) for name, subset in regions.items()}
    result["held_mean"] = (result["unseen_sources"] + result["unseen_receivers"]) / 2
    return result


def train_operators(physical, train_rx, train_tx):
    matrix, port, incident = physical
    return matrix, port[train_rx], incident[:, train_tx]


def replay_path(public_path, private, item, physical, variants, runs, arm, method):
    identifier = item["observation_id"]
    aperture = item["aperture"]
    stem = identifier + "__" + method + "__" + arm
    ledger = json.loads((runs / (stem + ".json")).read_text())
    assert ledger["public_sha256"] == file_hash(public_path)
    assert ledger["arm"] == arm and ledger["method"] == method and ledger["observation_id"] == identifier
    assert ledger["cap_cpu_s"] == 10.0 and ledger["doses"] == [.6, .15]
    failures = []
    with np.load(runs / (stem + ".npz"), allow_pickle=False) as trace, np.load(public_path) as public:
        assert trace["observation_id"].item() == identifier
        assert np.all(np.diff(trace["cpu_s"]) >= 0)
        assert np.all(np.diff(trace["wall_s"]) >= 0)
        assert np.all(np.diff(trace["audit_cpu_s"]) >= 0)
        coordinates = trace["chi"]
        doses = trace["dose"]
        npoints = coordinates.shape[0]
        kind = trace["kind"]
        dimensions = int(public["n"])**2
        assert coordinates.shape == (npoints, dimensions)
        assert npoints == ledger["trace_points"]
        upper = public["upper"].item()
        assert np.all((0 <= coordinates.real) & (coordinates.real <= upper))
        if arm == "selective":
            assert np.all(coordinates.imag == 0)
            for row, gamma in zip(coordinates, doses):
                assert np.all((1j * gamma * row).imag >= 0)
            expected_effective = (1 + 1j * doses[:, None]) * coordinates.real
        elif arm == "free_complex":
            assert np.all((0 <= coordinates.imag) & (coordinates.imag <= upper * doses[:, None] + 1e-14))
            assert np.all(coordinates[doses == 0].imag == 0)
            expected_effective = coordinates
        else:
            assert np.all(coordinates.imag == 0)
            expected_effective = coordinates.real
        np.testing.assert_array_equal(trace["chi_effective"], expected_effective)
        assert np.all(coordinates[0] == 0)
        assert kind[0] == "seed"
        observed = public["Y"]
        train_rx = private[f"train_{aperture}_rx"]
        train_tx = private[f"train_{aperture}_tx"]
        original = train_operators(physical, train_rx, train_tx)
        current_replays = {}
        if method.startswith("cie"):
            _, visible, offset, _, _ = receiver_spaces(original[1], observed, public["n"].item(),
                                                     public["noise_relative"].item(), 1)
            actual_q = trace["profile_visible"]
            projector_error = relative_error(actual_q @ actual_q.conj().T, visible @ visible.conj().T)
            np.testing.assert_allclose(trace["profile_offset"], offset, atol=1e-10)
            assert projector_error < 1e-10
        else:
            projector_error = None
        events = [event for event in ledger["events"] if event["event"] == "segment_start"]
        stage_start, = np.nonzero(np.isin(kind, ("seed", "transfer")))
        assert len(stage_start) == len(events)
        for index, event in zip(stage_start, events):
            assert doses[index] == event["dose"]
            if arm in ("no_loss", "multistart"):
                assert event["dose"] == 0
            elif event["slot"][0] < .25:
                assert event["dose"] == .6
            elif event["slot"][0] < .50:
                assert event["dose"] == .15
            else:
                assert event["dose"] == 0
        if arm == "multistart":
            width = public["width"].item()
            side = public["n"].item()
            axis = (np.arange(side) + .5) * width / side - width / 2
            centers = np.column_stack((np.tile(axis, side), np.repeat(axis, side)))
            seeds = np.nonzero(kind == "seed")[0]
            for sequence, seed in enumerate(seeds):
                if sequence == 0:
                    expected = np.zeros(dimensions)
                elif sequence == 1:
                    expected = np.full(dimensions, .6)
                else:
                    seed_center = [(-1)**sequence * width / 6, 0]
                    expected = 1.2 * np.exp(-np.sum((centers - seed_center)**2, axis=1) / (2 * (.22 * width)**2))
                np.testing.assert_allclose(coordinates[seed], expected, atol=1e-14)
                assert trace["restart"][seed] == sequence
                if method.startswith("cie"):
                    end = seeds[sequence + 1] if sequence + 1 < len(seeds) else npoints
                    if not np.any(kind[seed:end] == "step"):
                        failures.append(f"restart {sequence} did not apply a funded CIE step")
        paid = []
        funded_scores = []
        max_origin_replay_error = 0.0
        max_native_prediction_error = 0.0
        max_native_field_error = 0.0
        max_native_defect = 0.0
        real_candidates = trace["audited_chi"]
        audit_slots = trace["audit_slot"]
        audit_ids = trace["audit_index"]
        audit_cpu = trace["audit_cpu_s"]
        admissible = trace["audit_admissible"]
        state_defects = trace["audit_state_defect"]
        audit_misfit = trace["audit_misfit"]
        saved_audit_ports = trace["audited_Y"]
        native_J = trace["checkpoint_native_J"]
        native_U = trace["checkpoint_native_U"]
        native_prediction = trace["native_Y"]
        objectives = trace["objective"]
        np.testing.assert_array_equal(real_candidates, coordinates[audit_ids].real)
        assert audit_slots[0] == "initial" and audit_ids[0] == 0
        assert len(set(audit_slots.tolist())) == len(audit_slots)
        assert set(audit_slots).issubset({"initial", "0.25", "0.50", "0.75", "1.00"})
        assert np.all(audit_cpu >= trace["cpu_s"][audit_ids])
        for audit_index, (trace_id, chi) in enumerate(zip(audit_ids, real_candidates)):
            token = chi.tobytes()
            if token not in current_replays:
                current_replays[token] = solve_current_system(chi, physical)[0]
            full_ports = current_replays[token]
            used_ports = full_ports[np.ix_(train_rx, train_tx)]
            replay_error = float(np.linalg.norm(used_ports - saved_audit_ports[audit_index]) / np.linalg.norm(observed))
            if np.isfinite(audit_misfit[audit_index]):
                assert replay_error < 1e-10
                max_origin_replay_error = max(max_origin_replay_error, replay_error)
                original_error = relative_error(used_ports, observed)
                np.testing.assert_allclose(original_error, audit_misfit[audit_index], atol=1e-11)
            else:
                original_error = relative_error(used_ports, observed)
                failures.append(f"original audit slot {audit_slots[audit_index]} failed online but completed in replay")
            is_paid = (audit_cpu[audit_index] <= ledger["cap_cpu_s"] and np.isfinite(audit_misfit[audit_index])
                       and state_defects[audit_index] <= 1e-8)
            assert is_paid == admissible[audit_index]
            if is_paid:
                paid.append((original_error, audit_index))
                local_scores = external_port_metrics(full_ports, private, aperture)
                local_scores.update(materials_metrics(chi, private))
                local_scores["train_noisy_original_error"] = original_error
                funded_scores.append({"index": audit_index, "cpu_s": float(audit_cpu[audit_index]),
                                      "online_train_error": float(audit_misfit[audit_index]),
                                      "scores": local_scores})
            stage = np.searchsorted(stage_start, trace_id, side="right") - 1
            gamma = doses[trace_id]
            ops = original
            if gamma and arm == "full_space":
                ops = train_operators(variants[float(gamma)], train_rx, train_tx)
            G, S, B = ops
            J = native_J[audit_index]
            U = B + G @ J
            pred = S @ J
            norm_obs = np.linalg.norm(observed)
            pred_error = float(np.linalg.norm(pred - native_prediction[trace_id]) / norm_obs)
            field_error = relative_error(U, native_U[audit_index])
            max_native_prediction_error = max(max_native_prediction_error, pred_error)
            max_native_field_error = max(max_native_field_error, field_error)
            assert pred_error < 1e-9 and field_error < 1e-9
            native_contrast = expected_effective[trace_id]
            defect = float(np.linalg.norm(J - native_contrast[:, None] * U) /
                           max(np.linalg.norm(J) + np.linalg.norm(native_contrast[:, None] * B), np.finfo(float).tiny))
            max_native_defect = max(max_native_defect, defect)
            if method == "dbim":
                assert defect < 1e-9
                np.testing.assert_allclose(.5 * relative_error(pred, observed)**2, objectives[trace_id], atol=1e-10)
            else:
                beta = events[stage]["beta"]
                loss = cie_terms(native_contrast, J, observed, ops, beta)[0]
                np.testing.assert_allclose(loss, objectives[trace_id], atol=1e-9)
                if method == "cie_hard":
                    assert np.linalg.norm(actual_q.conj().T @ (J - offset)) < 1e-9
        assert paid
        chosen = trace["selected_audit_index"].item()
        assert chosen == ledger["selected_audit_index"]
        expected_chosen = min(paid, key=lambda kv: (audit_misfit[kv[1]], kv[1]))[1]
        assert chosen == expected_chosen
        chosen_recomputed = next(value for value, index in paid if index == chosen)
        assert chosen_recomputed <= min(paid)[0] + 1e-10
        scoring = next(row["scores"] for row in funded_scores if row["index"] == chosen)
        raw_index = trace["raw_index"].item()
        assert raw_index == npoints - 1 == ledger["raw_index"]
        raw_chi = coordinates[raw_index].real
        if raw_chi.tobytes() not in current_replays:
            current_replays[raw_chi.tobytes()] = solve_current_system(raw_chi, physical)[0]
        raw_scoring = external_port_metrics(current_replays[raw_chi.tobytes()], private, aperture)
        raw_scoring.update(materials_metrics(raw_chi, private))
        raw_scoring["train_noisy_original_error"] = relative_error(
            current_replays[raw_chi.tobytes()][np.ix_(train_rx, train_tx)], observed
        )
        accepted = trace["accepted"] & (kind == "step")
        first_index = np.flatnonzero(accepted)
        first = None if not first_index.size else {
            "trace_index": int(first_index[0]),
            "dose": float(doses[first_index[0]]),
            "cpu_s": float(trace["cpu_s"][first_index[0]]),
            "coordinate_max": float(abs(coordinates[first_index[0]]).max()),
            "native_objective": float(objectives[first_index[0]]),
        }
        return {
            "id": identifier,
            "case": item["case"],
            "parent": item["group"],
            "aperture": aperture,
            "method": method,
            "arm": arm,
            "scores": scoring,
            "raw_original_scores": raw_scoring,
            "cap_cpu_s": ledger["cap_cpu_s"],
            "actual_cpu_s": ledger["actual_cpu_s"],
            "actual_wall_s": ledger["actual_wall_s"],
            "final_dose": ledger["final_dose"],
            "stop_reason": ledger["stop_reason"],
            "audit_slots": audit_slots.tolist(),
            "paid_audits": len(paid),
            "funded_scores": funded_scores,
            "selected_audit": int(chosen),
            "selected_restart": int(trace["restart"][audit_ids[chosen]]),
            "first_accepted_step": first,
            "candidate_is_vacuum": bool(np.all(real_candidates[chosen] == 0)),
            "max_original_training_replay_error": max_origin_replay_error,
            "max_native_prediction_replay_error": max_native_prediction_error,
            "max_native_field_replay_error": max_native_field_error,
            "max_native_state_defect": max_native_defect,
            "cie_projector_replay_error": projector_error,
            "failures": failures,
        }


def stage_endpoints(stage, runs, require_complete=True):
    manifest = json.loads((stage / "manifest.json").read_text())
    output = []
    for item in manifest["observations"]:
        item["group"] = manifest["specimen_family"][item["case"]]
        identity = item["observation_id"]
        finished = {(arm, method) for arm in ARMS for method in METHODS
                    if all((runs / f"{identity}__{method}__{arm}.{ext}").is_file() for ext in ("npz", "json"))}
        if require_complete and len(finished) != len(ARMS) * len(METHODS):
            raise FileNotFoundError(f"Incomplete online results for {identity}")
        if not finished:
            continue
        public_path = stage / "public" / (item["observation_id"] + ".npz")
        with np.load(stage / "private" / (item["case"] + ".npz")) as private:
            operators = original_operators(private)
            variants = {}
            for dose in (.6, .15):
                n, D, k = (private[key].item() for key in ("n", "width", "k"))
                alpha_rel = np.sqrt(7 + 6j * dose).imag / np.sqrt(7)
                damped = list(disk_operators(n, D, k * (1 + 1j * alpha_rel),
                                           private["source_angles"], private["receivers_xy"], incident_k=k))
                damped[2] *= private["incident_scale"].item()
                variants[dose] = damped
            for arm in ARMS:
                for method in METHODS:
                    if (arm, method) in finished:
                        output.append(replay_path(public_path, private, item, operators, variants, runs, arm, method))
    if require_complete:
        assert len(output) == 16 * len(ARMS) * len(METHODS)
    return output


def evaluate_blind_gate(rows, realized_arms=()):
    score = {}
    metric_names = ("support_relative_l2", "held_mean")
    methods = ("cie_hard", "dbim", "cie_soft")
    by_key = {(row["id"], row["method"], row["arm"]): row for row in rows}
    for arm in ARMS:
        if arm == "selective":
            continue
        paired = {method: {} for method in methods}
        missing = []
        changed_paid_prefix = []
        use_realized_prefix = arm in realized_arms
        for row in rows:
            if row["arm"] != "selective":
                continue
            baseline = by_key[row["id"], row["method"], arm]
            if use_realized_prefix:
                cap = min(row["actual_cpu_s"], row["cap_cpu_s"])
                eligible = [entry for entry in baseline["funded_scores"] if entry["cpu_s"] <= cap]
                if not eligible:
                    missing.append((row["id"], row["method"]))
                    continue
                actual_paid = min(eligible, key=lambda v: (v["online_train_error"], v["index"]))
                baseline_scores = actual_paid["scores"]
                if actual_paid["index"] != baseline["selected_audit"]:
                    changed_paid_prefix.append((row["id"], row["method"], baseline["selected_audit"], actual_paid["index"]))
            else:
                baseline_scores = baseline["scores"]
            improvements = [1 - row["scores"][key] / max(baseline_scores[key], 1e-12) for key in metric_names]
            paired[row["method"]].setdefault(row["parent"], []).append(improvements)
        per_method = {method: {parent: np.mean(values, axis=0) for parent, values in grouped.items()}
                      for method, grouped in paired.items()}
        parents = sorted(set(per_method["cie_hard"]) & set(per_method["dbim"]))
        if not use_realized_prefix:
            assert len(parents) == 5
        primary = np.array([.5 * (per_method["cie_hard"][parent] + per_method["dbim"][parent])
                            for parent in parents])
        medians = np.median(primary, axis=0)
        solver_medians = {method: np.median(list(per_method[method].values()), axis=0).tolist()
                          for method in methods}
        joint = int(np.count_nonzero(np.all(primary > 0, axis=1)))
        score[arm] = {
            "parents": parents,
            "score_order": metric_names,
            "paired_improvements": primary.tolist(),
            "median_improvement": medians.tolist(),
            "joint_positive_specimens": joint,
            "per_solver_median_improvement": solver_medians,
            "missing_paid_prefix_pairs": missing,
            "changed_paid_prefix_pairs": changed_paid_prefix,
            "passes": bool(not missing and medians[0] >= .10 and medians[1] >= .05 and joint >= 3
                           and min(solver_medians["cie_hard"] + solver_medians["dbim"]) >= -.05),
        }
    vacuum = next(row for row in rows if row["id"] == "closed_shell__full"
                  and row["method"] == "dbim" and row["arm"] == "selective")
    vacuum_candidate = vacuum["scores"]
    escape = (not vacuum["candidate_is_vacuum"] and vacuum["selected_restart"] == 0
              and vacuum_candidate["train_noisy_original_error"]**2 <= .95
              and vacuum_candidate["support_relative_l2"] <= .90)
    return {"blind_by_comparator": score, "blind_passed": all(record["passes"] for record in score.values()),
            "paid_all": all(bool(row["paid_audits"]) for row in rows),
            "vacuum_actual_escape": escape,
            "vacuum_case_scores": vacuum}


MICROSCOPE_ARMS = ("original", "full_space", "free_complex", "selective", "equal_work")


def known_shape_hit(point):
    a, b = np.asarray(point)[:2]
    return bool(abs(a - 1) <= .15 + 2e-14 and abs(b - 1) <= .25 + 2e-14)


def verify_grid_roots(cost, grid_a, grid_b, saved_roots):
    points = np.stack(np.meshgrid(grid_a, grid_b, indexing="ij"), axis=-1)
    root = np.empty(cost.size, dtype=int)
    coords = np.indices(cost.shape).transpose(1, 2, 0)
    for flat in np.argsort(cost.ravel(), kind="stable"):
        i, j = np.unravel_index(flat, cost.shape)
        part = np.s_[max(0, i - 1):i + 2, max(0, j - 1):j + 2]
        distance = np.linalg.norm(points[part] - points[i, j], axis=-1)
        drop = np.divide((cost[i, j] - cost[part]), distance, out=np.zeros_like(distance), where=distance > 0)
        index = np.unravel_index(np.argmax(drop), drop.shape)
        dest = np.ravel_multi_index(tuple(coords[part][index]), cost.shape)
        root[flat] = root[dest] if drop[index] > 0 else flat
    np.testing.assert_array_equal(root.reshape(cost.shape), saved_roots)
    return float(np.mean([known_shape_hit(point) for point in points.reshape(-1, 2)[root]]))


def compare_microscope(stage, directory, identifier_subset=None):
    manifest = json.loads((stage / "manifest.json").read_text())
    reviewed = []
    for item in manifest["observations"]:
        identity, case, aperture = (item[key] for key in ("observation_id", "case", "aperture"))
        if identifier_subset is not None and identity not in identifier_subset:
            continue
        with (
            np.load(stage / "public" / (identity + ".npz")) as observation,
            np.load(stage / "private" / (case + ".npz")) as private,
            np.load(directory / (identity + ".npz")) as arrays,
        ):
            saved = json.loads((directory / (identity + ".json")).read_text())
            observed = observation["Y"]
            np.testing.assert_array_equal(observed, arrays["original_y"])
            np.testing.assert_array_equal(private["Y_clean"][indices(private, f"train_{aperture}")], arrays["clean_y"])
            incident_scale = observation["incident_scale"].item()
            n, width, k = (observation[key].item() for key in ("n", "width", "k"))
            angles, rx = (observation[key] for key in ("tx_angles", "rx_xy"))
            modes = private["modes"]
            support = np.flatnonzero(np.any(modes != 0, axis=1))
            variants = {}
            for gamma in (0, .15, .6):
                alpha = np.sqrt(7 + 6j * gamma).imag / np.sqrt(7)
                op = list(disk_operators(n, width, k * (1 + 1j * alpha), angles, rx, incident_k=k))
                op[2] *= incident_scale
                variants[gamma] = (op[0][np.ix_(support, support)], op[1][:, support], op[2][support])
            np.testing.assert_array_equal(private["truth_scales"], [1, 1])
            bounds = np.asarray(saved["limits"])
            np.testing.assert_allclose(bounds, np.minimum(2., observation["upper"].item() / modes.max(axis=0)))
            assert np.all(modes >= 0) and np.all(modes @ bounds <= observation["upper"].item() + 1e-12)
            fixed = list(saved["trajectories"])
            assert len(fixed) == 25
            expected_seeds = [[a * bounds[0] / 2, b * bounds[1] / 2]
                              for a in (.05, .45, .85, 1.25, 1.75) for b in (.10, .55, 1., 1.45, 1.90)]
            np.testing.assert_allclose(arrays["seeds"], expected_seeds, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(arrays["seeds"], [seed["seed"] for seed in fixed])
            assert np.unique(arrays["seeds"], axis=0).shape[0] == 25
            native_fixed_errors = []
            basin_checks = {}

            def forward(point, arm, gamma):
                alpha_index = gamma if arm == "full_space" else 0
                if arm == "free_complex" and gamma:
                    coordinate = np.asarray(point)[:2] + 1j * np.asarray(point)[2:]
                elif arm == "selective":
                    coordinate = (1 + 1j * gamma) * np.asarray(point)[:2]
                else:
                    coordinate = np.asarray(point)[:2]
                return solve_current_system(modes[support] @ coordinate, variants[alpha_index])[0]

            def squared_misfit(point, arm, gamma, reading):
                return relative_error(forward(point, arm, gamma), reading) ** 2

            for key in arrays.files:
                if not key.startswith("cost_"):
                    continue
                source = key.removeprefix("cost_").split("_", maxsplit=1)[0]
                arm, dose_string = key.removeprefix(f"cost_{source}_").rsplit("_", maxsplit=1)
                gamma = float(dose_string)
                is_free = arm == "free_complex"
                axes = ("coarse_a", "coarse_b") if is_free else ("a", "b")
                grid_a, grid_b = (arrays[axis] for axis in axes)
                cost = arrays[key]
                name = key.removeprefix("cost_")
                sampled_share = verify_grid_roots(cost, grid_a, grid_b, arrays["root_" + name])
                np.testing.assert_allclose(sampled_share, saved["static"][name]["true_share"], atol=1e-12)
                if gamma not in variants and arm == "full_space":
                    raise ValueError("undocumented complex-wavenumber gamma")
                model_for_data = ("selective" if arm == "free_complex" else arm)
                matched = forward([1, 1], model_for_data, gamma) + (observed - arrays["clean_y"])
                if source == "matched" and not is_free:
                    np.testing.assert_allclose(arrays[f"matched_y_{arm}_{dose_string}"], matched, atol=1e-11)
                reference = observed if source == "fixed" else matched
                for i, j in ((0, 0), (len(grid_a) // 3, len(grid_b) // 2), (len(grid_a) - 1, len(grid_b) - 1)):
                    point = [grid_a[i], grid_b[j]]
                    if is_free:
                        imag = arrays["profile_" + name + "_imag"][i, j]
                        assert np.all((0 <= imag) & (imag <= gamma * bounds))
                        point.extend(imag)
                    replayed = squared_misfit(point, arm, gamma, reference)
                    np.testing.assert_allclose(replayed, cost[i, j], atol=1e-10)
                basin_checks[name] = sampled_share
            probe_checks = {}
            for key, probe in saved["probes"].items():
                arm, gamma_string = key.rsplit("_", maxsplit=1)
                gamma = float(gamma_string)
                ops = variants[gamma if arm == "full_space" else 0]
                small_modes = modes[support]
                phase = 1 + 1j * gamma if arm == "selective" else 1
                q = phase * small_modes.sum(axis=1)
                y, _, u = solve_current_system(q, ops)
                y_deleted = solve_current_system(phase * small_modes[:, 0], ops)[0]
                da, db = [exact_material_tangent(q, ops, mode, phase) for mode in small_modes.T]
                weak_conditioned = db - da * np.vdot(da, db).real / np.vdot(da, da).real
                normalizer = np.sqrt(y.size) * observation["noise_sigma"].item()
                independent = {
                    "weak_toggle_rms_over_sigma": float(np.linalg.norm(y - y_deleted) / normalizer),
                    "weak_tangent_conditional_rms_over_sigma": float(np.linalg.norm(weak_conditioned) / normalizer),
                    "wall_intensity": float(np.average(np.mean(abs(u)**2, axis=1) /
                                                       np.mean(abs(ops[2])**2, axis=1), weights=small_modes[:, 0])),
                    "native_truth_power": float(np.vdot(y, y).real),
                }
                for probe_name, value in independent.items():
                    np.testing.assert_allclose(value, probe[probe_name], rtol=1e-9)
                probe_checks[key] = independent
            summaries = {}
            for arm in MICROSCOPE_ARMS:
                hits = []
                raw_hits = []
                calls = []
                charged_delta = []
                cpu_values = []
                useful_imag_paths = 0
                for seed_id, seed in enumerate(fixed):
                    record = seed[arm]
                    trace = record["trace"]
                    assert record["total_calls"] == sum(step["paid"] for step in trace)
                    assert np.isfinite(record["cpu_s"]) and record["cpu_s"] > 0
                    cpu_values.append(record["cpu_s"])
                    if arm == "free_complex":
                        useful_imag_paths += int(any(np.any(np.asarray(step["end"])[2:] > 0) for step in trace))
                    if arm == "equal_work":
                        assert record["call_cap"] == seed["selective"]["total_calls"]
                        assert record["total_calls"] <= record["call_cap"]
                        charged_delta.append(record["call_cap"] - record["total_calls"])
                    else:
                        np.testing.assert_array_equal([step["dose"] for step in trace], [.6, .15, 0])
                        assert all(step["paid"] <= cap and step["paid"] == step["calls"] + 1
                                   for step, cap in zip(trace, (24, 24, 48)))
                    first = trace[0]["start"]
                    np.testing.assert_allclose(first[:2], seed["seed"], atol=1e-14)
                    winner = min(trace, key=lambda step: step["original"])
                    np.testing.assert_array_equal(winner["end"][:2], record["selected"])
                    np.testing.assert_array_equal(trace[-1]["end"][:2], record["raw"])
                    for step in trace:
                        point = step["end"]
                        assert np.all((0 <= np.asarray(point[:2])) & (np.asarray(point[:2]) <= bounds))
                        if arm == "free_complex" and step["dose"] > 0:
                            imag = np.asarray(point[2:])
                            assert imag.size == 2 and np.all((0 <= imag) & (imag <= step["dose"] * bounds))
                        else:
                            assert len(point) == 2
                        if seed_id in (0, 12, 24):
                            native = squared_misfit(point, arm, step["dose"], observed)
                            native_fixed_errors.append(abs(native - step["native"]))
                            np.testing.assert_allclose(native, step["native"], atol=1e-10)
                            original = squared_misfit(point[:2], "original", 0, observed)
                            np.testing.assert_allclose(original, step["original"], atol=1e-10)
                    objective = squared_misfit(record["selected"], "original", 0, observed)
                    np.testing.assert_allclose(objective, record["original"], atol=1e-10)
                    hit = known_shape_hit(record["selected"])
                    raw_hit = known_shape_hit(record["raw"])
                    assert hit == record["hit"] and raw_hit == record["raw_hit"]
                    hits.append(hit)
                    raw_hits.append(raw_hit)
                    calls.append(record["total_calls"])
                assert sum(hits) == saved["hits"][arm]
                summaries[arm] = {"hits": int(sum(hits)), "raw_hits": int(sum(raw_hits)),
                                  "total_paid_calls": int(sum(calls)),
                                  "unused_reference_calls": int(sum(charged_delta)),
                                  "actual_cpu_seconds_sum": float(sum(cpu_values)),
                                  "free_paths_with_positive_imag": useful_imag_paths if arm == "free_complex" else None}
            reviewed.append({"id": identity, "family": manifest["specimen_family"][case],
                             "arm_summary": summaries, "grids": basin_checks, "weak_probes": probe_checks,
                             "max_native_fixed_y_replay_error": max(native_fixed_errors)})
    if identifier_subset is not None:
        return {"observations": reviewed}
    families = sorted(set(item["family"] for item in reviewed))
    assert len(reviewed) == 16 and len(families) == 5
    counts = {}
    for family in families:
        subset = [item for item in reviewed if item["family"] == family]
        counts[family] = {arm: float(np.mean([item["arm_summary"][arm]["hits"] / 25 for item in subset]))
                          for arm in MICROSCOPE_ARMS}
    improvements = {arm: float(np.mean([row["selective"] - row[arm] for row in counts.values()]))
                    for arm in ("original", "full_space", "free_complex", "equal_work")}
    best_cavity = max(counts[family]["selective"] - counts[family]["equal_work"]
                      for family in ("closed_shell", "open_cavity"))
    basin_gate = (improvements["original"] >= .12 - 1e-14 and best_cavity >= .12 - 1e-14
                  and min(improvements[arm] for arm in ("full_space", "free_complex", "equal_work")) >= -1e-14)
    return {"observations": reviewed, "five_specimen_hit_rates": counts,
            "equal_weight_gain": improvements, "best_cavity_gain_over_equal_work": best_cavity,
            "basin_gate_passed": basin_gate}


def check_cpu_matched_microscope(stage, directory):
    archive = json.loads(directory.read_text())
    manifest = json.loads((stage / "manifest.json").read_text())
    parent_values = {}
    row_errors = []
    matched_before_spectrum_supplement = []
    counts = {"paths": 0, "trials": 0, "with_paid_audit": 0, "late_trials": 0}
    offsets = np.array([[0, 0], [.31, .19], [-.31, -.19], [.62, -.29], [-.62, .29],
                        [.84, .41], [-.84, -.41], [.13, -.53], [-.13, .53]]) / 2
    names = ("original", "full_space", "free_complex", "selective", "paid_cpu")
    for item in manifest["observations"]:
        identity, case = item["observation_id"], item["case"]
        record = archive["observations"][identity]
        source_file = stage / "microscope" / (identity + ".json")
        source = json.loads(source_file.read_text())
        if record["source_sha256"] != file_hash(source_file):
            # The manuscript adds beta=8 diagnostics after trajectories freeze.
            # Reconstruct the original receipt exactly before verifying its SHA.
            for spectrum in source["spectrum"].values():
                assert "cie_beta8" in spectrum
                spectrum.pop("cie_beta8")
            original = (json.dumps(source, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
            assert record["source_sha256"] == hashlib.sha256(original).hexdigest()
            matched_before_spectrum_supplement.append(identity)
        with np.load(stage / "private" / (case + ".npz")) as private, np.load(stage / "public" / (identity + ".npz")) as public:
            n, width, k = (public[key].item() for key in ("n", "width", "k"))
            full_G, full_S, full_B = disk_operators(n, width, k, public["tx_angles"], public["rx_xy"])
            modes = private["modes"]
            support = np.flatnonzero(modes.any(axis=1))
            model = full_G[np.ix_(support, support)], full_S[:, support], full_B[support] * public["incident_scale"].item()
            observed = public["Y"]
        assert len(record["seeds"]) == 25
        hits = []
        for i, (path, base) in enumerate(zip(record["seeds"], source["trajectories"], strict=True)):
            assert path["seed_id"] == i
            np.testing.assert_array_equal(path["seed"], base["seed"])
            assert path["cap_ns"] == int(base["selective"]["cpu_s"] * 1e9)
            caps = np.asarray(source["limits"])
            distinct_starts = []
            for offset in offsets:
                candidate = np.clip(np.asarray(base["seed"]) + offset * caps, 0, caps)
                if not any(np.array_equal(start, candidate) for start in distinct_starts):
                    distinct_starts.append(candidate)
            actual_starts = [restart["start"] for restart in path["restarts"]]
            if actual_starts:
                np.testing.assert_allclose(actual_starts, distinct_starts[:len(actual_starts)], atol=1e-14)
            observed_counts = [0] * len(actual_starts)
            indices = []
            previous_time = -1
            for j, trial in enumerate(path["audits"]):
                observed_counts[trial["restart"]] += 1
                assert previous_time <= trial["paid_ns"] <= path["actual_ns"]
                previous_time = trial["paid_ns"]
                if trial["paid_ns"] <= path["cap_ns"]:
                    indices.append(j)
                    assert trial["eligible"]
                else:
                    assert not trial["eligible"]
                    counts["late_trials"] += 1
            assert observed_counts == [restart["calls"] for restart in path["restarts"]]
            assert all(trials <= 24 for trials in observed_counts)
            assert len(indices) == path["available"]
            counts["paths"] += 1
            counts["trials"] += len(path["audits"])
            winner = min(indices, key=lambda j: (path["audits"][j]["original"], j)) if indices else None
            assert winner == path["selected"]
            if winner is not None:
                choice = path["audits"][winner]
                ports = solve_current_system(modes[support] @ np.asarray(choice["x"]), model)[0]
                exact = relative_error(ports, observed) ** 2
                row_errors.append(abs(exact - choice["original"]))
                np.testing.assert_allclose(exact, choice["original"], atol=1e-10)
                counts["with_paid_audit"] += 1
                hit = known_shape_hit(choice["x"])
            else:
                hit = False
            assert hit == path["hit"]
            hits.append(hit)
        assert sum(hits) == record["hits"]["paid_cpu"]
        family = manifest["specimen_family"][case]
        parent_values.setdefault(family, []).append([record["hits"][name] for name in names])
    parent_averages = {family: np.mean(values, axis=0) for family, values in parent_values.items()}
    avg = np.mean(list(parent_averages.values()), axis=0) / 25
    for i, arm in enumerate(names):
        np.testing.assert_allclose(avg[i], archive["summary"]["average_hit_fraction"][arm], atol=1e-12)
    cavity_gain = max(parent_averages[case][3] - parent_averages[case][4]
                      for case in ("closed_shell", "open_cavity")) / 25
    passed = bool(avg[3] - avg[0] >= .12 - 1e-14 and avg[3] >= max(avg[1], avg[2], avg[4]) - 1e-14
                  and cavity_gain >= .12 - 1e-14)
    assert passed == archive["summary"]["strict_cpu_variant_passed"]
    return {"paid_traces": counts, "max_winning_original_objective_error": max(row_errors),
            "overall_hit_rates": dict(zip(names, avg.tolist(), strict=True)),
            "strict_cpu_variant_passed": passed, "best_cavity_gain_over_paid_cpu": cavity_gain,
            "full_views_validated_with_exact_pre_spectrum_hash": matched_before_spectrum_supplement}


def historical_loss_grid(parent_path):
    directory = parent_path / "basins"
    names = ("closed_shell_A", "closed_shell_B_low", "open_cavity_B_high", "open_cavity_virtual_B_high")
    quantities = {}
    for name in names:
        with np.load(directory / (name + ".npz")) as old:
            report = json.loads((directory / (name + ".json")).read_text())
            obj = old["obj"][-1]
            a, b = (old[key] for key in ("strong_axis", "weak_axis"))
            share = verify_grid_roots(obj, a, b, old["labels_high"])
            np.testing.assert_allclose(share, report["high"]["true_share"], atol=1e-14)
            imin, jmin = np.unravel_index(np.argmin(obj), obj.shape)
            quantities[name] = {
                "archived_grid_sha256": file_hash(directory / (name + ".npz")),
                "shape": list(obj.shape),
                "true_grid_label_share": share,
                "argmin": [float(a[imin]), float(b[jmin])],
                "global_grid_minimum": float(obj[imin, jmin]),
                "number_of_grid_roots": int(np.unique(old["labels_high"]).size),
                "conditioned_weak_tangent_per_noise_rms_parent_scalar":
                    report["probes"]["freq"][-1]["weak_conditional_rms_over_noise"],
                "real_weak_toggle_rms_over_noise_parent_scalar":
                    report["probes"]["freq"][-1]["weak_real_rms_over_noise"],
            }
    lossless, conductive, open_physical, open_virtual = (quantities[name] for name in names)
    quantities["closed_conditional_weak_ratio_from_saved_parent_scalars"] = (
        conductive["conditioned_weak_tangent_per_noise_rms_parent_scalar"] /
        lossless["conditioned_weak_tangent_per_noise_rms_parent_scalar"]
    )
    quantities["virtual_open_cavity_weak_coordinate_excess"] = open_virtual["argmin"][1] - 1
    quantities["physical_open_cavity_weak_coordinate_excess"] = open_physical["argmin"][1] - 1
    return quantities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--microscope", type=Path)
    parser.add_argument("--cpu-microscope", type=Path)
    parser.add_argument("--parent-tm", type=Path, default=Path(__file__).resolve().parents[1] / "tm_scattering_pathology_20261202")
    parser.add_argument("--parent-ld", type=Path, default=Path(__file__).resolve().parents[2] / ".artifacts/multifrequency_loss_dispersion_20261202")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audit = stage_acquisition(args.stage, args.parent_tm, args.parent_ld)
    save_json(args.output / "acquisition_review.json", audit)
    save_json(args.output / "historical_loss_grid_review.json", historical_loss_grid(args.parent_ld))
    if args.runs is not None:
        endpoints = stage_endpoints(args.stage, args.runs)
        save_json(args.output / "endpoint_review.json", endpoints)
        save_json(args.output / "blind_gate_review.json", evaluate_blind_gate(endpoints))
        save_json(args.output / "matched_multistart_gate_review.json",
                  evaluate_blind_gate(endpoints, realized_arms=("multistart",)))
        save_json(args.output / "realized_prefix_review.json", evaluate_blind_gate(endpoints, realized_arms=ARMS))
    if args.microscope is not None:
        basins = compare_microscope(args.stage, args.microscope)
        save_json(args.output / "basin_gate_review.json", basins)
    if args.cpu_microscope is not None:
        result = check_cpu_matched_microscope(args.stage, args.cpu_microscope)
        save_json(args.output / "cpu_microscope_review.json", result)


if __name__ == "__main__":
    main()
