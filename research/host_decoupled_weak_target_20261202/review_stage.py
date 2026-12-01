"""Strict independent single-frequency comparison against frozen path and veto rules."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import binary_dilation, gaussian_filter, generate_binary_structure, label

from review_fine import CASES, HERE, PRIOR, norm
from review_paths import AuditWaves, event, feature_weights, frozen_projection_guard, real_ports, tangent, write_table


CLASSICS = ("tsom", "csi", "cie_hard", "cie_soft", "dbim")
NEW = ("host_projected", "host_identity", "joint_gn")
CROSS = generate_binary_structure(2, 1)
SQUARE = generate_binary_structure(2, 2)
EVENT_POINTS = {1, 6, 8, 9, 10, 14, 15, 50, 200}


def read_pack(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def frozen_host_selection(chi, side, rules):
    smooth = gaussian_filter(chi.reshape(side, side), float(rules["host_smooth"]), mode="nearest")
    threshold = max(rules["host_threshold"], rules["host_relative_threshold"] * np.percentile(smooth, rules["host_percentile"]))
    regions, _ = label(smooth >= threshold, structure=SQUARE)
    selected = np.flatnonzero(np.bincount(regions.ravel())[1:] >= rules["host_min_component"]) + 1
    core = np.isin(regions, selected)
    halo = binary_dilation(core, structure=CROSS)
    valid = rules["host_min_fraction"] <= float(halo.mean()) <= rules["host_max_fraction"]
    return core.ravel(), halo.ravel(), valid


def physical_point(model, chi, direction, white_residual_scale):
    prediction, tx, rx, current = model.audit(chi)
    derivative = white_residual_scale * real_ports(tangent(direction, tx, rx))
    return prediction, tx, rx, current, derivative


def build_projection(tx, rx, host, obs_scale, rules):
    subset = rules["host_mode_amplitude"] * obs_scale * np.einsum(
        "ir,is->rsi", rx[host], tx[host], optimize=True,
    ).reshape(rx.shape[1] * tx.shape[1], int(host.sum()))
    jac_host = np.vstack([subset.real, subset.imag])
    if not jac_host.shape[1]:
        return np.empty((jac_host.shape[0], 0)), np.empty(0), jac_host
    # Recompute the admitted singular subspace by a symmetric eigensolve.
    # Test the robust retained spectrum against the online direct SVD.
    rows, columns = jac_host.shape
    right_gram = columns <= rows
    gram = jac_host.T @ jac_host if right_gram else jac_host @ jac_host.T
    eigenvalues, vectors = eigh(gram, check_finite=False)
    sigma = np.sqrt(np.maximum(eigenvalues[::-1], 0))
    keep = (sigma >= rules["host_singular_cutoff"]) & (
        sigma > np.max(jac_host.shape) * np.finfo(float).eps * sigma[0])
    left = vectors[:, ::-1][:, keep]
    if right_gram and left.shape[1]:
        left = jac_host @ (left / sigma[keep])
        left, _ = np.linalg.qr(left, mode="reduced")
    elif right_gram:
        left = np.empty((rows, 0))
    return left, sigma, jac_host


def same_state_losses(run, label_id, method, public, truth, rules, *, counterfactual=False):
    n, sigma = int(public["n"]), float(public["noise_sigma"])
    model = AuditWaves(n, float(public["width"]), float(public["k"]), public["tx_angles"], public["rx_xy"])
    y = public["Y"]
    white = np.sqrt(2) / sigma
    original = norm(y)**2
    unwhiten = 2 / (original * white**2)
    weak = truth["feature_fraction"] / norm(truth["feature_fraction"])
    air = -truth["cavity_fraction"]
    air /= max(norm(air), np.finfo(float).tiny)
    criterion, amplitude = feature_weights(truth)
    path = run["chi"]
    diagnostics = None if counterfactual else {name: j for j, name in enumerate(run["diagnostic_columns"])}
    rows, guards = [], []
    previous, previous_state, previous_projection = None, None, None
    for k in range(1, len(path)):
        # Counterfactuals are after their stated update. Actual proposals use
        # the material available immediately before that same update.
        before = path[k if counterfactual else k - 1]
        if previous is None or not np.array_equal(previous, before):
            previous = before
            previous_projection = None
            core, host, usable = frozen_host_selection(before, n, rules)
            pred, tx, rx, current, dweak = physical_point(model, before, weak, white)
            residual = white * real_ports(pred - y)
            dair = white * real_ports(tangent(air, tx, rx))
            previous_state = core, host, usable, pred, tx, rx, current, dweak, residual, dair
        core, host, usable, pred, tx, rx, current, dweak, residual, dair = previous_state
        expected_p = usable and (counterfactual or (method == "host_projected" and run["phase"][k-1] == "weak"
                      and run["decision"][k-1] != "low_training_discrepancy"))
        if not counterfactual and k > int(rules["warm_steps"]):
            np.testing.assert_array_equal(core, run["host_core"][k-1])
            np.testing.assert_array_equal(host, run["host_mask"][k-1])
        if expected_p:
            if previous_projection is None:
                previous_projection = build_projection(tx, rx, host, white, rules)
            basis, spectrum, a = previous_projection
        else:
            basis = a = np.empty((len(residual), 0))
            spectrum = np.empty(0)

        def project(v):
            return v - basis @ (basis.T @ v)

        row = dict(observation=label_id, method=method, step=k, state_index=k if counterfactual else k-1,
                   raw_descent_weak=-unwhiten * float(residual @ dweak),
                   projected_descent_weak=-unwhiten * float(project(residual) @ project(dweak)),
                   raw_descent_air=-unwhiten * float(residual @ dair),
                   projected_descent_air=-unwhiten * float(project(residual) @ project(dair)),
                   weak_tangent_retention=norm(project(dweak)) / max(norm(dweak), np.finfo(float).tiny),
                   host_tangent_retention=norm(project(a))/max(norm(a), np.finfo(float).tiny),
                   projection_rank=int(basis.shape[1]), rank_guard_ok=basis.shape[1] <= len(residual) / 2,
                   true_prominence_before=float(before @ criterion / amplitude),
                   true_prominence_after=float(path[k] @ criterion / amplitude),
                   chronology="post_classic_state" if counterfactual else "online_pre_state",
                   original_raw_field_relative=norm(pred-y)/norm(y),
                   estimated_host_inside_true_weak_area=float(truth["feature_fraction"] @ host / truth["feature_fraction"].sum()),
                   residual_array_difference=None, raw_weak_update=None, proposed_weak_update=None,
                   accepted_weak_update=None, accepted_air_update=None, decision=None)
        case, view = label_id.rsplit("__", 1)
        if not case.endswith("_null") and k in EVENT_POINTS:
            view_ids = np.s_[:32, :16] if view == "full" else np.s_[:16, :8]
            strong = truth["strong_fraction"]
            weak_air = truth["feature_fraction"] + truth["cavity_fraction"]
            bg = np.maximum(0, 1 - strong - weak_air)
            ports = model.discrete.port
            split = {
                "strong": ports @ (current * strong[:, None]) - truth["Y_strong"][view_ids],
                "weak_air": ports @ (current * weak_air[:, None]) - truth["Y_weak"][view_ids],
                "background": ports @ (current * bg[:, None]),
                "noise": truth["Y_clean"][view_ids] - y,
            }
            for name, part in split.items():
                whiten_part = white * real_ports(part)
                row[f"raw_{name}_on_weak"] = -unwhiten * float(whiten_part @ dweak)
                row[f"projected_{name}_on_weak"] = -unwhiten * float(project(whiten_part) @ project(dweak))
        for name in ("strong", "weak_air", "background", "noise"):
            row.setdefault(f"raw_{name}_on_weak", None)
            row.setdefault(f"projected_{name}_on_weak", None)
        if not counterfactual:
            idx = k - 1
            # Independent arrays must reproduce the paid forward and realized image update.
            np.testing.assert_allclose(residual, run["pre_white_residual"][idx], atol=1e-7, rtol=1e-9)
            np.testing.assert_allclose(path[k]-path[k-1], run["accepted_update"][idx], atol=1e-14, rtol=1e-12)
            if np.all(np.isfinite(run["pre_white_gradient"][idx])):
                for vector, descent in (("pre_white_gradient", "raw_descent_weak"),
                                        ("pre_projected_white_gradient", "projected_descent_weak")):
                    np.testing.assert_allclose(-row[descent], unwhiten * (run[vector][idx] @ weak),
                                              atol=1e-10, rtol=1e-8)
            if k > int(rules["warm_steps"]):
                trial_decision = run["trial_status"][idx]
                accepted = np.flatnonzero(trial_decision == "accepted")
                if len(accepted):
                    j = int(accepted[0])
                    assert len(accepted) == 1 and run["decision"][idx] == "accepted"
                    trial = dict(zip(run["trial_columns"], run["trial_metrics"][idx, j]))
                    after = white * real_ports(model.port_only(path[k]) - y)
                    actual = .5 * (residual @ residual - after @ after)
                    projected_actual = .5 * (norm(project(residual))**2 - norm(project(after))**2)
                    np.testing.assert_allclose(trial["original_actual_gain"], actual, atol=1e-7, rtol=1e-8)
                    np.testing.assert_allclose(trial["projected_actual_gain"], projected_actual, atol=1e-7, rtol=1e-8)
                    assert actual > 0 and actual >= rules["minimum_gain_ratio"] * trial["original_predicted_gain"] - 1e-7
                    assert np.max(abs(path[k] - path[k-1])) <= (
                        rules["weak_limit"] if run["phase"][idx] == "weak" else rules["host_limit"]) + 1e-12
                else:
                    assert run["decision"][idx] != "accepted"
            row.update(residual_array_difference=norm(residual-run["pre_white_residual"][idx]),
                       raw_weak_update=float(weak @ run["raw_update"][idx]),
                       proposed_weak_update=float(weak @ run["proposed_update"][idx]),
                       accepted_weak_update=float(weak @ run["accepted_update"][idx]),
                       accepted_air_update=float(air @ run["accepted_update"][idx]),
                       decision=run["decision"][idx])
            if expected_p:
                values = run["diagnostics"][idx]
                np.testing.assert_equal(values[diagnostics["projection_rank"]], basis.shape[1])
                np.testing.assert_allclose(values[diagnostics["projected_noise_df"]], len(residual)-basis.shape[1])
                np.testing.assert_allclose(values[diagnostics["projected_residual_norm2"]], norm(project(residual))**2,
                                          atol=2e-7, rtol=1e-8)
                np.testing.assert_allclose(values[diagnostics["aggregate_host_retention"]], row["host_tangent_retention"],
                                          atol=1e-10, rtol=1e-8)
                rank = basis.shape[1]
                np.testing.assert_allclose(run["host_singular"][idx][:rank], spectrum[:rank], atol=1e-8, rtol=1e-8)
                if k in EVENT_POINTS:
                    signed_modes = rules["host_mode_amplitude"] * np.eye(before.size)[:, host]
                    check = frozen_projection_guard(model, before, signed_modes, basis, y, sigma, weak)
                    for key in ("basis_orthonormal_l2_error", "projector_spectral_identity_on_residual", "retained_subspace_leakage"):
                        assert check[key] < 1e-8, check
                    assert min(x["projected_absolute_error_scaled_by_raw_tangent"] for x in check["finite_difference"]) < 1e-6
                    host_fd = None
                    if basis.shape[1]:
                        leading_host_direction = np.zeros(before.size)
                        leading_host_direction[host] = a.T @ basis[:, 0] / spectrum[0]
                        h = 1e-4
                        top_fd = white * real_ports(model.port_only(before + h*leading_host_direction) -
                                                   model.port_only(before - h*leading_host_direction)) / (2*h)
                        raw_target = white * real_ports(tangent(leading_host_direction, tx, rx))
                        host_fd = dict(h=h, unprojected_relative_error=norm(top_fd-raw_target)/norm(raw_target),
                                       projected_centered_difference_leakage=norm(project(top_fd))/norm(top_fd))
                        assert host_fd["unprojected_relative_error"] < 1e-6
                        assert host_fd["projected_centered_difference_leakage"] < 1e-6
                    guards.append(dict(observation=label_id, step=k, method=method, **check,
                                       leading_retained_host_finite_difference=host_fd))
        rows.append(row)
    return rows, guards


def first_three(sequence):
    sequence = np.asarray(sequence, dtype=bool)
    indices = np.flatnonzero(sequence[:-2] & sequence[1:-1] & sequence[2:])
    return int(indices[0]) if len(indices) else None


def ghost_components(path, truth, search_start=9):
    side = int(np.sqrt(path.shape[1]))
    host = (truth["strong_fraction"] > 0).reshape(side, side)
    off_host = ~binary_dilation(host, structure=CROSS)
    cavity = truth["cavity_fraction"] > 0
    if cavity.any():
        cavity = cavity | (truth["feature_fraction"] > 0)
    cavity = cavity.reshape(side, side)
    delta = truth["chi_true"] - truth["chi_null"]
    limit = .5 * float(np.max(truth["chi_fine"][truth["feature_fine"]]))
    area = .5 * truth["feature_fraction"].sum()
    active_previous, persistent, final = [], [], []
    max_peak = 0.0
    for step, chi in enumerate(path):
        if step < search_start:
            continue
        im = chi.reshape(side, side)
        max_peak = max(max_peak, float(np.max(im[off_host], initial=0)))
        groups, count = label((im > limit) & off_host, structure=CROSS)
        size = np.bincount(groups.ravel())
        current = []
        for index in np.arange(1, count+1)[size[1:] >= area]:
            region = groups == index
            mean_air = float(np.count_nonzero(region & cavity) / size[index])
            neighbors = [old for old in active_previous
                         if np.count_nonzero(region & old["region"]) >= .5 * min(size[index], old["area"])]
            onset = min((old["onset"] for old in neighbors), default=step)
            payload = dict(onset=onset, step=step, lifetime=step-onset+1, area=int(size[index]),
                           peak=float(np.max(im[region])), air_fraction=mean_air,
                           centroid_rc=np.argwhere(region).mean(axis=0).tolist())
            if payload["lifetime"] >= 3:
                persistent.append(payload)
            if step == len(path) - 1:
                final.append(payload)
            current.append(dict(region=region, onset=onset, area=int(size[index])))
        active_previous = current
    final_grid = path[-1].reshape(side, side)
    return dict(compact_ghost=bool(persistent or final), persistent_component_records=persistent,
                terminal_component_records=final, largest_global_offhost_peak=max_peak,
                outside_host_lineage_threshold=limit, min_component_pixels=float(area),
                terminal_global_excess_l2=norm(np.maximum(final_grid[off_host]-limit, 0)),
                terminal_global_nonhost_l2=norm(final_grid[off_host]), feature_label_mass=float(delta.sum()))


def cpu_trace(run):
    metadata = json.loads(str(run["run_metadata"].item()))
    trace = np.asarray(run["cpu_seconds"], dtype=float) + metadata["model_setup_cpu_s"]
    if np.any(np.diff(trace) < 0) or not np.all(np.isfinite(trace)):
        raise ValueError("The CPU budget requires a finite monotone completed-state path")
    return trace


def metric(chi, probe_model, y_probe, truth, is_null):
    host = truth["strong_fraction"]
    air = truth["cavity_fraction"]
    weak = truth["feature_fraction"]
    background = np.maximum(0, 1 - host - air - weak)
    ref = truth["chi_null"] if is_null else truth["chi_true"]
    support_side = int(np.sqrt(chi.size))
    groups, _ = label((chi <= .30).reshape(support_side, support_side), structure=CROSS)
    border = np.unique(np.r_[groups[0, :], groups[-1, :], groups[:, 0], groups[:, -1]])
    area = np.bincount(groups.ravel(), weights=air)
    area[np.intersect1d(np.r_[0, border], np.arange(len(area)))] = 0
    pred = probe_model.port_only(chi)
    weights, amplitude = feature_weights(truth)
    return dict(prominence=float(weights @ chi / amplitude),
                weak_rms=float(np.sqrt(weak @ ((chi-ref)**2) / weak.sum())),
                background_rms=float(np.sqrt(background @ ((chi-ref)**2) / background.sum())),
                air_rms=float(np.sqrt(air @ (chi**2)/air.sum())) if air.sum() else None,
                isolated_air_area_fraction=float(area.max()/air.sum()) if air.sum() else None,
                wall_fraction_chi2=float(host @ (chi >= 2) / host.sum()),
                heldout_clean_relative=norm(pred-y_probe)/norm(y_probe))


def matched_stage_panel(runs, packs, prior):
    result = {}
    for case in CASES:
        truth = read_pack(prior / "data" / "private" / f"{case}.npz")
        weights, scale = feature_weights(truth)
        for suffix in ("", "_null"):
            for view in ("full", "half"):
                obs = f"{case}{suffix}__{view}"
                public = read_pack(packs / f"{obs}.npz")
                methods = {m: read_pack(runs / f"{obs}__{m}.npz") for m in (*CLASSICS, *NEW)}
                assert all(len(x["chi"]) == 201 for x in methods.values()), obs
                y_holdout = truth["Y_null" if suffix else "Y_clean"][32:48, 16:24]
                geometry = int(public["n"]), float(public["width"]), float(public["k"])
                probe = AuditWaves(*geometry, truth["source_angles"][16:24], truth["receivers_xy"][32:48])
                training = AuditWaves(*geometry, public["tx_angles"], public["rx_xy"])
                opposite = (AuditWaves(*geometry, truth["source_angles"][8:16], truth["receivers_xy"][16:32])
                            if view == "half" else None)
                y_opposite = truth["Y_null" if suffix else "Y_clean"][16:32, 8:16]
                budget = float(cpu_trace(methods["dbim"])[-1])
                records = {}
                noise_pair_check = None
                if suffix:
                    positive = read_pack(packs / f"{case}__{view}.npz")
                    view_ids = np.s_[:32, :16] if view == "full" else np.s_[:16, :8]
                    for key in ("tx_angles", "rx_xy", "n", "k", "width", "noise_sigma"):
                        np.testing.assert_array_equal(public[key], positive[key], err_msg=f"{obs} {key}")
                    positive_noise = positive["Y"] - truth["Y_clean"][view_ids]
                    negative_noise = public["Y"] - truth["Y_null"][view_ids]
                    # An independently re-generated null can differ from the
                    # archive by its admitted forward error; audits report scale.
                    noise_pair_max_error = float(np.max(abs(positive_noise-negative_noise)))
                    np.testing.assert_allclose(positive_noise, negative_noise, atol=1e-8, rtol=1e-7, err_msg=obs)
                    noise_pair_check = dict(max_complex_difference=noise_pair_max_error,
                                            positive_realized_relative=norm(positive_noise)/norm(truth["Y_clean"][view_ids]),
                                            negative_realized_relative=norm(negative_noise)/norm(truth["Y_null"][view_ids]))
                for method, run in methods.items():
                    elapsed = cpu_trace(run)
                    pos = int(np.searchsorted(elapsed, budget, side="right")) - 1
                    if pos < 0:
                        raise ValueError(f"No paid completed checkpoint at common budget for {obs} {method}")
                    path = run["chi"][:pos+1]
                    trace = path @ weights / scale
                    measurements = dict(equal_cpu_seconds=budget, selected_step=pos, paid_at_step=float(elapsed[pos]),
                                        **metric(path[-1], probe, y_holdout, truth, bool(suffix)),
                                        weak_event=event(trace),
                                        full_200_step_prominence=float(run["chi"][-1] @ weights / scale),
                                        training_observed_relative=norm(training.port_only(path[-1])-public["Y"])/norm(public["Y"]),
                                        opposite_clean_relative=(norm(opposite.port_only(path[-1])-y_opposite)/norm(y_opposite)
                                                                 if opposite else None))
                    if suffix:
                        alarms = ghost_components(path, truth)
                        alarm = first_three(trace >= .5)
                        measurements.update(alarm_true_mask_first_three=alarm, alarm_true_mask_terminal=bool(trace[-1] >= .5),
                                            max_true_mask_prominence=float(trace.max()),
                                            max_true_mask_pixel=float(np.max(path[:,truth["feature_fraction"]>0])),
                                            **alarms)
                    records[method] = measurements
                p, i = records["host_projected"], records["host_identity"]
                if suffix:
                    flags = dict(no_persistent_true_mask=p["alarm_true_mask_first_three"] is None,
                                 no_terminal_true_mask=not p["alarm_true_mask_terminal"],
                                 no_compact_background=not p["compact_ghost"])
                else:
                    target_error = abs(p["prominence"]-1)
                    best_classic = min(abs(records[m]["prominence"]-1) for m in CLASSICS)
                    first = p["weak_event"]["first_at_least_0p5"]
                    flags = dict(target_prominence=.5 <= p["prominence"] <= 1.5,
                                 beats_identity=abs(i["prominence"]-1)-target_error >= .10,
                                 beats_best_classic=best_classic-target_error >= .10,
                                 appears_and_not_erased=first is not None and p["weak_event"]["first_three_below_0p25"] is None,
                                 heldout_noninferior=p["heldout_clean_relative"] - i["heldout_clean_relative"] <= .05)
                    if case == "closed_shell":
                        flags.update(appears_by_15=first is not None and first <= 15, enclosed_air=p["isolated_air_area_fraction"] >= .5,
                                     recovered_wall=p["wall_fraction_chi2"] >= .5,
                                     low_air_rms=p["air_rms"] <= max(.15, .90*i["air_rms"]))
                result[obs] = dict(budget=budget, methods=records, gate_flags=flags, matched_noise=noise_pair_check)
    gating_views = [f"{case}__full" for case in CASES] + [f"{case}_null__{view}" for case in CASES for view in ("full", "half")]
    return dict(stage2_pass=all(all(result[obs]["gate_flags"].values()) for obs in gating_views),
                gating_views=gating_views, observations=result)


def direction_summary(rows, stage):
    groups = {}
    for row in rows:
        key = (row["observation"], row["method"], row["chronology"])
        groups.setdefault(key, []).append(row)
    output = []
    for (obs, method, chronology), group in groups.items():
        cut = stage["observations"][obs]["methods"][method]["selected_step"] if stage else None
        for budget_name, path in (("steps_1_to_200", group), ("equal_process_cpu", group if cut is None else
                                                          [row for row in group if row["step"] <= cut])):
            selected = [row for row in path if row["projection_rank"] > 0]
            detrimental = [row for row in selected if row["raw_descent_weak"] < -1e-10]
            flips = [row for row in detrimental if row["projected_descent_weak"] > 1e-10]
            wrong_flips = [row for row in selected if row["raw_descent_weak"] > 1e-10 and row["projected_descent_weak"] < -1e-10]
            weak = [row["weak_tangent_retention"] for row in selected]
            output.append(dict(observation=obs, method=method, chronology=chronology, budget_scope=budget_name,
                               state_count=len(path), projected_nonzero_rank=len(selected), raw_down_in_projected=len(detrimental),
                               negative_to_positive=len(flips), positive_to_negative=len(wrong_flips),
                               rescued_steps=";".join(str(row["step"]) for row in flips),
                               accepted_positive_among_rescued=sum(float(row["accepted_weak_update"] or 0) > 1e-12 for row in flips),
                               observed_actual_weak_decline=sum(float(row["accepted_weak_update"] or 0) < -1e-12 for row in selected),
                               min_weak_template_retention=min(weak, default=None),
                               median_weak_template_retention=float(np.median(weak)) if weak else None))
    return output


def main(args):
    args.results.mkdir(parents=True, exist_ok=True)
    if not args.paths_only:
        stage = matched_stage_panel(args.runs, args.packs, args.prior)
        (args.results / "review_stage_gate.json").write_text(json.dumps(stage, indent=2, allow_nan=False) + "\n")
    if args.gate_only:
        return
    gate_file = args.results / "review_stage_gate.json"
    stage = json.loads(gate_file.read_text()) if gate_file.is_file() else None
    all_rows, all_guards = [], []
    for case in CASES:
        truth = read_pack(args.prior / "data" / "private" / f"{case}.npz")
        for view in ("full", "half"):
            obs = f"{case}__{view}"
            pubfile = args.packs / f"{obs}.npz"
            public = read_pack(pubfile)
            for method in NEW:
                run = read_pack(args.runs / f"{obs}__{method}.npz")
                metadata = json.loads(str(run["run_metadata"].item()))
                with pubfile.open("rb") as source:
                    assert hashlib.file_digest(source, "sha256").hexdigest() == metadata["input_sha256"]
                rules = metadata["settings"]
                fresh_rows, guards = same_state_losses(run, obs, method, public, truth, rules)
                all_rows.extend(fresh_rows)
                all_guards.extend(guards)
            cases = {("strong_weak", "half"): ["dbim"], ("closed_shell", "full"): ["cie_hard", "cie_soft"]}
            for method in cases.get((case, view), []):
                historical = read_pack(args.prior / "runs" / f"{obs}__{method}.npz")
                historic_rows, _ = same_state_losses(historical, obs, method, public, truth, rules, counterfactual=True)
                all_rows.extend(historic_rows)
    write_table(args.results / "review_stage_direction.csv", all_rows)
    write_table(args.results / "review_stage_direction_summary.csv", direction_summary(all_rows, stage))
    (args.results / "review_stage_projection_guard.json").write_text(json.dumps(all_guards, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--packs", type=Path, default=HERE / "data" / "public")
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paths-only", action="store_true")
    mode.add_argument("--gate-only", action="store_true")
    main(parser.parse_args())
