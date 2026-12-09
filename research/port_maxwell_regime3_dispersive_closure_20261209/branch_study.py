"""Compare native A/B, continuous A/B, third-arm GLS and wideband GLS."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

from branch_history import F, HERE, np
from branch_model import (
    CANDIDATE_CAPS_PF, RESISTIVE, Chart, Local, _board_blocks, _complex_tangent,
    _embed, _min_passive, band_gls, matrix_basis, series_board, track,
)

from bench import STATES, get_ideal
from calibration import fit_chart
from simulate import HOLD, SIGMA, external_loads, feed, loads_at, noise, resistor_fixture, wave
from touchstone_io import y_to_s


ARTIFACTS = HERE.parents[1] / ".artifacts" / HERE.name
DWELLS = (1, 2, 4, 16)
STRESS = ((2, 1, "setup1", 0., 1), (4, 1, "setup1", 0., 1),
          (2, 1, "drift0p1", .001, 2), (4, 1, "drift0p1", .001, 2))


def _relative(left, right):
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(right), 1e-300))


def _rms(value):
    return float(np.linalg.norm(value) / np.sqrt(value.size))


def nominal_loads(n):
    w = F / 4e9
    ident = np.eye(n)
    skew = np.diag(np.linspace(-.12, .10, n))
    return {
        "matched": np.broadcast_to(ident, (len(F), n, n)),
        "lower_complex": (.62 + 1j*.44*w[:, None, None]) * ident + skew,
        "higher_complex": (1.32 + 1j*.86*w[:, None, None]) * ident - skew,
    }


def nominal_design(output):
    """Predeclared maximin high-band information index, no circuit DUT labels."""
    rows, details = [], []
    for n in (2, 4):
        basis, upper = matrix_basis(n)
        eye = np.eye(n)
        for arm in (RESISTIVE, *CANDIDATE_CAPS_PF):
            board = series_board(n, arm)
            all_sigma, a_sigma, c_phase, c_orth, ratios = [], [], [], [], []
            for design_name, target in nominal_loads(n).items():
                for i, f in enumerate(F):
                    off = board["off"][i]
                    states = _board_blocks(np.stack([off, board["series"][i], board["series_witness"][i]]), n)
                    effective = _embed(states, target[i])
                    chart = Chart(-eye, np.sqrt(2.)*eye, eye + effective[0])
                    _, o, s, delta = _complex_tangent(chart, states, target[i], basis, upper)
                    tangent = o - s
                    ab, ac = [delta[j][upper] for j in (0, 1)]
                    phase = float(np.angle(np.vdot(ab, ac), deg=True))
                    cosine = abs(np.vdot(ab, ac).real) / (np.linalg.norm(ab) * np.linalg.norm(ac))
                    sigma_ab = float(np.linalg.svd(tangent[0], compute_uv=False)[-1])
                    sv = np.linalg.svd(tangent.reshape(-1, len(basis)), compute_uv=False)
                    details.append(dict(ports=n, arm=arm, load=design_name, frequency_ghz=f/1e9,
                                        c_vs_b_phase_deg=phase, real_orthogonality=np.sqrt(max(0., 1-cosine**2)),
                                        sigma_min_ab=sigma_ab, sigma_min_abc=float(sv[-1]),
                                        abc_condition=float(sv[0]/sv[-1])))
                    if f >= 3.5e9:
                        all_sigma.append(sv[-1]); a_sigma.append(sigma_ab)
                        c_phase.append(phase); c_orth.append(np.sqrt(max(0., 1.-cosine**2)))
                        ratios.append(sv[-1]/max(1e-300, sigma_ab))
            rows.append(dict(ports=n, arm=arm, high_band_min_abc_sigma=float(min(all_sigma)),
                             high_band_min_ab_sigma=float(min(a_sigma)),
                             phase_abs_median_deg=float(np.median(np.abs(c_phase))),
                             orthogonality_min=float(min(c_orth)),
                             min_abc_vs_ab=float(min(ratios))))
    selection = {
        n: max([r for r in rows if r["ports"] == n and r["arm"] != RESISTIVE],
               key=lambda row: row["high_band_min_abc_sigma"])["arm"]
        for n in (2, 4)
    }
    write_csv(output / "branch_nominal_design_frequencies.csv", details)
    (output / "branch_nominal_design.json").write_text(json.dumps({
        "design": "Maximize minimum stacked complex wave Jacobian sigma_min over 3.5–4 GHz and 3 declared nominal loads",
        "selected_pf": selection, "summary": rows, "capacitor_model": "series C plus nominal 3.3 ohm ESR",
    }, indent=2) + "\n")
    print("Selected capacitances in pF", selection, flush=True)
    return selection


def acquired(n, index, arm, drift, setup, *, seed_base=5009):
    """Receiver generator. Only its returned waves cross into inversion."""
    characterized = series_board(n, arm)
    online = series_board(n, arm, online=True, drift=drift)
    target = resistor_fixture(F, n, index, True)
    wiring = feed(F, n, setup)
    names = (*STATES, "off", "series") + (("series_witness",) if arm is not None else ())
    clean = np.stack([wave(wiring, online[key], target) for key in names])
    rng = np.random.default_rng(seed_base + index)
    # Same random sequence as simulate.fit_run, including separately read OFF.
    standardized_noise = np.stack([noise(np.zeros_like(w), rng, 1.) for w in clean])
    return characterized, clean, standardized_noise


def estimate(n, characterized, waves, arm, sigma, *, common_covariance=False):
    """Online estimation. Inputs are characterized fixtures and receiver waves."""
    start = perf_counter()
    known = loads_at(characterized, np.broadcast_to(np.eye(n), (len(F), n, n)))
    ideal = get_ideal(known)
    anchor_waves = waves[:len(STATES)].transpose(1, 0, 2, 3)
    series_waves = waves[len(STATES) + 1:].transpose(1, 0, 2, 3)
    states = ("off", "series") + (("series_witness",) if arm is not None else ())
    board = np.stack([characterized[key] for key in states], axis=1)
    locals_ = []
    fits, root_sets, historical_competitive, chart_failed = [], [], [], []
    refinements, witness_info, whiteners, gls_competitive, gls_misfit = [], [], [], [], []
    for i in range(len(F)):
        chart, audit = fit_chart(known[i], anchor_waves[i], ideal[i])
        local = Local(chart, board[i], series_waves[i])
        locals_.append(local)
        chart_failed.append(not (audit["success"] and audit["locally_identifiable"]))
        fit, competing, roots = local.roots(mixed=F[i] >= 3.3e9)
        fits.append(fit.u)
        root_sets.append(roots)
        historical_competitive.append(competing)
        if arm is not None:
            independent = local.witness(roots, known[i], sigma)
            witness_info.append(independent)
            reference = roots[independent[0]].u if common_covariance else None
            estimate_i, whitener, competing_gls, cost = local.refined(
                roots, known[i], sigma, covariance_reference=reference)
            refinements.append(estimate_i)
            whiteners.append(whitener)
            gls_competitive.append(competing_gls)
            gls_misfit.append(cost)
    elapsed_local = perf_counter() - start
    tracked, track_idx = track(root_sets)
    evidence = dict(methods={"historical_ab": np.asarray(fits), "continued_ab": tracked},
                    roots=root_sets, historic_competitive=np.asarray(historical_competitive),
                    chart_failed=np.asarray(chart_failed), track_index=track_idx, locals=locals_,
                    known=known, seconds_local=elapsed_local, wideband_stop=None, steps=None)
    if arm is not None:
        wideband, steps, stop = band_gls(locals_, np.asarray(refinements), whiteners)
        evidence.update(witness_info=np.asarray(witness_info), gls_competitive=np.asarray(gls_competitive),
                        gls_misfit=np.asarray(gls_misfit), wideband_stop=stop, steps=steps)
        evidence["methods"].update(third_arm_local_gls=np.asarray(refinements), third_arm_band_gls=wideband)
    evidence["seconds_total"] = perf_counter() - start
    return evidence


def _branch_diagnostics(result, truth, i):
    local, roots = result["locals"][i], result["roots"][i]
    u = truth[i]
    _, off, sr, delta = _complex_tangent(local.chart, local.blocks, u, local.basis, local.upper)
    tangent = off - sr
    s0 = np.linalg.svd(tangent[0], compute_uv=False)
    sa = np.linalg.svd(tangent.reshape(-1, local.m), compute_uv=False)
    def scale(terms):
        return np.linalg.norm(terms.ravel())

    al, bl = off[0].ravel(), sr[0].ravel()
    angle = float(np.angle(np.vdot(al, bl), deg=True))
    dot = np.vdot(al, bl).real / (np.linalg.norm(al) * np.linalg.norm(bl))
    cancellation = float(scale(tangent[0]) / max(scale(off[0]), scale(sr[0])))
    truth_dist = np.array([_relative(root.u, u) for root in roots])
    true = int(np.argmin(truth_dist))
    rank = [j for j in range(len(roots)) if j != true]
    root_distance = min((_relative(roots[j].u, roots[true].u) for j in rank), default=np.nan)
    qs = local.chart.inverse(local.waves[0])
    ideal_h = -qs * (24.9/50)
    discriminant = ideal_h @ ideal_h + 4*ideal_h
    disc_gap = float(np.min(np.sqrt(np.abs(np.linalg.eigvals(discriminant)))) / (24.9/50))
    ppm = local.chart.k.T @ np.linalg.inv(local.waves[0] - local.chart.a)
    chart_inverse_amp = float(np.linalg.norm(ppm, 2)**2)
    c_phase = (float(np.angle(np.vdot(delta[0][local.upper], delta[1][local.upper]), deg=True))
               if local.state_count > 1 else np.nan)
    return dict(passive_root_count=len(roots), approximate_true_branch=true,
                branch_oracle_relative_error=float(truth_dist[true]), nearest_other_root_rel=root_distance,
                ideal_seed_root_gap=disc_gap, transfer_inner_phase_deg=angle,
                transfer_real_alignment=float(dot), ab_tangent_retention=cancellation,
                raw_jac_sigma_min_ab=float(s0[-1]), raw_jac_condition_ab=float(s0[0]/s0[-1]),
                raw_jac_sigma_min_all=float(sa[-1]), raw_jac_condition_all=float(sa[0]/sa[-1]),
                abc_separation_gain=float(sa[-1]/max(1e-300, s0[-1])),
                chart_inverse_amp=chart_inverse_amp, delta_c_vs_b_phase_deg=c_phase)


def score(n, index, arm, dwell, result, stress, setup, drift, *, online_board_override=None):
    """Offline truth audit, called only after material estimates are frozen."""
    truth = resistor_fixture(F, n, index, True)
    bg = resistor_fixture(F, n, index)
    boards_online = (series_board(n, arm, online=True, drift=drift)
                     if online_board_override is None else online_board_override)
    wiring, load_bank = feed(F, n, setup), external_loads(F, n)
    hold_truth = np.stack([wave(wiring, boards_online[HOLD[key]], truth + load) for key, load in load_bank.items()])
    delta = truth - bg
    diag = [_branch_diagnostics(result, truth, i) for i in range(len(F))]
    point_rows, summaries, numeric = [], [], {}
    for method, estimates in result["methods"].items():
        wrong = []
        full_hold = np.zeros(len(F))
        branches = np.zeros(len(F), dtype=int)
        for i, est in enumerate(estimates):
            roots = result["roots"][i]
            choice = int(np.argmin([np.linalg.norm(est - r.u) for r in roots]))
            branches[i] = choice
            wrong.append(len(roots) > 1 and choice != diag[i]["approximate_true_branch"])
            local = result["locals"][i]
            base = local.board[0]
            ref = _embed(_board_blocks(base, n), est)
            for j, (key, added) in enumerate(load_bank.items()):
                altered = _embed(_board_blocks(base, n), est + added[i])
                predicted = local.chart.apply(altered + result["known"][i, STATES.index(HOLD[key])] - ref)
                full_hold[i] = max(full_hold[i], _relative(predicted, hold_truth[j, i]))
        target_error = 100 * np.linalg.norm(estimates - truth, axis=(-1, -2)) / np.linalg.norm(delta, axis=(-1, -2))
        floor = np.asarray([_min_passive(u) for u in estimates])
        oracle_set = np.array([r["passive_root_count"] > 1 for r in diag])
        # No third-arm evidence enters the native A/B comparisons.
        if method in ("historical_ab", "continued_ab", "continued_ab_gls"):
            unresolved = result["historic_competitive"] if method == "historical_ab" else oracle_set
            witness_counts = np.full(len(F), -1)
            rejected_all = np.zeros(len(F), dtype=bool)
            witness_distance = np.repeat(np.nan, len(F))
        else:
            witness_counts = result["witness_info"][:, 1].astype(int)
            rejected_all = witness_counts == 0
            witness_distance = result["witness_info"][:, 3]
            unresolved = (witness_counts > 1) | result["gls_competitive"]
        base = dict(ports=n, dut=index+1, arm="ab" if arm is None else arm, dwell=dwell, method=method,
                    stress=stress)
        for i, data in enumerate(diag):
            point_rows.append(base | dict(frequency_ghz=F[i]/1e9, **data, wrong_branch=bool(wrong[i]),
                                          selected_branch=int(branches[i]), ab_competitive=bool(oracle_set[i]),
                                          retained_competitor=bool(unresolved[i]),
                                          witness_rejected_all=bool(rejected_all[i]),
                                          witness_accepted_candidates=int(witness_counts[i]),
                                          witness_separation_sigma=witness_distance[i],
                                          historic_ab_competitive=bool(result["historic_competitive"][i]),
                                          chart_fit_failed=bool(result["chart_failed"][i]),
                                          q_delta_error_pct=float(target_error[i]),
                                          held_wave_max_pct=100*float(full_hold[i]), passivity_floor=float(floor[i])))
        frequency_phase_step = np.angle(np.sum(estimates[1:] * estimates[:-1].conj(), axis=(-1, -2)))
        delay = -frequency_phase_step / (2*np.pi*np.diff(F))
        worst = int(np.argmax(target_error))
        summaries.append(base | dict(
            q_delta_max_pct=float(target_error[worst]), q_delta_median_pct=float(np.median(target_error)),
            worst_ghz=F[worst]/1e9, within_five_pct=bool(target_error[worst] < 5.),
            wrong_branch_bins=int(sum(wrong)), oracle_competitive_bins=int(np.sum(oracle_set)),
            historical_competitive_bins=int(np.sum(result["historic_competitive"])),
            retained_competitive_bins=int(np.sum(unresolved)), witness_rejected_all_bins=int(np.sum(rejected_all)),
            chart_failed_bins=int(np.sum(result["chart_failed"])), max_held_wave_pct=100*float(full_hold.max()),
            min_hermitian_y=float(floor.min()), max_bare_wave_sv=float(np.max(np.linalg.norm(y_to_s(estimates), ord=2, axis=(-1, -2)))),
            max_adjacent_delay_ns=float(1e9*np.max(np.abs(delay))),
            max_delay_change_ns=float(1e9*np.max(np.abs(np.diff(delay)))),
            elapsed_local_s=result["seconds_local"], elapsed_total_s=result["seconds_total"],
            band_gls_stop=result["wideband_stop"], band_gls_steps=result["steps"]))
        numeric[method] = estimates
        numeric[f"{method}_wrong_branch"] = np.asarray(wrong)
        numeric[f"{method}_raw_holdout_error"] = full_hold
    roots = np.full((len(F), max(len(at) for at in result["roots"]), n, n), np.nan + 1j*np.nan)
    for i, at in enumerate(result["roots"]):
        roots[i, :len(at)] = np.stack([r.u for r in at])
    numeric.update(offline_truth=truth, offline_background=bg, candidate_roots=roots,
                   frequency_hz=F, offline_holdout_truth=hold_truth)
    return summaries, point_rows, numeric


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_case(job):
    n, index, arm, dwells, stress, drift, setup, artifacts = job
    model, clean, direction = acquired(n, index, arm, drift, setup)
    rows, points = [], []
    for dwell in dwells:
        sigma = SIGMA / np.sqrt(dwell)
        legal_raw = clean + direction * sigma
        result = estimate(n, model, legal_raw, arm, sigma)
        case_rows, case_points, numerical = score(n, index, arm, dwell, result, stress, setup, drift)
        arm_name = "ab" if arm is None else str(arm)
        archive = artifacts / f"{n}p_dut{index+1}_{arm_name}_{dwell}x_{stress}.npz"
        np.savez_compressed(archive, legal_raw_wave=legal_raw, receiver_noise_direction=direction,
                            **numerical)
        # Temporary isolated tables allow a failed job to be retried separately.
        write_csv(archive.with_name(archive.stem + "_summary.csv"), case_rows)
        write_csv(archive.with_name(archive.stem + "_frequencies.csv"), case_points)
        rows.extend(case_rows)
        points.extend(case_points)
        print("study", n, index+1, arm_name, dwell, stress,
              [(r["method"], round(r["q_delta_max_pct"], 2), r["wrong_branch_bins"],
                r["retained_competitive_bins"]) for r in case_rows], flush=True)
    return rows, points


def run(output, artifacts, workers, nominal_only, stress_only):
    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    selection = nominal_design(output)
    if nominal_only:
        return
    if stress_only:
        jobs = [(n, i, selection[n], (1, 2), label, drift, setup, artifacts)
                for n, i, label, drift, setup in STRESS]
    else:
        jobs = [(n, i, arm, DWELLS, "original", 0., 2, artifacts)
                for n in (2, 4) for i in range(3) for arm in (None, RESISTIVE, selection[n])]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_case, jobs))
    rows = [r for a, _ in results for r in a]
    points = [r for _, a in results for r in a]
    stem = "branch_stress" if stress_only else "branch_study"
    write_csv(output / f"{stem}_objects.csv", rows)
    # The fitted and offline arrays are deliberately retained outside the source tree.
    write_csv(artifacts / f"{stem}_frequencies.csv", points)
    (output / f"{stem}_run.json").write_text(json.dumps({
        "seconds_concurrent": perf_counter()-start, "workers": workers,
        "independent_objects": len({(r["ports"], r["dut"]) for r in rows}),
        "object_method_rows": len(rows), "frequency_rows": len(points),
        "frequency_csv": f"{artifacts.name}/{stem}_frequencies.csv",
        "full_arrays": f"{artifacts.name}/<ports>p_dut<id>_<arm>_<dwell>x_<stress>.npz",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"evidence")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--nominal-only", action="store_true")
    parser.add_argument("--stress-only", action="store_true")
    args = parser.parse_args()
    run(args.output, args.artifacts, args.workers, args.nominal_only, args.stress_only)


if __name__ == "__main__":
    main()
