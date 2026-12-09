"""Run frozen 0.5–4 GHz circuit holdouts and export end-to-end Touchstone fixtures."""

import argparse
import csv
import gzip
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench import STATES, band_metrics, error, fro, get_ideal, spectrum, terminate_y, write_json
from calibration import embedded, fit_chart, recover_series, unembed
from circuit_twin import CORNERS, R_DIFF, external_loads, feed, make_board, resistor_fixture, series_isolation_db
from touchstone_io import Z0, blocks, cascade_s, deembed_s, sym, uncoupled_fixture, write_s, y_to_s

SIGMA = 1e-4
HOLD = {"X1": "ring", "X2": "label", "X3": "ring"}
CAPS = (0, 2, 5, 10, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200)
DRIFT = (0., .001, .002, .003, .005)


def noise(values, rng, sigma):
    perturb = sigma/np.sqrt(2)*(rng.normal(size=values.shape) + 1j*rng.normal(size=values.shape))
    return values + sym(perturb)


def wave(feed_s, board, u):
    return cascade_s(feed_s, y_to_s(terminate_y(board, u)))


def boards(f, n, corner, cap, drift=0., cycle=0, jump="", tail=0., ladder=False,
           witness=False, bridge_half_mm=4., jitter=None):
    states = (*STATES, "series", "series_witness") if witness else (*STATES, "series")
    return {
        name: make_board(f, n, name, CORNERS[corner], cap, drift=drift,
                         jitter=drift/4 if jitter is None else jitter, seed=cycle+17*j,
                         jump=jump, ladder=ladder, tail_ff=tail, witness=witness,
                         bridge_half_mm=bridge_half_mm)
        for j, name in enumerate(states)
    }


def loads_at(board, u):
    characterized = np.stack([terminate_y(board[state], u) for state in STATES], axis=1)
    return characterized - characterized[:, :1]


def fit_run(f, old, online, feed_s, background, target, load_bank,
            seed, downstream=False, setup_est=None, witness=False, noise_rms=SIGMA):
    n = target.shape[-1]
    matched = np.broadcast_to(np.eye(n), target.shape)
    loads = loads_at(old, matched)
    ideal = get_ideal(loads)
    rng = np.random.default_rng(seed)
    state0 = target if downstream else background
    anchors = np.stack([noise(wave(feed_s, online[state], state0), rng, noise_rms)
                        for state in STATES], axis=1)
    target_clean = wave(feed_s, online["off"], target)
    target_wave = noise(target_clean, rng, noise_rms)
    series_wave = noise(wave(feed_s, online["series"], target), rng, noise_rms) if downstream else None
    witness_wave = noise(wave(feed_s, online["series_witness"], target), rng, noise_rms) if witness else None
    truth = np.stack([wave(feed_s, online[HOLD[key]], target+load) for key, load in load_bank.items()])
    u_fit = np.full_like(target, np.nan)
    predicted = np.full_like(truth, np.nan)
    fallback = series_flagged = 0
    bad = []
    alternatives = []
    for k in range(len(f)):
        try:
            chart, audit = fit_chart(loads[k], anchors[k], ideal[k])
            fallback += int(audit["fallback"])
            if not (audit["success"] and audit["locally_identifiable"]):
                bad.append(k)
            a, b = old["off"][k], old["series"][k]
            if downstream:
                extra = (witness_wave[k], old["series_witness"][k], None) if witness else None
                u, result = recover_series(
                    chart, series_wave[k], a, b, np.eye(n)*R_DIFF/Z0, extra=extra
                )
                if result["distinct_competitive_passive_candidate"]:
                    alternatives.append(k)
                if not (result["success"] and result["locally_identifiable"]
                        and result["strictly_passive"] and not result["distinct_competitive_passive_candidate"]):
                    series_flagged += 1
                    bad.append(k)
                ref = embedded(a, u)
            else:
                ref = embedded(a, background[k])
                u = unembed(a, ref + chart.inverse(target_wave[k]))
            u_fit[k] = u
            for idx, (key, added) in enumerate(load_bank.items()):
                state = HOLD[key]
                predicted[idx, k] = chart.apply(
                    embedded(a, u + added[k]) + loads[k, STATES.index(state)] - ref
                )
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError):
            bad.append(k)
    report = summarize_fit(f, predicted, truth, target_clean, u_fit, target, background)
    report.update(failed_bins=len(set(bad)), failed_bin_ghz=(f[sorted(set(bad))]/1e9).tolist(),
                  fallback_bins=fallback, series_flagged_bins=series_flagged,
                  competing_series_bin_ghz=(f[alternatives]/1e9).tolist())
    actual = loads_at(online, state0)
    report["load_model_error_max_pct"] = float(np.max(error(actual[:, 1:], loads[:, 1:]))*100)
    if setup_est is not None:
        b0_prediction = predict_static(old, setup_est, target_wave, load_bank, loads)
        report["external_feed_baseline"] = summarize_fit(
            f, b0_prediction[0], truth, target_clean, b0_prediction[1], target, background)
    return report


def summarize_fit(f, pred, truth, zero, fitted, target, bg):
    if not np.isfinite(pred).all() or not np.isfinite(fitted).all():
        return {"holds": {}, "worst_hold_pct": None, "worst_increment_pct": None,
                "bare_passivity": None, "predicted_passivity": None}
    report = {}
    for k, name in enumerate(HOLD):
        report[name] = {
            "raw_full": band_metrics(error(pred[k], truth[k]), f),
            "raw_increment": band_metrics(error(pred[k]-zero, truth[k]-zero), f),
        }
    return {
        "holds": report, "worst_hold_pct": max(x["raw_full"]["max_pct"] for x in report.values()),
        "worst_increment_pct": max(x["raw_increment"]["max_pct"] for x in report.values()),
        "bare_q_s": band_metrics(error(y_to_s(fitted), y_to_s(target)), f),
        "delta_q_y": band_metrics(error(fitted-bg, target-bg), f),
        "bare_passivity": float(spectrum(y_to_s(fitted)).max()),
        "predicted_passivity": float(spectrum(pred).max()),
    }


def predict_static(board, feed_s, raw, load_bank, loads):
    virt = sym(deembed_s(feed_s, raw))
    from touchstone_io import s_to_y
    fitted = unembed(board["off"], sym(s_to_y(virt)))
    predicted = np.stack([
        cascade_s(feed_s, y_to_s(terminate_y(board["off"], fitted+added)
                                 + loads[:, STATES.index(HOLD[key])]))
        for key, added in load_bank.items()
    ])
    return predicted, fitted


def offline_extrapolation(f, old, online, n, load_bank, upstream, background, target):
    matched = np.broadcast_to(np.eye(n), target.shape)
    lcal = loads_at(old, matched)
    baseline = wave(upstream, online["off"], target)
    model = np.stack([cascade_s(upstream, y_to_s(terminate_y(old["off"], target+val)
                      + lcal[:, STATES.index(HOLD[key])])) for key, val in load_bank.items()])
    physical = np.stack([wave(upstream, online[HOLD[key]], target+val)
                         for key, val in load_bank.items()])
    # Does known termination affect the estimated shunt? This check does not fit a chart.
    zmax = 0.
    pblocks = 0.
    for k, (key, added) in enumerate(load_bank.items()):
        j = STATES.index(HOLD[key])
        observed = terminate_y(online[HOLD[key]], target+added) - terminate_y(online["off"], target+added)
        zmax = max(zmax, float(error(observed, lcal[:, j]).max()*100))
        d = online[HOLD[key]] - online["off"]
        a, b, c, q = blocks(d)
        non_p = np.sqrt(fro(b)**2 + fro(c)**2 + fro(q)**2)
        pblocks = max(pblocks, float((non_p/np.maximum(fro(a), 1e-8)).max()*100))
    result = {
        "worst_hold_pct": float(error(model, physical).max()*100),
        "worst_increment_pct": float(error(model-baseline, physical-baseline).max()*100),
        "termination_dependence_pct": zmax, "non_p_block_pct": pblocks,
    }
    return result


def save_board_example(f, out, old, n, bank, matched):
    root = out/"offline"
    states = {}
    launches = []
    for p in range(2*n):
        t = (0.987-.001*p)*np.exp(-2j*np.pi*f*(22+p)*1e-12)
        signal = np.zeros((len(f), 2, 2), complex)
        signal[:, 1, 0] = signal[:, 0, 1] = t
        signal[:, 0, 0] = .011
        signal[:, 1, 1] = -.01
        path = f"launch_{p+1:02d}.s2p"
        write_s(root/path, f, signal)
        launches.append(signal)
    fixtures = uncoupled_fixture(launches)
    for state, board in old.items():
        measured = cascade_s(fixtures, y_to_s(board))
        if n == 2:
            path = f"{state}.s4p"
            write_s(root/path, f, measured)
            states[state] = path
            continue
        pairs = []
        for i in range(2*n):
            for j in range(i+1, 2*n):
                path = f"pairs/{state}_{i+1}_{j+1}.s2p"
                write_s(root/path, f, measured[:, [i,j], :][:, :, [i,j]])
                pairs.append([i+1, j+1, path])
        states[state] = {"pairs": pairs, "max_diag_spread": .001}
    matched_path = f"matched.s{n}p"
    write_s(root/matched_path, f, y_to_s(matched))
    audit_terminations = {}
    for key, load in bank.items():
        path = f"audit_{key}.s{n}p"
        # These offline audit networks differ from the online target + held networks.
        write_s(root/path, f, y_to_s(matched+load))
        audit_terminations[key] = path
    write_json(root/"manifest.json", {"ports": n, "run_type": "synthetic",
        "states": states, "characterization_load": matched_path,
        "launches": [f"launch_{p+1:02d}.s2p" for p in range(2*n)],
        "nominal_series_ohm": [R_DIFF]*n, "audit_terminations": audit_terminations})


def save_case(f, out, n, bank, bg, ut, old, online, upstream, regime):
    rng = np.random.default_rng(27009+n)
    training = out/"legal"
    hold_truth = out/"held"
    anchors = {}
    for state in STATES:
        name = f"{state}.s{n}p"
        write_s(training/name, f, noise(wave(upstream, online[state], bg if regime == "II" else ut), rng, SIGMA))
        anchors[state] = name
    zero = wave(upstream, online["off"], ut)
    target = f"target.s{n}p"
    write_s(training/target, f, noise(zero, rng, SIGMA))
    serial = f"series.s{n}p"
    write_s(training/serial, f, noise(wave(upstream, online["series"], ut), rng, SIGMA))
    background = f"blank_q.s{n}p"
    write_s(training/background, f, y_to_s(bg))
    write_s(hold_truth/target, f, zero)
    write_s(hold_truth/f"true_q.s{n}p", f, y_to_s(ut))
    np.savez_compressed(hold_truth/"true_delta.npz", frequency_hz=f, delta_q_y=ut-bg)
    models = {}
    observed = {}
    for key, addition in bank.items():
        file = f"{key}.s{n}p"
        write_s(training/file, f, y_to_s(addition))
        write_s(hold_truth/file, f, wave(upstream, online[HOLD[key]], ut+addition))
        models[key] = {"q_load": file, "state": HOLD[key]}
        observed[key] = {"wave": file, "zero_wave": target}
    base = {"id": f"pmhw09_n{n}_dut1__R{regime}_touchstone", "method": "native" if regime == "II" else "downstream",
            "characterization": "../../offline/board.npz", "background_bare": background,
            "anchor_waves": anchors, "hold_models": models}
    base["target_wave" if regime == "II" else "series_wave"] = target if regime == "II" else serial
    if "series_witness" in online:
        name = f"series_witness.s{n}p"
        data = wave(upstream, online["series_witness"], ut)
        write_s(training/name, f, noise(data, rng, SIGMA))
        base["series_witness_wave"] = name
    write_json(training/"manifest.json", base)
    if regime == "II":
        stale = feed(f, n, 0)
        write_s(training/f"feed.s{2*n}p", f, stale)
        raw = {"id": base["id"], "characterization": base["characterization"],
               "target_wave": target, "background_bare": background, "hold_models": models,
               "feed": f"feed.s{2*n}p", "method": "stale"}
        write_json(training/"stale.json", raw)
        standards = [np.full(len(f), -.983, complex), .977*np.exp(-2j*np.pi*f*17e-12),
                     .008*np.exp(-2j*np.pi*f*41e-12)]
        a, b, c, d = blocks(upstream)
        files = []
        for j, gamma_case in enumerate(standards):
            name = f"sol_standard_{j+1}.s1p"
            write_s(training/name, f, gamma_case[:, None, None])
            files.append(name)
        sol = []
        for p in range(n):
            observed_sol = []
            for j, gamma_case in enumerate(standards):
                w = a[:, p, p]+b[:, p, p]*c[:, p, p]*gamma_case/(1-d[:, p, p]*gamma_case)
                name = f"sol_p{p+1}_{j+1}.s1p"
                write_s(training/name, f, w[:, None, None])
                observed_sol.append(name)
            sol.append({"known": files, "observed": observed_sol})
        write_json(training/"sol.json", {**raw, "method": "sol", "sol": sol})
    write_json(hold_truth/"manifest.json", {"observed": observed, "bare_truth": f"true_q.s{n}p",
                                         "delta_q_truth": "true_delta.npz"})


def save_repeat(f, out, n, upstream, old, bg):
    rng = np.random.default_rng(120909+n)
    reference = {}
    cycles = []
    for cycle in range(-1, 50):
        local = old if cycle < 0 else boards(f, n, "nominal", 0, cycle=6609+cycle, jitter=.001)
        files = {}
        for state in STATES:
            run = "reference" if cycle < 0 else f"cycle_{cycle+1:02d}"
            name = f"{run}/{state}.s{n}p"
            write_s(out/name, f, noise(wave(upstream, local[state], bg), rng, SIGMA))
            files[state] = name
        if cycle < 0:
            reference = files
        else:
            cycles.append(files)
    write_json(out/"manifest.json", {"characterization": "../offline/board.npz",
                                    "reference_anchors": reference, "cycles": cycles})


def four_shunt_control(f, board, upstream, bg, target, bank):
    n = bg.shape[-1]
    y0 = terminate_y(board["off"], bg)
    loads = loads_at(board, np.broadcast_to(np.eye(n), bg.shape))
    signs = np.ones(n)
    signs[0] = -1
    gauge = signs[:, None] * signs[None, :]
    quotient = terminate_y(board["off"], target+bank["X3"]) - y0
    hold = quotient + loads[:, 4]
    held = cascade_s(upstream, y_to_s(y0+hold))
    wrong = cascade_s(upstream, y_to_s(y0+gauge*hold))
    return {
        "max_absolute_first_four_load_invariance": float(fro(loads[:, :4] * gauge - loads[:, :4]).max()),
        "same_branch_holdout_max_pct": float(error(wrong, held).max()*100),
        "scope": "ordinary four shunts with ring removed; not the indefinite-metric RLC construction",
    }


def write_csv(path, rows):
    keys = ("ports", "dut", "corner", "bypass_ff", "char_drift_pct", "blind_max_pct",
            "oracle_prediction_max_pct", "delta_max_pct", "independence_max_pct", "failed_bins")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in keys} for row in rows)


def figure(path, rows, series, f):
    fig, ax = plt.subplots(1, 3, figsize=(14.7, 4.3), layout="constrained")
    for n, color in [(2, "#336b91"), (4, "#b95225")]:
        base = [x for x in rows if x["ports"] == n and x["char_drift_pct"] == 0 and x["bypass_ff"] is not None]
        high = [max((y["blind_max_pct"] if y["blind_max_pct"] is not None else 1000.)
                    for y in base if y["bypass_ff"] == cap) for cap in CAPS]
        independent = [max(y["independence_max_pct"] for y in base if y["bypass_ff"] == cap) for cap in CAPS]
        ax[0].plot(CAPS, high, "o-", color=color, ms=4, label=f"{n} ports")
        ax[1].plot(CAPS, independent, "o-", color=color, ms=4, label=f"{n} ports")
    for level, color, label in [(2, "#347453", "2% go"), (5, "#8e4551", "5% stop")]:
        ax[0].axhline(level, color=color, linestyle="--", label=label)
    ax[0].set(xlabel="Cross-plane capacitance per edge (fF)", ylabel="Worst blind raw-wave error (%)",
              title="A · Independent loaded predictions", yscale="log")
    ax[1].axhline(.2, color="#347453", linestyle="--", label="0.2%")
    ax[1].set(xlabel="Cross-plane capacitance per edge (fF)", ylabel="Worst shunt change on new termination (%)",
              title="B · Transfer of characterized loads", ylim=(-.008, 32))
    ax[1].set_yscale("symlog", linthresh=.2)
    for key, label, color in [("corrected", "Downstream fit", "#347453"), ("upstream_only", "Upstream-only (perfect feed)", "#b95225")]:
        curve = series["n4_dut1"][key].get("delta_q_y", {}).get("per_frequency_pct")
        if curve is not None:
            ax[2].plot(f/1e9, curve, linewidth=2, label=label, color=color)
    flags = series["n4_dut1"]["corrected"]["failed_bin_ghz"]
    if flags:
        ax[2].axvspan(min(flags), max(flags), color="#b95225", alpha=.12, label="Flagged band")
    ax[2].set(xlabel="Frequency (GHz)", ylabel="DUT-plane ΔY error (%)", title="C · Target-period jump at p", yscale="log")
    for a in ax:
        a.grid(alpha=.25, which="both")
        a.legend(frameon=False, fontsize=8)
    fig.savefig(path.with_suffix(".png"), dpi=190)
    fig.savefig(path.with_suffix(".pdf"))


def run(f, output, examples):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    rows, cases, regimes3, controls = [], {}, {}, {}
    for n in (2, 4):
        match = np.broadcast_to(np.eye(n), (len(f), n, n))
        upstream = feed(f, n, 1)
        stale = feed(f, n, 0)
        bank = external_loads(f, n)
        b = [resistor_fixture(f, n, s) for s in range(3)]
        t = [resistor_fixture(f, n, s, True) for s in range(3)]
        for corner in CORNERS:
            for cap in CAPS:
                old = boards(f, n, corner, cap)
                for d, (bg, target) in enumerate(zip(b, t)):
                    audit = offline_extrapolation(f, old, old, n, bank, upstream, bg, target)
                    case = f"pmhw09_n{n}_dut{d+1}__{corner}_C{cap}_D0"
                    actual = fit_run(f, old, old, upstream, bg, target, bank, 7009+d)
                    rows.append({"ports": n, "dut": d+1, "corner": corner, "bypass_ff": cap,
                                 "char_drift_pct": 0., "blind_max_pct": actual["worst_hold_pct"],
                                 "oracle_prediction_max_pct": audit["worst_hold_pct"],
                                 "delta_max_pct": actual.get("delta_q_y", {}).get("max_pct"),
                                 "independence_max_pct": audit["termination_dependence_pct"],
                                 "failed_bins": actual["failed_bins"]})
                    cases[case] = {"factorization": audit, "live_chart": actual}
        old = boards(f, n, "nominal", 0)
        for drift in DRIFT:
            online = boards(f, n, "nominal", 0, drift=drift)
            for d, (bg, target) in enumerate(zip(b, t)):
                actual = fit_run(f, old, online, upstream, bg, target, bank, 9009+d,
                                 setup_est=stale if drift == 0. else None)
                audit = offline_extrapolation(f, old, online, n, bank, upstream, bg, target)
                case = f"pmhw09_n{n}_dut{d+1}__nominal_loadshift{100*drift:g}pct"
                cases[case] = {"factorization": audit, "live_chart": actual}
                rows.append({"ports": n, "dut": d+1, "corner": "nominal", "bypass_ff": None,
                             "char_drift_pct": 100*drift, "blind_max_pct": actual["worst_hold_pct"],
                             "delta_max_pct": actual.get("delta_q_y", {}).get("max_pct"),
                             "independence_max_pct": audit["termination_dependence_pct"],
                             "failed_bins": actual["failed_bins"]})
        for d, (bg, target) in enumerate(zip(b, t)):
            primary = boards(f, n, "nominal", 0, jump="cap")
            wrong = boards(f, n, "nominal", 0, jump="cap", tail=100.)
            corrected = fit_run(f, old, primary, feed(f, n, 2), bg, target, bank, 5009+d, downstream=True)
            downstream_tail = fit_run(f, old, wrong, feed(f, n, 2), bg, target, bank, 5009+d, downstream=True)
            current = feed(f, n, 2)
            target_wave = wave(current, primary["off"], target)
            predicted, estimate = predict_static(old, current, target_wave, bank, loads_at(old, match))
            truth = np.stack([wave(current, primary[HOLD[k]], target+y) for k, y in bank.items()])
            upstream_only = summarize_fit(f, predicted, truth, target_wave, estimate, target, bg)
            witness_old = boards(f, n, "nominal", 0, witness=True)
            witness_online = boards(f, n, "nominal", 0, jump="cap", witness=True)
            witness_result = fit_run(f, witness_old, witness_online, current, bg, target, bank,
                                     5009+d, downstream=True, witness=True)
            shared_off = boards(f, n, "nominal", 0, jump="shared_off")
            shared_on = boards(f, n, "nominal", 0, jump="shared_cap")
            shared = fit_run(f, shared_off, shared_on, current, bg, target, bank, 5009+d, downstream=True)
            regimes3[f"n{n}_dut{d+1}"] = {"corrected": corrected, "upstream_only": upstream_only,
                                         "unknown_tail_100ff": downstream_tail,
                                         "shared_shunt_stub": shared, "second_series_witness": witness_result}
        if n == 4:
            ladder = boards(f, n, "nominal", 0, ladder=True)
            controls["4p_budget_matched_ladder"] = fit_run(
                f, ladder, ladder, upstream, b[0], t[0], bank, 22009)
            controls["4p_remove_ring"] = four_shunt_control(f, old, upstream, b[0], t[0], bank)
        for mm in (8., 12.):
            length_board = boards(f, n, "nominal", 0, bridge_half_mm=mm)
            controls[f"n{n}_bridge_{2*mm:g}mm"] = fit_run(
                f, length_board, length_board, upstream, b[0], t[0], bank, 22009)
        full_follow_through = blocks(upstream)[2][:, 0, 1]
        controls[f"n{n}_feed_and_board"] = {
            "matched_coupler_amplitude_db": -20.,
            "through_cross_db_range": [
                float(np.min(20*np.log10(abs(full_follow_through)))),
                float(np.max(20*np.log10(abs(full_follow_through)))),
            ],
            "live_feed_sigma_max": float(spectrum(upstream).max()),
            "off_board_sigma_max": float(spectrum(y_to_s(old["off"])).max()),
            "series_board_sigma_max": float(spectrum(y_to_s(old["series"])).max()),
        }
        if examples is not None:
            root = examples/f"n{n}"
            save_board_example(f, root, old, n, bank, match)
            save_case(f, root/"regime_ii", n, bank, b[0], t[0], old, old, upstream, "II")
            save_case(f, root/"regime_iii", n, bank, b[0], t[0], old, boards(f, n, "nominal", 0, jump="cap"),
                      feed(f, n, 2), "III")
            save_repeat(f, root/"repeat", n, upstream, old, b[0])
            witness_root = examples/f"n{n}_witness"
            save_board_example(f, witness_root, witness_old, n, bank, match)
            save_case(f, witness_root/"regime_iii", n, bank, b[0], t[0], witness_old,
                      witness_online, feed(f, n, 2), "III")
    qualifying = {}
    for n in (2, 4):
        grid = [r for r in rows if r["ports"] == n and r["bypass_ff"] is not None]
        for criterion, threshold in (("blind_max_pct", 2.), ("independence_max_pct", .2)):
            state = None
            first_failure = None
            for cap in CAPS:
                found = [r for r in grid if r["bypass_ff"] == cap]
                if criterion == "blind_max_pct" and any(
                    r["failed_bins"] or r[criterion] is None for r in found
                ):
                    first_failure = {"fF": cap, "reason": "incomplete fit"}
                    break
                worst = max(r[criterion] for r in found)
                if worst >= threshold:
                    first_failure = {"fF": cap, "worst_pct": worst}
                    break
                state = cap
            qualifying[f"n{n}_{criterion}"] = {
                "largest_passing_prefix_fF": state, "first_failure": first_failure,
                "matched_coupon_iso_db_at_last_pass": None if not state else float(series_isolation_db(state)),
            }
    write_csv(output/"sweep.csv", rows)
    write_json(output/"summary.json", {"frequency_ghz": (f/1e9).tolist(), "corners": {
                                name: vars(c) for name, c in CORNERS.items()}, "sigma": SIGMA,
        "rows": rows, "series": regimes3, "controls": controls, "isolation": qualifying,
        "seconds": perf_counter()-start})
    import json
    with gzip.open(output/"frequency_evidence.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(cases, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    figure(output/"qualification", rows, regimes3, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--examples", type=Path, help="Write offline and online legal/held Touchstone packages")
    parser.add_argument("--points", type=int, default=141)
    args = parser.parse_args()
    if args.points < 3:
        parser.error("at least 3 frequencies required")
    run(np.linspace(.5e9, 4e9, args.points), args.output, args.examples)


if __name__ == "__main__":
    main()
