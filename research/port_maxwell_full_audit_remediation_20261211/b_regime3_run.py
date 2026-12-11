"""Reproduce the frozen Regime III circuit-twin tolerance and new-load study."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import inspect
from itertools import product
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".artifacts" /
                                          "port_maxwell_full_audit_remediation_20261211" / "b_regime3" / "mpl"))

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "port_maxwell_regime3_dispersive_closure_20261209"
ARCHIVE = HERE.parents[1] / ".artifacts" / SOURCE.name
OUTPUT = HERE.parents[1] / ".artifacts" / HERE.name / "b_regime3"
EVIDENCE = HERE / "evidence"
DESIGN = json.loads((HERE / "b_regime3_freeze.json").read_text())
sys.path.insert(0, str(SOURCE))

from branch_history import F, np
from branch_model import Local, band_gls, series_board
from branch_study import estimate
import circuit_twin
from bench import STATES
from calibration import _embed
from scipy.linalg import solve_triangular
from scipy.stats import chi2
from simulate import HOLD, SIGMA, external_loads, feed, noise, resistor_fixture, wave
from touchstone_io import y_to_s

NAMES = (*STATES, "off", "series", "series_witness")
ARMS = NAMES[-3:]


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=1)
def contact_board_factory():
    source = inspect.getsource(circuit_twin.make_board)
    edits = [
        ("witness=False, bridge_half_mm=4.):", "witness=False, bridge_half_mm=4., contact_a=0., contact_b=0.):"),
        ("def switch(in_node, out_node, on):", "def switch(in_node, out_node, on, contact_delta=0.):"),
        ("contact = ron if on else", "contact = ron + contact_delta if on else"),
        ("switch(left, a, enabled)\n            switch(right, b, enabled)",
         "shift = (contact_a, contact_b, 0.)[arm]\n"
         "            switch(left, a, enabled, shift)\n            switch(right, b, enabled, shift)"),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise RuntimeError("Parent geometry source no longer matches frozen contact stamp")
        source = source.replace(old, new)
    return compile(source, inspect.getsourcefile(circuit_twin.make_board), "exec")


@lru_cache(maxsize=64)
def board(n, capacitance=.5, contact_a=0., contact_b=0., online=False):
    if contact_a == contact_b == 0.:
        return series_board(n, capacitance, online=online)
    impedance = 3.3 + 1 / (1j * 2 * np.pi * F * capacitance * 1e-12)
    namespace = vars(circuit_twin) | {"R_WITNESS": impedance}
    exec(contact_board_factory(), namespace)
    make_board = namespace["make_board"]
    return {
        state: make_board(F, n, state, circuit_twin.CORNERS["nominal"], seed=17*j,
                          jump="cap" if online else "", witness=True, contact_a=contact_a, contact_b=contact_b)
        for j, state in enumerate((*STATES, "series", "series_witness"))
    }


def circuit(design, target, frequency=F):
    n = design["ports"]
    parts = design["background"] + (design["target_add"] if target else [])
    network = circuit_twin.Circuit(frequency, n)
    extra = max(max(a, b) for a, b, *_ in parts) + 1 - n
    for _ in range(extra):
        network.node()
    s = 1j * network.w
    admittance = {
        "R": lambda r: 1/r,
        "C": lambda c: s*c*1e-12,
        "SER_RL": lambda r, l: 1/(r+s*l*1e-9),
        "SER_RC": lambda r, c: 1/(r+1/(s*c*1e-12)),
        "SER_RLC": lambda r, l, c: 1/(r+s*l*1e-9+1/(s*c*1e-12)),
        "PAR_LC": lambda l, c: 1/(s*l*1e-9)+s*c*1e-12,
    }
    for a, b, kind, *values in parts:
        y = admittance[kind](*values)
        if b == -1:
            network.ground(a, y)
        else:
            network.edge(a, b, y)
    return network.reduce(n)


def parent_path(n, dut, dwell=1):
    return ARCHIVE / f"{n}p_dut{dut}_0.5_{dwell}x_original.npz"


def port_id(n, dut, dwell=1):
    return f"pmr3c09_n{n}_dut{dut}__branch_0.5_{dwell}x_seed{5008+dut}"


def receive(online, wiring, target):
    return np.stack([wave(wiring, online[name], target) for name in NAMES])


def handoff(n, online, wiring, target):
    checks = external_loads(F, n)
    return np.stack([wave(wiring, online[HOLD[key]], target + additional)
                     for key, additional in checks.items()])


def fresh_noise(clean, seed):
    rng = np.random.default_rng(seed)
    return np.stack([noise(np.zeros_like(w), rng, 1.) for w in clean])


def witness_arrays(result, sigma):
    infos = [local.witness(roots, anchor, sigma, return_scores=True)
             for local, roots, anchor in zip(result["locals"], result["roots"], result["known"], strict=True)]
    limit = max(len(row[-1]) for row in infos)
    scores = np.full((len(infos), limit), np.nan)
    for f, info in enumerate(infos):
        scores[f, :len(info[-1])] = info[-1]
    return (np.asarray([i[0] for i in infos]), np.asarray([i[1] for i in infos]), scores)


def ab_band(result, sigma):
    selected = result["methods"]["continued_ab"]
    locals_ = [Local(local.chart, local.board[:2], local.waves[:1]) for local in result["locals"]]
    factors = [np.linalg.cholesky(local.raw_covariance(u, anc, sigma))
               for local, u, anc in zip(locals_, selected, result["known"], strict=True)]
    whiten = [solve_triangular(factor, np.eye(len(factor)), lower=True) for factor in factors]
    return band_gls(locals_, selected, whiten)


def relative(predicted, truth):
    return np.linalg.norm(predicted - truth, axis=(-2, -1)) / np.linalg.norm(truth, axis=(-2, -1))


def approved_alarm_threshold(n):
    return float(chi2.isf(.05/len(F), n*(n+1)))


def score(result, truth, bg, holdout, n, sigma, include_ab):
    methods = {k: v for k, v in result["methods"].items() if k.startswith("third_arm")}
    methods["continued_ab"] = result["methods"]["continued_ab"]
    if include_ab:
        methods["continued_ab_band_gls"], _, _ = ab_band(result, sigma)
    c_best, c_accepted, c_scores = witness_arrays(result, sigma)
    selected_c = np.nanmin(c_scores, axis=1)
    limit = c_scores.shape[1]
    roots = np.full((len(F), limit, n, n), np.nan + np.nan*1j)
    root_floors = np.full((len(F), limit), np.nan)
    for k, entries in enumerate(result["roots"]):
        roots[k, :len(entries)] = [root.u for root in entries]
        root_floors[k, :len(entries)] = [root.floor for root in entries]
    nroots = np.isfinite(roots).all(axis=(-2, -1)).sum(axis=1)
    true_index = np.nanargmin(np.linalg.norm(roots - truth[:, None], axis=(-2, -1)), axis=1)
    points = {
        "frequency_hz": F, "candidate_roots": roots, "candidate_passivity_floor": root_floors,
        "enumerated_roots": nroots, "offline_true_branch": true_index, "witness_selected_branch": c_best,
        "c_candidate_score": c_scores, "c_best_score": selected_c, "c_old_accepted_count": c_accepted,
        "c_revised_accepted_count": np.sum(c_scores <= approved_alarm_threshold(n), axis=1),
        "chart_failed": result["chart_failed"], "post_joint_fit_competition": result["gls_competitive"],
        "offline_target_q": truth, "offline_background_q": bg, "heldout_x_truth": holdout,
    }
    rows = []
    thresholds = chi2.ppf(.99, n*(n+1)), approved_alarm_threshold(n)
    for method, fitted in methods.items():
        error = 100*np.linalg.norm(fitted - truth, axis=(-2, -1)) / np.linalg.norm(truth-bg, axis=(-2, -1))
        pick = np.nanargmin(np.linalg.norm(roots - fitted[:, None], axis=(-2, -1)), axis=1)
        held = []
        for j, (name, added) in enumerate(external_loads(F, n).items()):
            prediction = []
            for k, (local, u) in enumerate(zip(result["locals"], fitted, strict=True)):
                base = tuple(block[0] for block in local.blocks)
                effective = _embed(base, u + added[k]) - _embed(base, u)
                prediction.append(local.chart.apply(effective + result["known"][k, STATES.index(HOLD[name])]))
            held.append(np.asarray(prediction))
        held = np.stack(held)
        hold_error = 100 * relative(held, holdout)
        floor = np.linalg.eigvalsh((fitted + fitted.swapaxes(-1, -2).conj())*.5)[:, 0]
        points.update({f"{method}_q": fitted, f"{method}_q_error_pct": error,
                       f"{method}_heldout_x_prediction": held, f"{method}_heldout_x_error_pct": hold_error,
                       f"{method}_branch_pick": pick, f"{method}_passivity_floor": floor})
        rows.append(dict(
            method=method, bins=len(F), q_delta_worst_pct=float(error.max()), q_delta_median_pct=float(np.median(error)),
            q_delta_worst_ghz=float(F[np.argmax(error)]/1e9), q_gt_5pct_bins=int(np.sum(error > 5)),
            x_held_worst_pct=float(hold_error.max()),
            x1_worst_pct=float(hold_error[0].max()), x2_worst_pct=float(hold_error[1].max()),
            x3_worst_pct=float(hold_error[2].max()), min_estimate_real_y=float(floor.min()),
            nonpassive_bins=int(np.sum(floor <= 0)), nonpassive_ab_fallback_bins=int(np.sum(np.all(
                np.where(np.isnan(root_floors), -np.inf, root_floors) <= 0, axis=1))),
            enumerable_multiple_bins=int(np.sum(nroots > 1)),
            false_selected_branch_bins=int(np.sum((nroots > 1) & (pick != true_index))),
            c_false_selected_branch_bins=int(np.sum((nroots > 1) & (c_best != true_index))),
            c_old_all_reject_bins=int(np.sum(selected_c > thresholds[0])),
            c_revised_all_reject_bins=int(np.sum(selected_c > thresholds[1])),
            c_old_multi_all_reject_bins=int(np.sum((nroots > 1) & (selected_c > thresholds[0]))),
            c_revised_multi_all_reject_bins=int(np.sum((nroots > 1) & (selected_c > thresholds[1]))),
            c_old_multiple_pass_bins=int(np.sum(c_accepted > 1)),
            c_revised_multiple_pass_bins=int(np.sum(points["c_revised_accepted_count"] > 1)),
            q_over5_without_revised_alarm_bins=int(np.sum((error > 5) & (selected_c <= thresholds[1]))),
            c_old_threshold=float(thresholds[0]), c_revised_threshold=float(thresholds[1]),
            c_max_score=float(selected_c.max()), chart_failed_bins=int(np.sum(result["chart_failed"])),
            post_joint_fit_competition_bins=int(np.sum(result["gls_competitive"])),
            seconds_solver=float(result["seconds_total"]), band_steps=result["steps"],
            band_stop=result["wideband_stop"],
        ))
    return rows, points


def tolerances(n, index, percent, a, b, role="tolerance"):
    identifier = f"b11_n{n}_dut{index+1}__cap{percent:+g}_a{a:+g}_b{b:+g}_1x"
    return dict(phase=role, n=n, index=index, percent=percent, a=a, b=b,
                obs=identifier, seed=5009+index)


def frozen_jobs(phase):
    jobs = []
    if phase in ("tolerance", "all"):
        conditions = list(product(DESIGN["tolerance"]["cap_error_pct"],
                                  DESIGN["tolerance"]["each_closed_contact_delta_ohm"]))
        conditions.sort(key=lambda k: (bool(k[0]) + bool(k[1][0] or k[1][1]), abs(k[0])))
        for (percent, (a, b)), n, index in product(conditions, (2, 4), range(3)):
            jobs.append(tolerances(n, index, percent, a, b))
    if phase in ("independent", "all"):
        for design in DESIGN["new_circuits"]:
            jobs.append(dict(phase="new_dut", n=design["ports"], design=design, percent=0, a=0., b=0.,
                             obs=design["id"] + "__matched_1x", seed=design["seed"]))
        for j, (n, index) in enumerate(product((2, 4), range(3))):
            args = tolerances(n, index, 0, 0., 0., role="fresh_parent_noise")
            args.update(obs=f"b11_n{n}_dut{index+1}__fresh_noise_1x", seed=111201+j)
            jobs.append(args)
            jobs.append(tolerances(n, index, 10, 0., 0., role="positive_control"))
    return jobs


def run_case(job):
    n, pct, a, b = (job[k] for k in ("n", "percent", "a", "b"))
    obs = job["obs"]
    base = OUTPUT / "cases" / obs
    start = perf_counter()
    receipt = base / "result.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["job"] != job or not (base / "raw.npz").is_file():
            raise RuntimeError(f"Invalid archived job {obs}")
        return previous
    base.mkdir(parents=True, exist_ok=True)
    wiring = feed(F, n, 2)
    design = job.get("design")
    if design is None:
        index = job["index"]
        truth, bg = (resistor_fixture(F, n, index, target) for target in (True, False))
        parent = parent_path(n, index+1)
        paired_parent = port_id(n, index+1)
    else:
        truth, bg = (circuit(design, target) for target in (True, False))
        parent = None
        paired_parent = ""
    if np.min(np.linalg.eigvalsh(truth.real)) <= 0 or np.min(np.linalg.eigvalsh(bg.real)) <= 0:
        raise AssertionError(f"Inactive or nonpassive RLC construction for {obs}")
    cap = .5*(1+pct/100)
    online = board(n, cap, a, b, online=True)
    clean = receive(online, wiring, truth)
    archived_nominal_delta = None
    if job["phase"] in ("tolerance", "positive_control"):
        with np.load(parent, allow_pickle=False) as archived:
            noise_direction = archived["receiver_noise_direction"]
            if pct == a == b == 0:
                archived_nominal_delta = float(np.max(np.abs(clean + SIGMA*noise_direction - archived["legal_raw_wave"])))
                if archived_nominal_delta > 5e-14:
                    raise RuntimeError(f"Parent raw-wave reproducibility failed for {obs}")
    else:
        noise_direction = fresh_noise(clean, job["seed"])
    raw = clean + SIGMA*noise_direction
    validation = handoff(n, online, wiring, truth)
    np.savez_compressed(base / "raw.npz", frequency_hz=F, legal_raw_wave=raw,
                        receiver_noise_direction=noise_direction, offline_clean_wave=clean,
                        offline_target_q=truth, offline_background_q=bg, offline_x_holdout=validation,
                        offline_actual_board=np.stack([online[k] for k in ARMS], axis=1))
    assumptions = ["matched"] if pct == a == b == 0 else ["matched", "stale"]
    if job["phase"] == "positive_control":
        assumptions = ["stale"]
    rows = []
    for assumption in assumptions:
        model = board(n, cap, a, b) if assumption == "matched" else board(n)
        fitted = estimate(n, model, raw, .5, SIGMA, common_covariance=True)
        result, points = score(fitted, truth, bg, validation, n, SIGMA,
                               include_ab=job["phase"] in ("new_dut", "fresh_parent_noise") or pct == a == b == 0)
        points.update(legal_characterized_board=np.stack([model[k] for k in ARMS], axis=1),
                      legal_known_anchors=fitted["known"],
                      legal_chart_a=np.stack([local.chart.a for local in fitted["locals"]]),
                      legal_chart_k=np.stack([local.chart.k for local in fitted["locals"]]),
                      legal_chart_q=np.stack([local.chart.q for local in fitted["locals"]]))
        np.savez_compressed(base / f"{assumption}.npz", **points)
        q_floor = float(np.linalg.eigvalsh(truth.real).min())
        s = y_to_s(truth)
        diagonal = np.abs(np.diagonal(truth, axis1=1, axis2=2))
        for row in result:
            row.update(phase=job["phase"], observation_id=obs, paired_parent_id=paired_parent,
                       ports=n, dut=index+1 if parent else design["id"],
                       circuit_type=design["type"] if design else "parent coupled RLC", seed=job["seed"],
                       cap_error_pct=pct, contact_a_ohm=a, contact_b_ohm=b, actual_cap_pf=cap,
                       assumed_cap_pf=cap if assumption == "matched" else .5,
                       assumed_contact_a_ohm=a if assumption == "matched" else 0.,
                       assumed_contact_b_ohm=b if assumption == "matched" else 0.,
                       model_assumption=assumption, truth_min_real_y=q_floor,
                       truth_max_singular_s=float(np.linalg.svd(s, compute_uv=False).max()),
                       truth_max_port_y_ratio=float(np.max(diagonal.max(axis=1)/diagonal.min(axis=1))),
                       archived_nominal_raw_max_abs_delta=archived_nominal_delta)
        rows.extend(result)
    payload = dict(job=job, rows=rows, seconds=perf_counter()-start)
    temporary = base / "result.json.inprogress"
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    temporary.replace(receipt)
    print(obs, [(r["model_assumption"], round(r["q_delta_worst_pct"], 2))
                for r in rows if r["method"] == "third_arm_band_gls"], flush=True)
    return payload


def summarize(jobs, name):
    outcomes = [json.loads((OUTPUT / "cases" / j["obs"] / "result.json").read_text())
                for j in jobs if (OUTPUT / "cases" / j["obs"] / "result.json").exists()]
    if not outcomes:
        return
    rows = [row for case in outcomes for row in case["rows"]]
    write_csv(EVIDENCE/f"b_{name}_objects.csv", rows)
    if name == "tolerance":
        grouped = []
        for pct, (a,b), n, model in product(DESIGN["tolerance"]["cap_error_pct"],
                                             DESIGN["tolerance"]["each_closed_contact_delta_ohm"],
                                             (2,4), ("matched", "stale")):
            actual_model = "matched" if a == b == pct == 0 else model
            cases = [r for r in rows if r["method"] == "third_arm_band_gls" and r["cap_error_pct"] == pct
                     and r["contact_a_ohm"] == a and r["contact_b_ohm"] == b and r["ports"] == n
                     and r["model_assumption"] == actual_model]
            if not cases:
                continue
            worst = max(cases, key=lambda r: r["q_delta_worst_pct"])
            grouped.append(dict(cap_error_pct=pct, contact_a_ohm=a, contact_b_ohm=b, ports=n, model_assumption=model,
                                objects=len(cases), bins=sum(c["bins"] for c in cases),
                                q_delta_worst_pct=worst["q_delta_worst_pct"], worst_dut=worst["dut"],
                                q_delta_worst_ghz=worst["q_delta_worst_ghz"],
                                x_held_worst_pct=max(c["x_held_worst_pct"] for c in cases),
                                **{key: sum(r[key] for r in cases) for key in (
                                    "q_gt_5pct_bins", "enumerable_multiple_bins", "false_selected_branch_bins",
                                    "c_false_selected_branch_bins", "c_old_all_reject_bins", "c_revised_all_reject_bins",
                                    "c_old_multi_all_reject_bins", "c_revised_multi_all_reject_bins",
                                    "c_old_multiple_pass_bins", "c_revised_multiple_pass_bins",
                                    "chart_failed_bins", "nonpassive_bins", "nonpassive_ab_fallback_bins",
                                    "q_over5_without_revised_alarm_bins")}))
        write_csv(EVIDENCE/"b_tolerance_paired.csv", grouped)
    (EVIDENCE / f"b_{name}_receipt.json").write_text(json.dumps(
        dict(complete=len(outcomes), planned=len(jobs), sum_case_wall_s=sum(c["seconds"] for c in outcomes)),
        indent=2)+"\n")


def run_persistently(job):
    """Leave other frozen jobs schedulable when one run encounters an error."""
    try:
        run_case(job)
    except Exception:
        failure = traceback.format_exc()
        (OUTPUT / "cases" / job["obs"] / "failure.txt").write_text(failure)
        print(f"{job['obs']} failed\n{failure}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("tolerance", "independent", "summary"))
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    if options.stage == "summary":
        for name in ("tolerance", "independent"):
            summarize(frozen_jobs(name), name)
        return
    start = perf_counter()
    jobs = frozen_jobs(options.stage)
    (OUTPUT/"cases").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=options.workers) as workers:
        list(workers.map(run_persistently, jobs, chunksize=1))
    summarize(jobs, options.stage)
    print(f"{options.stage} elapsed {perf_counter()-start:.2f} s ({options.workers} workers)", flush=True)
    missing = [j["obs"] for j in jobs if not (OUTPUT/"cases"/j["obs"]/"result.json").exists()]
    if missing:
        raise SystemExit(f"Incomplete frozen jobs ({len(missing)}): {missing}")


if __name__ == "__main__":
    main()
