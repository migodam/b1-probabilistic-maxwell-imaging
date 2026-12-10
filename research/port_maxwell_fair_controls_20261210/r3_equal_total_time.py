"""Read-only parent replay at equal modeled total acquisition time."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

from r3_schedule import (
    ARMS, N_ANCHORS, TO_PARENT, conditions, formal_jobs, matched_park_jobs,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = HERE.parent / "port_maxwell_regime3_dispersive_closure_20261209"
PARENT_ARTIFACTS = ROOT / ".artifacts" / PREVIOUS.name
ARTIFACTS = ROOT / ".artifacts" / HERE.name / "r3_equal_total_time"
sys.path.insert(0, str(PREVIOUS))

from branch_history import F, np
from branch_followup import _margin
from branch_model import Local, anchor_covariance, band_gls
from branch_study import acquired, score, series_board, write_csv
from bench import STATES, get_ideal
from calibration import fit_chart
from scipy.linalg import solve_triangular
from scipy.stats import chi2
from simulate import SIGMA, loads_at


METHOD = {
    "historical_ab": "historical_ab", "continued_ab": "tracked_ab",
    "continued_ab_gls": "band_gls", "third_arm_local_gls": "local_gls",
    "third_arm_band_gls": "band_gls",
}
SEED_BASE = 5009


def contract(job):
    return dict(ports=job.ports, dut=job.dut, arm=job.arm, anchor_ms=str(job.anchor), series_ms=str(job.series),
                receiver_seed=SEED_BASE+job.dut-1, setup=2, target_jump="cap", added_drift=0.,
                frequency_count=len(F), frequency_first=float(F[0]), frequency_last=float(F[-1]),
                sigma_rms_at_one_ms=SIGMA, wideband_second_difference_scale=.0006, common_covariance=True)


def write_json(path, payload):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_arrays(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


class HeteroscedasticLocal(Local):
    """Same parent branch/GLS routines with separately acquired anchor noise."""

    def __init__(self, chart, board, waves, known, anchor_sigma):
        super().__init__(chart, board, waves)
        self._anchor_covariance = anchor_covariance(chart, known, anchor_sigma)

    def raw_covariance(self, u, anchor_loads, sigma, chart_cov=None):
        # Parent witness and refined routines use sigma for both blocks;
        # preserve their derivatives, substituting anchor covariance only.
        return super().raw_covariance(u, anchor_loads, sigma, chart_cov=self._anchor_covariance)


@lru_cache(maxsize=24)
def acquisition(ports, dut, parent_arm):
    """Identical hardware and coded noise arrangement as parent study."""
    return acquired(ports, dut-1, parent_arm, 0., 2, seed_base=SEED_BASE)


@lru_cache(maxsize=6)
def table_for(ports, parent_arm):
    characterized = series_board(ports, parent_arm)
    known = loads_at(characterized, np.broadcast_to(np.eye(ports), (len(F), ports, ports)))
    return known, get_ideal(known)


@lru_cache(maxsize=22)
def calibrated(ports, parent_arm, raw_anchors):
    anchors = np.frombuffer(raw_anchors, dtype=np.complex128).reshape(
        N_ANCHORS, len(F), ports, ports).transpose(1, 0, 2, 3)
    known, ideal = table_for(ports, parent_arm)
    return [fit_chart(known[i], anchors[i], ideal[i]) for i in range(len(F))]


def hedge_sigma(job):
    return SIGMA / np.sqrt(float(job.anchor)), SIGMA / np.sqrt(float(job.series))


def measured_records(job):
    parent_arm = TO_PARENT[job.arm]
    characterized, clean, direction = acquisition(job.ports, job.dut, parent_arm)
    sigma_anchor, sigma_series = hedge_sigma(job)
    count = N_ANCHORS + (2 if job.two_arm else 3)
    row_sigma = np.r_[np.repeat(sigma_anchor, N_ANCHORS), np.repeat(sigma_series, count-N_ANCHORS)]
    raw = clean[:count] + direction[:count] * row_sigma[:, None, None, None]
    return characterized, raw, clean[:count], direction[:count]


def estimate(job, characterized, raw):
    started = perf_counter()
    sigma_anchor, sigma_series = hedge_sigma(job)
    parent_arm = TO_PARENT[job.arm]
    # Build the chart only from the actual acquired anchors. A separate
    # serial A receiver read is charged and archived, but as in the parent
    # it's excluded from the chart to keep the estimator unchanged.
    charts = calibrated(job.ports, parent_arm, raw[:N_ANCHORS].tobytes())
    known, _ = table_for(job.ports, parent_arm)
    states = ("off", "series") + (() if job.two_arm else ("series_witness",))
    boards = np.stack([characterized[state] for state in states], axis=1)
    waves = raw[N_ANCHORS+1:].transpose(1, 0, 2, 3)
    bins, historical, history_warnings, roots = [], [], [], []
    witness_audit, witness_candidate_costs, local_three, whitener, gls_competing = [], [], [], [], []
    for i, ((chart, audit), modeled, observed) in enumerate(zip(charts, boards, waves, strict=True)):
        local = HeteroscedasticLocal(chart, modeled, observed, known[i], sigma_anchor)
        bins.append(local)
        h, warning, candidates = local.roots(mixed=F[i] >= 3.3e9)
        historical.append(h.u)
        history_warnings.append(warning)
        roots.append(candidates)
        if not job.two_arm:
            checks = local.witness(candidates, known[i], sigma_series, return_scores=True)
            witness_audit.append(checks[:-1])
            witness_candidate_costs.append(checks[-1])
            fit, weight, competing, _ = local.refined(candidates, known[i], sigma_series,
                                                       covariance_reference=candidates[checks[0]].u)
            local_three.append(fit)
            whitener.append(weight)
            gls_competing.append(competing)
    elapsed_local = perf_counter() - started

    # Replay the exact parent continuation penalty. Preserve the raw local
    # candidate set separately from branch exclusion conditional on the prior.
    node = [np.zeros(len(at)) for at in roots] if job.two_arm else witness_candidate_costs
    tracked, track_index, path_margin = _margin(roots, node)
    if job.two_arm:
        whitener = [
            solve_triangular(np.linalg.cholesky(local.raw_covariance(u, anchor, sigma_series)),
                             np.eye(local.size), lower=True)
            for local, u, anchor in zip(bins, tracked, known, strict=True)
        ]
        band, steps, stop = band_gls(bins, tracked, whitener)
        methods = {"historical_ab": np.stack(historical), "continued_ab": tracked, "continued_ab_gls": band}
    else:
        band, steps, stop = band_gls(bins, local_three, whitener)
        methods = {"third_arm_local_gls": np.stack(local_three), "third_arm_band_gls": band}
    return dict(
        methods=methods, roots=roots, historic_competitive=np.array(history_warnings, dtype=bool),
        chart_failed=np.array([not (audit["success"] and audit["locally_identifiable"]) for _, audit in charts]),
        track_index=track_index, known=known, locals=bins, seconds_local=elapsed_local,
        seconds_total=perf_counter()-started, steps=steps, wideband_stop=stop,
        witness_info=np.array(witness_audit), gls_competitive=np.array(gls_competing),
        witness_costs=witness_candidate_costs, path_margin=path_margin,
    )


def _relative(left, right):
    den = np.linalg.norm(right.reshape(len(right), -1), axis=1)
    return np.linalg.norm((left-right).reshape(len(right), -1), axis=1) / np.maximum(den, 1e-300)


def audit_shared(output):
    rows = []
    parity = []
    for ports in (2, 4):
        for dut in (1, 2, 3):
            tables = {arm: acquisition(ports, dut, TO_PARENT[arm]) for arm in ARMS}
            for arm, (known, clean, direction) in tables.items():
                reference_tag = "ab" if arm == "ab" else TO_PARENT[arm]
                parent_path = PARENT_ARTIFACTS / f"{ports}p_dut{dut}_{reference_tag}_1x_original.npz"
                with np.load(parent_path, allow_pickle=False) as prior:
                    raw = clean + direction*SIGMA
                    expected = prior["legal_raw_wave"]
                    if not np.array_equal(direction, prior["receiver_noise_direction"]):
                        raise ArithmeticError("the original receiver noise direction changed")
                    parity.append(dict(ports=ports, dut=dut, arm=arm, exact_parent_wave=bool(np.array_equal(raw, expected)),
                                       max_parent_wave_abs_difference=float(np.max(np.abs(raw - expected)))))
                    if np.max(np.abs(raw - expected)) > 2e-15:
                        raise ArithmeticError("the original m=1 parent wave changed")
            for arm in ARMS[1:]:
                original, native, d0 = tables["ab"]
                other, raw, d1 = tables[arm]
                if not np.array_equal(d0, d1[:len(d0)]):
                    raise ArithmeticError("common acquisitions do not have paired receiver noise")
                for k, state in enumerate((*STATES, "off", "series")):
                    board = _relative(other[state], original[state])
                    waves = _relative(raw[k], native[k])
                    rows.append(dict(ports=ports, dut=dut, arm=arm, shared_read_index=k, state=state,
                                     conditional_noise_exact=True, board_norm_relative_max=float(board.max()),
                                     board_norm_relative_median=float(np.median(board)),
                                     clean_wave_relative_max=float(waves.max()),
                                     clean_wave_relative_median=float(np.median(waves))))
    write_csv(output / "r3_shared_state_audit.csv", rows)
    write_json(output / "r3_parent_raw_parity.json", {"rows": parity,
               "source": "Parent acquired, frozen m=1 original NPZ, seed=5009 + zero-based DUT, setup=2, cap jump",
               "maximum_absolute_difference": max(row["max_parent_wave_abs_difference"] for row in parity)})


def _score_case(job, fitted):
    # Scoring is the first call to access DUT truth at the inverse boundary.
    parent_arm = TO_PARENT[job.arm]
    summaries, points, arrays = score(job.ports, job.dut-1, parent_arm, float(job.series), fitted,
                                      "original_equal_time", 2, 0.)
    gates = {}
    frequency_cutoff = float(chi2.ppf(.99, fitted["locals"][0].size))
    for row in points:
        parent_method = row["method"]
        method = METHOD[parent_method]
        i = int(round((row["frequency_ghz"]*1e9-F[0])/(F[1]-F[0])))
        row.update(case_id=job.key, method=method, arm=job.arm,
                   charged_series_actual_multiplier=float(job.series), anchor_actual_multiplier=float(job.anchor),
                   chart_competing_recomputed=bool(row["passive_root_count"] > 1),
                   prior_conditional_competitor=bool(fitted["path_margin"][i] <= frequency_cutoff),
                   witness_rejected_all_multi=bool(row["ab_competitive"] and row["witness_rejected_all"]))
        gates.setdefault(method, []).append(row)
    for row in summaries:
        method = METHOD[row["method"]]
        relevant = gates[method]
        row.update(case_id=job.key, method=method, arm=job.arm,
                   worst_delta_q_pct=row.pop("q_delta_max_pct"),
                   ab_candidate_competitive_bins=row.pop("oracle_competitive_bins"),
                   prior_conditional_competitive_bins=sum(point["prior_conditional_competitor"] for point in relevant),
                   witness_rejected_all_multi_bins=sum(point["witness_rejected_all_multi"] for point in relevant))
    return summaries, points, arrays


def solve_one(task):
    job, path = task
    start, cpu_start = perf_counter(), process_time()
    characterized, raw, clean, direction = measured_records(job)
    fitted = estimate(job, characterized, raw)
    summaries, points, arrays = _score_case(job, fitted)
    # Snapshot the branch candidates, estimated charts and raw acquisitions.
    slim = path / job.key
    point_path = slim.with_suffix(".csv")
    temp = slim.with_suffix(".tmp.csv")
    write_csv(temp, points)
    temp.replace(point_path)
    charts = fitted["locals"]
    costs = np.full(arrays["candidate_roots"].shape[:2], np.nan)
    counts = np.array([len(at) for at in fitted["roots"]])
    if not job.two_arm:
        for j, observed in enumerate(fitted["witness_costs"]):
            costs[j, :len(observed)] = observed
    arrays.update(
        legal_raw_wave=raw, receiver_noise_direction=direction, target_clean_wave_offline=clean,
        chart_a=np.stack([x.chart.a for x in charts]), chart_k=np.stack([x.chart.k for x in charts]),
        chart_q=np.stack([x.chart.q for x in charts]), passive_candidate_count=counts,
        witness_whitened_score_per_candidate=costs, historical_competitive=fitted["historic_competitive"],
        branch_path_index=fitted["track_index"], branch_prior_path_margin=fitted["path_margin"],
    )
    write_arrays(slim.with_suffix(".npz"), **arrays)
    write_json(slim.with_suffix(".json"), dict(case_id=job.key, contract=contract(job),
               elapsed_wall_seconds=perf_counter()-start, elapsed_cpu_seconds=process_time()-cpu_start,
               sigma_anchor=hedge_sigma(job)[0], sigma_series=hedge_sigma(job)[1], methods=summaries))
    return job.key, perf_counter()-start


def existing_case(path, job):
    base = path / job.key
    if not all(base.with_suffix(suffix).exists() for suffix in (".json", ".csv", ".npz")):
        return False
    receipt = json.loads(base.with_suffix(".json").read_text())
    required = {"chart_a", "chart_k", "chart_q", "candidate_roots", "legal_raw_wave",
                "receiver_noise_direction", "offline_truth", "offline_holdout_truth"}
    expected_methods = {"historical_ab", "tracked_ab", "band_gls"} if job.two_arm else {"local_gls", "band_gls"}
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as arrays:
        expected_shape = (N_ANCHORS + (2 if job.two_arm else 3), len(F), job.ports, job.ports)
        arrays_ok = (required <= set(arrays.files) and arrays["legal_raw_wave"].shape == expected_shape
                     and arrays["receiver_noise_direction"].shape == expected_shape)
    if (receipt.get("case_id") != job.key or receipt.get("contract") != contract(job) or not arrays_ok
            or {row.get("method") for row in receipt.get("methods", [])} != expected_methods):
        raise RuntimeError(f"Saved case has a different contract or incomplete arrays: {job.key}")
    return True


def run_jobs(jobs, path, workers, pause_file=None):
    path.mkdir(parents=True, exist_ok=True)
    remaining = []
    for job in jobs:
        if not existing_case(path, job):
            remaining.append(job)
    pending = iter(remaining)
    done = len(jobs)-len(remaining)
    print(f"initial {done}/{len(jobs)} cases complete", flush=True)
    if not remaining:
        return len(jobs)
    if workers == 1:
        for job in pending:
            if pause_file is not None and pause_file.exists():
                break
            key, seconds = solve_one((job, path))
            done += 1
            print(f"{done}/{len(jobs)} {key} {seconds:.2f}s", flush=True)
        return done
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running = set()

        def submit():
            if pause_file is None or not pause_file.exists():
                job = next(pending, None)
                if job is not None:
                    running.add(pool.submit(solve_one, (job, path)))

        for _ in range(workers):
            submit()
        while running:
            completed, running = wait(running, return_when=FIRST_COMPLETED)
            for future in completed:
                key, seconds = future.result()
                done += 1
                print(f"{done}/{len(jobs)} {key} {seconds:.2f}s", flush=True)
            for _ in completed:
                submit()
    return done


def method_rows(path, job):
    base = path / job.key
    data = json.loads(base.with_suffix(".json").read_text())
    return data, data["methods"]


def summarize(path, output):
    all_rows, per_dut = [], []
    for allocation, jobs in conditions():
        pack = {}
        for job in jobs:
            raw, rows = method_rows(path, job)
            if raw["contract"] != contract(job):
                raise RuntimeError(f"mixed checkpoint sources in {job.key}")
            for row in rows:
                slug = row["method"]
                row_new = allocation | row | {
                    "dut": job.dut, "sigma_anchor": raw["sigma_anchor"], "sigma_series": raw["sigma_series"],
                    "case_compute_wall_s": raw["elapsed_wall_seconds"], "case_compute_cpu_s": raw["elapsed_cpu_seconds"],
                }
                pack.setdefault(slug, []).append(row_new)
                per_dut.append(row_new)
        for method, group in pack.items():
            worst = max(group, key=lambda row: row["worst_delta_q_pct"])
            items = {
                "method": method, "dut_count": len(group),
                "sigma_anchor": worst["sigma_anchor"], "sigma_series": worst["sigma_series"],
                "worst_delta_q_pct": worst["worst_delta_q_pct"], "worst_dut": worst["dut"],
                "worst_frequency_ghz": worst["worst_ghz"],
                "median_dut_worst_delta_q_pct": float(np.median([r["worst_delta_q_pct"] for r in group])),
                "worst_held_wave_pct": max(r["max_held_wave_pct"] for r in group),
                "minimum_hermitian_y": min(r["min_hermitian_y"] for r in group),
                "mean_compute_wall_s": float(np.mean([r["case_compute_wall_s"] for r in group])),
            }
            for field in ("ab_candidate_competitive_bins", "historical_competitive_bins",
                          "retained_competitive_bins", "wrong_branch_bins", "witness_rejected_all_bins",
                          "witness_rejected_all_multi_bins", "prior_conditional_competitive_bins", "chart_failed_bins"):
                items[field] = sum(row[field] for row in group)
            for field in ("within_five_pct",):
                items["duts_"+field] = sum(row[field] for row in group)
            items["conditional_error_wrong_branch_pass"] = (
                items["duts_within_five_pct"] == 3 and items["wrong_branch_bins"] == 0)
            all_rows.append(allocation | items)
    write_csv(output / "r3_equal_total_time.csv", all_rows)
    # The joined per-DUT table retains charge duplicates for independent auditing.
    write_csv(output / "r3_equal_total_time_dut.csv", per_dut)
    return len(all_rows), len(per_dut)


def summarize_controls(path, output):
    rows = []
    for scope, ab, c in matched_park_jobs():
        ab_receipt, t = method_rows(path, ab)
        c_receipt, t_c = method_rows(path, c)
        historical = next(r for r in t if r["method"] == "historical_ab")
        band = next(r for r in t if r["method"] == "band_gls")
        c_band = next(r for r in t_c if r["method"] == "band_gls")
        rows.append(dict(scope=scope, ports=ab.ports, dut=ab.dut, topology=c.arm,
                         budget=1, switch_ms=0, ab_a_ms=float(ab.anchor), ab_serial_ms=float(ab.series),
                         c_a_ms=float(c.anchor), c_serial_ms=float(c.series),
                         ab_historical_pct=historical["worst_delta_q_pct"], ab_band_pct=band["worst_delta_q_pct"],
                         c_band_pct=c_band["worst_delta_q_pct"], ab_competitive=band["ab_candidate_competitive_bins"],
                         ab_wrong=band["wrong_branch_bins"], c_competitive=c_band["retained_competitive_bins"],
                         c_wrong=c_band["wrong_branch_bins"], c_absolute_rejected=c_band["witness_rejected_all_bins"]))
    write_csv(output / "r3_matched_park_control.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "audit", "formal", "controls", "summary"), default="plan")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=HERE / "evidence")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--pause-file", type=Path)
    args = parser.parse_args()
    plan = formal_jobs()
    if args.mode == "plan":
        print(f"{len(plan)} independent physical replay configurations, {len(list(conditions()))} report conditions")
        print({arm: sum(x.arm == arm for x in plan) for arm in ARMS})
        return
    args.output.mkdir(parents=True, exist_ok=True)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    if args.mode == "audit":
        audit_shared(args.output)
        return
    mark = args.pause_file or args.artifacts / "PAUSE"
    directory = args.artifacts / "cases"
    if args.mode == "formal":
        start = perf_counter()
        count = run_jobs(plan, directory, args.workers, mark)
        if count == len(plan):
            summary_rows, object_rows = summarize(directory, args.output)
            write_json(args.output / "r3_equal_total_time_run.json",
                       dict(completed_cases=count, summary_rows=summary_rows, object_rows=object_rows,
                            workers=args.workers, final_invocation_elapsed_s=perf_counter()-start,
                            case_csv_and_raw_dir=str(directory.relative_to(ROOT)),
                            schedule_contract="FREEZE_ZH.md, r3_schedule.py"))
        return
    if args.mode == "controls":
        jobs = [job for _, job, _ in matched_park_jobs()]
        count = run_jobs(jobs, directory, args.workers, mark)
        if count == len(jobs):
            summarize_controls(directory, args.output)
        return
    if args.mode == "summary":
        summarize(directory, args.output)


if __name__ == "__main__":
    main()
