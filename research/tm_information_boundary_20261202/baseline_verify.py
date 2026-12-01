"""Verify paid candidate selection and summarize observable baseline failure mechanisms."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

from .baseline_sweep import ARMS, DEFAULT_INPUT, DEFAULT_OUTPUT, PRIMARY_SIZES, read_online
from .baseline_methods import norm2

import numpy as np


def _events(meta, name):
    return [event for event in meta["history"] if event["event"] == name]


def _first_step(events):
    return events[0]["step"] if events else None


def _verified_row(path, y, input_sha, mode):
    meta = json.loads(path.read_text())
    if meta["source_sha256"] != input_sha:
        raise ValueError(f"Input hash is wrong for {path}")
    audits = [event for event in _events(meta, "physical_audit") if event["physically_audited"]]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
        candidate_cpu = arrays["candidate_cpu"]
        candidate_data = arrays["candidate_data"]
        candidate_step = arrays["candidate_steps"]
        losses = np.array([norm2(data-y)**0.5 for data in candidate_data])
        paid = candidate_cpu <= meta["cpu_cap_s"]
        best = np.argmin(np.where(paid, losses, np.inf))
        if not np.any(paid) or not np.all(np.isfinite(losses)) or len(audits) != len(losses):
            raise ValueError(f"No paid candidate or incorrect candidate ledger for {path}")
        if np.any(np.diff(candidate_cpu) < 0) or candidate_cpu[-1] > meta["elapsed_cpu"]:
            raise ValueError(f"Audit timing is inconsistent for {path}")
        if not np.allclose(losses/np.linalg.norm(y), [e["rel_res"] for e in audits], atol=1e-13, rtol=1e-12):
            raise ValueError(f"Audit residual data disagree for {path}")
        if (
            not np.array_equal(arrays["selected_data"], candidate_data[best])
            or not np.array_equal(arrays["selected_m"], arrays["candidate_m"][best])
            or meta["selected_step"] != candidate_step[best]
        ):
            raise ValueError(f"Selected endpoint is outside the eligible minimum for {path}")
        if arrays["raw_m"].shape != (meta["side"]**2,) or arrays["raw_data"].shape != y.shape:
            raise ValueError(f"Raw endpoint shape differs from the declared contract for {path}")
        for key in ("raw_m", "selected_m", "candidate_m"):
            if np.any((arrays[key] < 0) | (arrays[key] > 3)) or not np.isfinite(arrays[key]).all():
                raise ValueError(f"Material is not finite and inside the shared box for {path}")
        y_norm = np.linalg.norm(y)
        time_results = {
            f"best_port_at_{cap:g}s": float(np.min(losses[candidate_cpu <= cap]) / y_norm)
            if np.any(candidate_cpu <= cap) else None
            for cap in (0.5, 1, 2, 4, 8, 12)
        }

    fraction = meta["radius"] / y_norm
    current = _events(meta, "current_iteration")
    audit_by_step = {record["step"]: record for record in audits}
    gap = [
        record for record in current if record["step"] in audit_by_step
        and record["auxiliary_port_rel_res"] <= fraction < audit_by_step[record["step"]]["rel_res"]
    ]
    dbim_trial = _events(meta, "dbim_trial")
    first_bad_trial = next(
        (trial for trial in dbim_trial if trial["predicted_gain"] > 0 >= trial["actual_gain"]), None,
    )
    row = {
        key: meta[key] for key in (
            "obs_id", "arm", "side", "aperture", "noise", "diameter_wavelengths", "elapsed_cpu",
            "elapsed_wall", "updates", "stop", "selected_step", "raw_rel_res", "native_rel_res",
            "selected_rel_res", "selected_radius_ratio",
        )
    }
    row.update(
        mode=mode, candidate_count=len(audits), within_cpu_count=int(np.count_nonzero(paid)),
        original_fit_first_step=_first_step([r for r in audits if r["rel_res"] <= fraction]),
        original_fit_first_step_within_cap=_first_step([
            r for r in audits if r["rel_res"] <= fraction and r["within_cpu_budget"]
        ]),
        auxiliary_fit_first_step=_first_step([r for r in current if r["auxiliary_port_rel_res"] <= fraction]),
        auxiliary_inside_original_outside_first_step=_first_step(gap),
        raw_current_state_res=current[-1]["native_state_rel_res"] if current else None,
        raw_current_visible_drift=current[-1]["determined_relative_drift"] if current else None,
        receiver_rank=next(iter(_events(meta, "receiver_spectrum")), {}).get("rank"),
        dbim_original_trial_count=len(dbim_trial),
        dbim_accepted_count=sum(r["accepted"] for r in dbim_trial),
        dbim_first_prediction_disagreed_step=first_bad_trial["step"] if first_bad_trial else None,
        dbim_first_prediction_disagreed_alpha=first_bad_trial["alpha"] if first_bad_trial else None,
        least_original_linear_res=float(min(event["linear_error"] for event in audits)),
        worst_original_linear_res=float(max(event["linear_error"] for event in audits)),
        **time_results,
    )
    return row


def verify(input_dir, output_dir):
    rows = []
    primary = []
    for source in sorted(input_dir.glob("*.npz")):
        case_id = source.stem
        if case_id.split("__")[1] not in PRIMARY_SIZES:
            continue
        primary.append(case_id)
        with np.load(source, allow_pickle=False) as arrays:
            y = arrays["Y"]
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        for mode in ("main", "corrected"):
            for arm in ARMS:
                path = output_dir / mode / case_id / f"{arm}.json"
                if path.is_file() and path.with_suffix(".npz").is_file():
                    rows.append(_verified_row(path, y, source_hash, mode))
    return primary, rows


def replay_stops(rows, input_dir, output_dir):
    fields = []
    for row in rows:
        if row["stop"] != "linear_no_descent":
            continue
        cpu, wall = process_time(), perf_counter()
        op, y, _ = read_online(input_dir / f'{row["obs_id"]}.npz')
        path = output_dir / row["mode"] / row["obs_id"] / f'{row["arm"]}.npz'
        with np.load(path, allow_pickle=False) as arr:
            m, old_data = arr["raw_m"], arr["raw_data"]
        state = op.state(m)
        if not np.allclose(state.data, old_data, atol=1e-13, rtol=1e-11):
            raise ValueError(f"Original-frequency endpoint failed independent re-solve for {path}")
        y2 = norm2(y)
        residual = state.data-y
        base = norm2(residual) / y2
        gradient = op.jtp(state, residual) / y2
        projected = m - np.clip(m-gradient, *op.bounds)
        gains = {}
        for factor in (1, 16, 128):
            trial = np.clip(m-factor*projected, *op.bounds)
            data = op.forward(trial)
            gains[f"normalized_sse_gain_at_{factor}"] = base - norm2(data-y) / y2
        fields.append(dict(
            obs_id=row["obs_id"], arm=row["arm"], mode=row["mode"], originals=row["updates"],
            raw_rel_res=base**0.5, gradient_abs_max=float(np.max(abs(gradient))),
            projected_gradient_l2=norm2(projected)**0.5,
            projected_gradient_abs_max=float(np.max(abs(projected))),
            lower_active_fraction=float(np.mean(m == op.bounds[0])),
            upper_active_fraction=float(np.mean(m == op.bounds[1])),
            state_linear_error=state.linear_error, **gains,
            replay_wall_s=perf_counter()-wall, replay_cpu_s=process_time()-cpu,
        ))
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--require-main", action="store_true")
    parser.add_argument("--require-corrected", action="store_true")
    parser.add_argument("--replay-stops", action="store_true")
    args = parser.parse_args()
    primary, rows = verify(args.input, args.results)
    if not rows:
        raise ValueError("No sealed baseline rows")
    arms = Counter((row["mode"], row["arm"]) for row in rows)
    if args.require_main and (len(primary) != 144 or any(arms["main", arm] != 144 for arm in ARMS)):
        raise ValueError(f"Incomplete main coverage: {len(primary)} sources, {dict(arms)}")
    if args.require_corrected and any(arms["corrected", arm] != 32 for arm in ARMS):
        raise ValueError(f"Incomplete corrected coverage: {dict(arms)}")
    with (args.results / "baseline_diagnostics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stops = replay_stops(rows, args.input, args.results) if args.replay_stops else []
    if stops:
        with (args.results / "baseline_stationarity.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(stops[0]))
            writer.writeheader()
            writer.writerows(stops)
    summary = {
        "n_primary_observations": len(primary),
        "n_verified_endpoints": len(rows),
        "n_replayed_stops": len(stops),
        "stop_verification_cpu_s": sum(row["replay_cpu_s"] for row in stops),
        "total_online_cpu_s": sum(row["elapsed_cpu"] for row in rows),
        "coverage": {f"{mode}/{arm}": count for (mode, arm), count in arms.items()},
        "stop_reasons": dict(Counter(row["stop"] for row in rows)),
    }
    (args.results / "baseline_verification.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
    )
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
