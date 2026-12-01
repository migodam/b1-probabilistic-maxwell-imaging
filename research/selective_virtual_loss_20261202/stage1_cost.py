"""Summarize blind accounting, paid prefixes, and the frozen CIE current coordinates."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from run_stage1 import ARMS, METHODS, PublicCase

import numpy as np
from threadpoolctl import threadpool_limits

from baselines import _FourierCurrent


def choose(audits, cap):
    indices = np.flatnonzero(audits["audit_admissible"] & (audits["audit_cpu_s"] <= cap))
    if not len(indices):
        return -1
    return int(indices[np.argmin(audits["audit_misfit"][indices])])


def read_record(out, case, method, arm, digest):
    name = f"{case}__{method}__{arm}"
    npz, receipt = (out / f"{name}.{ext}" for ext in ("npz", "json"))
    if not npz.is_file() or not receipt.is_file():
        return None
    receipt = json.loads(receipt.read_text())
    if receipt["public_sha256"] != digest:
        raise ValueError(f"Public input digest mismatch for {name}")
    with np.load(npz, allow_pickle=False) as saved:
        keys = ("audit_admissible", "audit_cpu_s", "audit_misfit", "audit_index", "audit_slot", "audit_cache_index")
        audits = {key: saved[key] for key in keys}
        raw_idx = int(saved["raw_index"])
        idx = int(saved["selected_audit_index"])
        if choose(audits, receipt["cap_cpu_s"]) != idx:
            raise ValueError(f"Published selection is invalid for {name}")
        kinds, active, x = saved["kind"], saved["accepted"], saved["chi"]
        nonzero_steps = np.flatnonzero((kinds == "step") & active & (np.max(abs(x), axis=1) > 1e-12))
        first = int(nonzero_steps[0]) if len(nonzero_steps) else -1
        final_place = np.flatnonzero(audits["audit_slot"] == "1.00")
        all_updates = kinds == "step"
        stalls = [event for event in receipt["events"] if event["event"] == "dbim_stall"]
        solver = receipt["solver"]
        row = dict(observation_id=case, method=method, arm=arm, paid_cpu_s=receipt["actual_cpu_s"],
                   cap_cpu_s=receipt["cap_cpu_s"], wall_s=receipt["actual_wall_s"],
                   array_serialization_cpu_s=receipt["array_serialization_cpu_s"],
                   audit_count=int(np.count_nonzero(audits["audit_admissible"])),
                   audit_unique_count=int(np.count_nonzero(audits["audit_admissible"]
                                                          & (audits["audit_cache_index"] < 0))),
                   audit_cpu_s=float(audits["audit_cpu_s"][idx]),
                   audit_slot=str(audits["audit_slot"][idx]), audit_index=idx,
                   selected_trace_index=int(audits["audit_index"][idx]),
                   audit_misfit=float(audits["audit_misfit"][idx]),
                   full_audit_slot_present=bool(len(final_place)),
                   full_audit_slot_paid=bool(len(final_place) and audits["audit_admissible"][final_place[0]]),
                   unpaid_audit_slots=";".join(audits["audit_slot"][~audits["audit_admissible"]].tolist()),
                   selected_is_exact_vacuum=bool(np.all(saved["audit_chi"][idx] == 0)),
                   terminal_is_exact_vacuum=bool(np.all(x[raw_idx] == 0)),
                   terminal_step_kind=str(kinds[raw_idx]), native_objective=float(saved["objective"][raw_idx]),
                   final_dose=float(saved["dose"][raw_idx]), trace_points=receipt["trace_points"],
                   updates=int(np.count_nonzero(all_updates)),
                   accepted_updates=int(np.count_nonzero(all_updates & active)),
                   rejected_updates=int(np.count_nonzero(all_updates & ~active)),
                   dbim_rejected_trials=solver.get("rejected", 0),
                   dbim_failed_trials=solver.get("failed", 0),
                   dbim_linear_factors=solver.get("linear_factors", 0),
                   dbim_zero_projection_events=sum(event["stalled_at_kkt"] for event in stalls),
                   dbim_consecutive_rejection_events=sum(not event["stalled_at_kkt"] for event in stalls),
                   first_nonzero_accepted_step_index=first,
                   first_nonzero_accepted_step_dose=float(saved["dose"][first]) if first >= 0 else "",
                   first_nonzero_accepted_step_cpu=float(saved["cpu_s"][first]) if first >= 0 else "",
                   terminal_status=receipt["stop_reason"], **{key: sum(
                       op[key] for op in receipt["native_operators"].values()
                   ) for key in ("forward", "jacobian", "state_lu", "state_rhs", "fft_green", "fft_adjoint")},
                   audit_state_lu=receipt["original_audit"]["state_lu"],
                   audit_state_rhs=receipt["original_audit"]["state_rhs"],
                   audit_forward=receipt["original_audit"]["forward"],
                   assembly_native_seconds=sum(event.get("cpu_cost", 0) for event in receipt["events"]
                                               if event["event"] == "assembly_native"),
                   assembly_audit_seconds=sum(event.get("cpu_cost", 0) for event in receipt["events"]
                                              if event["event"] == "assembly_audit"),
                   current_space_seconds=sum(event.get("cpu_cost", 0) for event in receipt["events"]
                                             if event["event"] == "current_space"),
                   paid_audit_seconds=sum(event.get("cpu_cost", 0) for event in receipt["events"]
                                          if event["event"] == "audit"))
        state = None
        if method.startswith("cie"):
            state = (saved["profile_visible"], saved["profile_offset"])
        return row, audits, state


def audit_current_spaces(case, method_records):
    states = [info[2] for methods in method_records.values() for info in methods.values()
              if info is not None and info[2] is not None]
    if not states:
        return []
    visible, offset = states[0]
    for paired_v, paired_jd in states[1:]:
        if not (np.array_equal(visible, paired_v) and np.array_equal(offset, paired_jd)):
            raise ValueError(f"CIE current-space mismatch across arms for {case.identifier}")
    rows = []
    for corner in (5, 8, 10):
        basis = _FourierCurrent(case.n, corner, visible, False)
        columns = basis.explicit()
        null_defect = np.linalg.norm(visible.conj().T @ columns)
        effective_count = int(np.count_nonzero(np.linalg.norm(columns, axis=0) > 1e-12))
        nested = _FourierCurrent(case.n, corner, visible, True).explicit()
        shared_difference = np.max(abs(nested[:, :basis.count] - columns))
        visible_difference = np.max(abs(nested[:, basis.count:] - visible), initial=0.0)
        if shared_difference > 1e-13 or visible_difference > 1e-13:
            raise ValueError(f"Hard/Soft ambient current-space mismatch for {case.identifier}, corner {corner}")
        rows.append(dict(observation_id=case.identifier, corner=corner, rank_visible=visible.shape[1],
                         fourier_columns=basis.count, nonzero_projected_fourier_columns=effective_count,
                         visible_conjugate_projected_fourier_frobenius=null_defect,
                         hard_vs_soft_shared_columns_max_difference=shared_difference,
                         soft_added_visible_columns_max_difference=visible_difference,
                         checked_method_arms=len(states)))
    return rows


def write_csv(output, name, rows):
    if not rows:
        return
    path = output / f"{name}.csv"
    temp = output / f"{name}.tmp.csv"
    with temp.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def summarize(public_dir, runs, output, require_complete):
    costs, matches, spaces = [], [], []
    missing = []
    for path in sorted(public_dir.glob("*.npz")):
        case = PublicCase.read(path)
        sha = sha256(path.read_bytes()).hexdigest()
        records = {method: {arm: read_record(runs, case.identifier, method, arm, sha)
                            for arm in ARMS} for method in METHODS}
        spaces.extend(audit_current_spaces(case, records))
        for method, arms in records.items():
            for arm, record in arms.items():
                if record is None:
                    missing.append(f"{case.identifier}__{method}__{arm}")
                else:
                    costs.append(record[0])
            if arms["selective"] is None:
                continue
            selective_cost, selective_audits, _ = arms["selective"]
            limit = min(selective_cost["cap_cpu_s"], selective_cost["paid_cpu_s"])
            selected = choose(selective_audits, limit)
            for control in ("no_loss", "full_space", "free_complex", "multistart"):
                if arms[control] is None:
                    continue
                control_cost, control_audits, _ = arms[control]
                control_index = choose(control_audits, limit)
                matches.append(dict(observation_id=case.identifier, method=method, control=control,
                                    shared_available_cpu_s=limit,
                                    selective_audit_index=selected, control_audit_index=control_index,
                                    selective_misfit=float(selective_audits["audit_misfit"][selected]),
                                    control_misfit=float(control_audits["audit_misfit"][control_index])
                                    if control_index >= 0 else "",
                                    control_at_common_capacity=control_cost["audit_index"]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output, "stage1_cost", costs)
    write_csv(output, "stage1_realized_prefix", matches)
    write_csv(output, "stage1_cie_current_space", spaces)
    status = dict(
        completed=len(costs), missing=missing, realized_prefix_pairs=len(matches),
        no_control_candidate_at_realized_prefix=[row for row in matches if row["control_audit_index"] < 0],
        stop_reasons=dict(Counter(row["terminal_status"] for row in costs)),
        late_or_missing_final_audits=[{key: row[key] for key in (
            "observation_id", "method", "arm", "paid_cpu_s", "full_audit_slot_present", "unpaid_audit_slots",
        )} for row in costs if not row["full_audit_slot_paid"]],
        rejected_updates=sum(row["rejected_updates"] for row in costs),
        dbim_rejected_trials=sum(row["dbim_rejected_trials"] for row in costs),
        dbim_failed_trials=sum(row["dbim_failed_trials"] for row in costs),
        dbim_exact_box_kkt_events=sum(row["dbim_zero_projection_events"] for row in costs),
        dbim_consecutive_rejection_stalls=sum(row["dbim_consecutive_rejection_events"] for row in costs),
        positive_final_dose=[{key: row[key] for key in ("observation_id", "method", "arm", "final_dose")}
                             for row in costs if row["final_dose"] > 0],
        closures=len(spaces),
        max_cie_VhPF_frobenius=max((row["visible_conjugate_projected_fourier_frobenius"]
                                   for row in spaces), default=0.0),
        max_cie_hard_soft_column_difference=max((row["hard_vs_soft_shared_columns_max_difference"]
                                                for row in spaces), default=0.0),
        max_cie_soft_visible_block_difference=max((row["soft_added_visible_columns_max_difference"]
                                                  for row in spaces), default=0.0),
        totals=dict(paid_cpu_s=sum(row["paid_cpu_s"] for row in costs),
                    serialization_cpu_s=sum(row["array_serialization_cpu_s"] for row in costs)),
    )
    (output / "stage1_terminal.json").write_text(json.dumps(status, indent=2) + "\n")
    print(f"{len(costs)} runs, {len(missing)} missing, {len(matches)} realized cost prefixes")
    if require_complete and missing:
        raise RuntimeError(f"Missing online runs: {missing}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        summarize(args.public, args.runs, args.output, args.require_complete)
