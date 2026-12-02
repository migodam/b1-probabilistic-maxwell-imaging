"""Read sealed BIE counters and stage selections without opening ground truth."""
import argparse
from collections import Counter
import json
from pathlib import Path


def classify(stage):
    if stage == "vacuum":
        return "vacuum"
    if stage.startswith("initial"):
        return "initialization"
    if stage.startswith("refine"):
        return "remesh"
    if stage == "topology":
        return "topology"
    return "shape_gn"


def inspect(path, case):
    receipt = json.loads(path.read_text())
    budget = receipt["wall_budget_s"]
    events = receipt["events"]
    audits = [event for event in events if event["kind"] == "physical_audit"]
    eligible = [event for event in audits if event["eligible"]]
    topological = [event for event in eligible if event["stage"] == "topology"]
    winner = min(eligible, key=lambda record: (record["objective"], record["serial"]))
    selections = [event for event in eligible if event["selected"]]
    algebra = {pol: max((a["algebra_relative_residual"][pol] or 0.) for a in eligible)
               for pol in receipt["polarizations"]}
    stage_rows = {}
    for event in audits:
        stage = classify(event["stage"])
        if stage not in stage_rows:
            stage_rows[stage] = dict(eligible=0, paid_overrun=0, selected_updates=0,
                                     audit_wall_s=0., best_objective=None)
        row = stage_rows[stage]
        row["audit_wall_s"] += event["wall_end_s"]-event["wall_start_s"]
        if event["eligible"]:
            row["eligible"] += 1
            row["selected_updates"] += int(event["selected"])
            row["best_objective"] = (
                min(row["best_objective"], event["objective"])
                if row["best_objective"] is not None else event["objective"])
        else:
            row["paid_overrun"] += 1
    details = [dict(serial=e["serial"], stage=e["stage"], topology_event=e.get("event"),
                    seconds=e["audit_completed_wall_s"], interfaces=e["interfaces"],
                    parent=e["parent"], objective=e["objective"],
                    residual=e["relative_noisy_train"]) for e in selections]
    return dict(
        id=case, stop=receipt["stop"], budget=budget, wall=receipt["wall_actual_s"],
        cpu=receipt["cpu_actual_s"], eligible=len(eligible),
        overrun=len(audits)-len(eligible), stages=stage_rows, update_order=details,
        max_algebra_residual=algebra,
        selected_candidate=winner["serial"], selected_stage=winner["stage"],
        selected_objective=winner["objective"], selected_wall=winner["audit_completed_wall_s"],
        selected_interfaces=winner["interfaces"],
        selected_noisy_train=winner["relative_noisy_train"],
        topology_audits=Counter(e.get("event") for e in topological),
        topology_temporary_improvements=Counter(e["event"] for e in topological if e["selected"]),
        topology_proposal_modes=Counter(mode for event in events if event["kind"] == "topological_score"
                                       for mode in event.get("methods", {}).values()),
        early_failed_audits=[dict(stage=e["stage"], reason=e["reason"], partial_pols=e["audited_pols"])
                             for e in events if e["kind"] == "audit_failed"],
        selection_checked=(winner["serial"] == receipt["selected_audit"]
                           and all(e["audit_completed_wall_s"] <= budget for e in eligible)),
        prefixes=receipt["prefixes"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = [inspect(args.input/id/"bie_dual"/"trace.json", id) for id in args.cases]
    args.output.write_text(json.dumps(cases, indent=2)+"\n")


if __name__ == "__main__":
    main()
