"""Check the requested experimental matrix and delivered scientific evidence."""
from __future__ import annotations

from collections import Counter
import csv
from itertools import product

from part1_io import HERE, read_json, write_json
from score_part1 import verify_seals

GROUPS={"primary":60,"austria":6,"history":120,"fresnel":22}
FACTORS=("dose_hard","dose_soft","visibility_lossless","dose_visibility_interaction")


def read_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def main():
    roster=[r for r in read_json(HERE/"ROSTER.json")["observations"] if r["group"]!="development"]
    out=HERE/"results"
    arms=verify_seals(HERE/"production",roster)
    summary=read_json(out/"SUMMARY.json")
    assert Counter(r["group"] for r in roster)==GROUPS
    assert len(arms)==8 and summary["trajectories"]==1664 and summary["observations"]==208
    assert summary["independent_objects"]==dict(primary=20,austria=1,history=96,fresnel=5)
    residual=read_json(HERE/"audit/production/SUMMARY.json")
    assert residual["observations"]==208 and residual["runs"]==1664 and not residual["subset"]
    assert residual["candidates"]==31616
    assert residual["recomputed_minima"]["full"]["runs"]==1664
    assert residual["recomputed_minima"]["four_wall"]["runs"]==832
    assert residual["recomputed_minima"]["eight_wall"]["runs"]==1664
    refined=read_json(HERE/"audit/production/REFINED_GATE_CASES.json")
    assert refined["candidates"]==residual["integrity_checks_failed"].get("replay_gate",0)
    assert all(x["corrected_fp64_state_max"]<=1e-8 and not x["retroactively_available"]
               for x in refined["states"])
    assert all(v["strict_gate_disagreement"]==0 for v in residual["recomputed_minima"].values())
    data=read_json(out/"DATA_AUDIT.json")
    assert data["exactly_preserved_Y_mask_and_port_ids"]==148 and data["historical_inverse_grid_rebuilt"]==56
    assert data["offline"]["fresh_count"]==20 and data["offline"]["fine_original_state_max"]<=1e-8
    assert not data["offline"]["exactly_duplicated_48grid_supports"]
    fresnel=read_json(out/"FRESNEL_RESTORE_AUDIT.json")
    assert fresnel["train"]==22 and fresnel["held"]==38 and fresnel["all_masks_and_ports_exact"]
    table=read_rows(out/"PAIR_STATISTICS.csv")
    groups={(r["group"],r["mode"],r["contrast_id"],r["metric"]): r for r in table}
    for sample,mode,contrast in product(GROUPS,("full","prefix_four","prefix_eight"),FACTORS):
        metric="held_source_primary" if sample=="fresnel" else "rel_l2"
        row=groups[sample,mode,contrast,metric]
        assert int(row["observations"])>0 and int(row["observations"])<=GROUPS[sample]
        if mode=="full":
            assert int(row["observations"])==GROUPS[sample]
        if sample!="austria":
            assert row["mean_CI_low"] and row["median_CI_low"]
    assert len(list((out/"heldout_predictions").glob("*.npz")))>0
    phase=read_rows(out/"PHASE_POINTS.csv")
    assert len(phase)==120
    illustrations=read_json(out/"DIAGNOSTIC_SELECTION.json")["entries"]
    directions=Counter(r["direction"] for r in illustrations)
    assert directions=={"positive":3,"negative":2}
    assert len({r["object_id"] for r in illustrations})==5
    figs=HERE/"figures"
    for name in ("dose_window","electrical_phase","recovery_basins","factorial_intervals"):
        assert all((figs/(name+ext)).stat().st_size>0 for ext in (".png",".pdf"))
    assert (figs/"fresnel_blind.pdf").stat().st_size>0
    assert len(list(figs.glob("diagnostic_*.png")))==len(illustrations)
    grad=read_json(out/"DIAGNOSTIC_STATIONARITY_RECEIPT.json")
    assert grad["rows"]>=30 and grad["original_system_max"]<=5e-8
    required=("REPORT_PART1_ZH.md","REPRODUCE_ZH.md","FIGURES_ZH.md","ASTRA_FINAL_ZH.md",
              "COST_LEDGER_ZH.md","CHAT_HANDOFF.md")
    for name in required:
        assert (HERE/name).stat().st_size>100
    result=dict(trajectories=summary["trajectories"], modalities=summary["independent_objects"],
                original_physical_candidates=residual["candidates"],
                original_source_equations=residual["candidate_sources"],
                original_replay_integrity_checks_failed=residual["integrity_checks_failed"],
                double_precision_gate_refinements=refined["candidates"],
                original_replay_substantive_candidate_ranking_change=residual["substantive_same_admission_ranking_change"],
                independent_ready=True, fresh_main_rank_matrix_views=60,
                recovered_measured_arrays=fresnel["train"]+fresnel["held"],
                verified_input_measurements_preserved=148, scored_rows=summary["row_scores"],
                published_diagnostic_count_by_sign=directions, diagnostics_original_objective_gradients=grad["rows"],
                evidence_docs=required)
    write_json(HERE/"DELIVERY_AUDIT.json",result)
    print("Completed scientific evidence inventory",result["trajectories"],result["original_physical_candidates"])


if __name__=="__main__":
    main()
