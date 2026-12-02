"""Aggregate recorded compute without adding nested work twice."""
import csv
import json
from collections import Counter
from pathlib import Path
import platform

HERE = Path(__file__).resolve().parent
GATE=HERE/"gate1"
SP=HERE/"spectrum"


def load(path):
    return json.loads(path.read_text())


def sum_times(rows, wall="wall_s", cpu="cpu_s"):
    timed = [row for row in rows if row is not None and row.get(wall) is not None and row.get(cpu) is not None]
    return dict(complete_count=len(timed), unrecorded_count=len(rows)-len(timed),
                sum_wall_s=sum(float(row[wall]) for row in timed),
                sum_cpu_s=sum(float(row[cpu]) for row in timed))


def main():
    rows=[load(p) for p in sorted((GATE/"runs").glob("*/*.json"))]
    arms={}
    for arm in sorted({x["arm"] for x in rows}):
        records=[x for x in rows if x["arm"]==arm]
        arms[arm]=sum_times(records,"elapsed_wall_s","elapsed_cpu_s") | {
            "stops":dict(Counter(q["stop"] for q in records)),
            "audited_candidates":sum(q["paid_candidates"] for q in records),
            "maximum_accepted_wall_over_budget":max(q["selected_wall_s"]/q["budget_s"] for q in records),
            "algorithm_counts":{k:sum(int(q["counts"].get(k,0)) for q in records)
                                for k in {k for q in records for k in q["counts"]}}}
    preflights={p.stem:{k:v for k,v in load(p).items() if k!="rows"}
                for p in sorted(GATE.glob("upper*.json"))}
    basins={s:sum_times(list(csv.DictReader((HERE/"basin"/s/"metrics.csv").open())), "wall", "cpu")
            for s in ("slab","cylinder")}
    exact=list(csv.DictReader((SP/"EXACT_SPECTRA.csv").open()))
    bounded=[load(p) for p in sorted((SP/"bounded").glob("*.json"))]
    bounded=[q for q in bounded if "wall_s" in q and "cpu_s" in q]
    setups=[load(p)["cost"] for p in sorted((SP/"results").glob("*shift_setup.json"))]
    forwards=[q for path in sorted((SP/"results").glob("*forward.json")) for q in load(path).values()]
    forward_components={k:sum_times([q[k] for q in forwards if k in q])
                        for k in ("reference_cost","KM","Anderson")}
    scoring=load(GATE/"scoring"/"summary.json")
    neon=[]
    for p in sorted(HERE.glob("neon-*/receipt.json")):
        q=load(p)
        neon.append(dict(round=p.parent.name,status=q["result_status"],wall_s=q["wall_seconds"],
                         tools=q["recorded_tool_step_events"],
                         partial_stdout="print timeout" in (p.parent/"stderr.log").read_text()))
    ledger=dict(study="operator_fixedpoint_isp_20261202",date="2026-12-02",
                machine=dict(platform=platform.platform(),arch=platform.machine(),threads_per_job=1,
                             clock="OS perf_counter and process_time; sums of jobs, not campaign elapsed"),
                online_gate1=sum_times(rows,"elapsed_wall_s","elapsed_cpu_s") | {
                     "cases":len({q["id"] for q in rows}),"arms":arms,
                     "parts":{s.name: len(list(s.glob("*.json"))) for s in sorted((GATE/"runs").iterdir())}},
                independent_gate1_scoring={k:scoring[k] for k in ("wall_s","cpu_s","coverage","paid_audit")},
                separate_astra_physical_replay=load(GATE/"astra_independent_replay.json"),
                gate1_input_preparation={k:v for k,v in load(GATE/"data/manifest.json").items() if k!="cases"},
                upper_preflights=preflights,
                algebra_checks=dict(masked_projectors=load(GATE/"projector_checks.json"),
                                    fixed_background=load(GATE/"background_checks.json")),
                gate0=dict(basin_paid_prefixes=basins,spectrum_exact=sum_times(exact),
                           spectrum_bounded=sum_times(bounded),fixed_shift_setup=sum_times(setups),
                           forward_components=forward_components),
                neon_cli=neon,
                accounting_limits=[
                    "Historical fit and archive acquisition are references, not jobs billed in this study.",
                    "Per-job wall times are summed. Other computations may have overlapped on different cores.",
                    "Output serialization, library startup for some scripts, small preparation and replay diagnostics are not fully timed.",
                    "Some setup data is already inside spectrum job counts. No aggregate total adds these nested scopes.",
                    "Tool/provider fees and electricity were not measured."])
    (HERE/"COST_LEDGER.json").write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+"\n")
    print(ledger["online_gate1"]["sum_wall_s"],ledger["online_gate1"]["sum_cpu_s"],arms.keys())


if __name__=="__main__":
    main()
