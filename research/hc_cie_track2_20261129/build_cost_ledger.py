"""Aggregate unique formal work with the separately retained setup and queue attempts."""
from collections import defaultdict
import json
from pathlib import Path

from inputs_model import AUSTRIA, HERE, R13

RES = HERE/"results"
WINDOWS = set(AUSTRIA+R13)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def cpu_seconds(value):
    result=0.
    for part in value.split(":"):
        result=60*result+float(part)
    return result


def main():
    groups=defaultdict(list)
    mixed=RES/"dispatch/xinan_affinity_plan.json"
    plan=json.loads(mixed.read_text(encoding="utf-8-sig"))
    pinned={(row["case"],row["arm"],row["initial"],row["steps"]) for row in plan["performance"]}
    for folder in ("runs","archive_runs"):
        for path in sorted((RES/folder).glob("*.json")):
            data=json.loads(path.read_text())
            if data["case"] in WINDOWS:
                proper=(data["case"],data["arm"],data["initial"],data["iterations_per_stage"])
                route="XINAN_performance" if proper in pinned else "XINAN_unpinned"
            else:
                route="Mac_M4"
            groups[route].append(data)

    aggregate = {}
    for key, rows in groups.items():
        aggregate[key]={
            "trajectories":len(rows),"completed":sum(r["status"]=="completed" for r in rows),
            "CPU_s":sum(r["CPU_s"] for r in rows), "worker_wall_s_sum":sum(r["wall_s"] for r in rows),
            "FFT_2D":sum(r["FFT_2D"] for r in rows),"LU":sum(r["LU"] for r in rows),
            "forward_audits":sum(r["counts"]["physical_audits"] for r in rows),
            "maximum_original_forward_equation_residual":max(
                step["forward_solver_relative_residual"] for r in rows for step in r["trace"]),
        }

    attempts=[]
    logs = sorted(RES.glob("queue_all_*.jsonl")) + sorted((RES/"dispatch").glob("xinan_queue_*.jsonl"))
    for log in logs:
        records=read_jsonl(log)
        done=[r for r in records if r["event"]=="result"]
        error=[r for r in done if r["status"]!="completed"]
        final=next((r for r in records if r["event"]=="finished"),None)
        attempts.append({
            "log":str(log.relative_to(RES)), "event_results":len(done), "event_failed":len(error),
            "completed_CPU_s":sum(r["CPU_s"] for r in done if r["status"]=="completed"),
            "failed_CPU_s":sum(r["CPU_s"] for r in error),
            "elapsed_session_wall_s":None if final is None else final["session_wall_s"],
            "finished_event_present":final is not None,
        })
    mac_pause=json.loads((RES/"queue_distribution_pause.json").read_text())
    xinan_pause=json.loads((RES/"dispatch/xinan_affinity_pause.json").read_text(encoding="utf-8-sig"))
    out={
        "formal_and_supplementary_work_by_machine_and_affinity":aggregate,
        "attempt_logs":attempts,
        "interrupted_worker_CPU_cumulative_seconds": {
            "Mac":sum(cpu_seconds(row["accumulated_process_CPU_time"]) for row in mac_pause["children"]),
            "XINAN":sum(row["CPU"] for row in xinan_pause),
            "scope":"All CPU already used by workers in the interrupted queue, including completed trajectories; no individual attribution to the interrupted candidates."
        },
        "wall_clock_note":"Worker wall seconds are sums over jobs. Queue elapsed duration is reported separately. Some agents and other workloads were concurrent.",
        "retained_public_observations_used":16,
        "additional_TOP_observations_used":3,
    }
    (RES/"cost_ledger.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(aggregate,indent=2))


if __name__=="__main__":
    main()
