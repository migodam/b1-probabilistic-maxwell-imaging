"""Render the frozen solver evidence and new T4 transfers with the same gate."""
import csv
import json
from pathlib import Path
from collections import Counter
from render_atlas import save_figures
from atlas_page import render as render_atlas_page

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1] / "port_maxwell_gpu_fresnel_20261207"
EVIDENCE = PROJECT / "refine/evidence"
def read(name):
    return json.loads((EVIDENCE / (name + ".json")).read_text())

def save_csv(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

rows = []
main = []
for panel in ("operator_full_fp64", "operator_isolated_fp64", "operator_core_t4",
              "operator_pilot_t4", "support_shell_t4", "support_lossless_double_t4"):
    data = read(panel)
    records = data.get("rows", [v for v in data.values() if isinstance(v, dict) and "arm" in v])
    for r in records:
        residuals = r["residuals"]
        assert len(residuals) == r["sources"]
        passed = sum(x is not None and x <= 1e-5 for x in residuals)
        assert passed == r["qualified_sources"]
        row = dict(panel=panel, hardware="Tesla T4 15360 MiB", equation="common VIE",
                   grid=r["n"], D_lambda=r["diameter"], shape=r["shape"], eps_max=r["peak_eps"],
                   tan_delta=r["loss_tangent"], arm=r["arm"], sources=len(residuals), passed=passed,
                   worst_residual=max(residuals) if None not in residuals else "nonfinite",
                   budget=r["max_steps_per_rhs"], wall_s=r["wall_seconds"],
                   measured_fft_columns=r.get("all_fft_rhs",""), setup_s=r.get("setup_seconds",""),
                   shared_build_s=r.get("common_case_build_seconds",""),
                   all_in_s=r.get("wall_with_case_build_and_admission_seconds",""))
        rows.append(row)
        if panel=="operator_full_fp64":
            main.append(row)
    if "cross_material_recycle" in data:
        c=data["cross_material_recycle"]
        for a in c["arms"]:
            rows.append(dict(panel=panel+"_cross_material",hardware="Tesla T4 15360 MiB",equation="common VIE",
                grid=24,D_lambda=1.5,shape="double; contrast x0.97",arm="cached Green" if a["cached_green"] else "recompute Green",
                sources=c["sources"],passed=c["sources"] if a["new_worst"]<=1e-5 else "",worst_residual=a["new_worst"],
                budget=240,wall_s=a["wall_seconds"]))
for c in read("native_cbs_t4")["cases"]:
    rr=c["results"]
    rows.append(dict(panel="native_cbs_t4",hardware="Tesla T4 15360 MiB + CPU audit",equation="MacroMax 0.2.2 native",
       grid=c["n"],D_lambda=1.5,shape=c["shape"],eps_max=c["eps"],tan_delta=.05,arm="native CBS",sources=len(rr),
       passed=sum(r["native_operator_rel_residual"]<=1e-5 for r in rr),worst_residual=max(r["native_operator_rel_residual"] for r in rr),
       budget=1000,wall_s=sum(r["native_wall_seconds"] for r in rr),cpu_audit_s=sum(r["verification_wall_seconds"] for r in rr),
       common_vie_min=min(r["common_vie_rel_residual"] for r in rr),common_vie_max=max(r["common_vie_rel_residual"] for r in rr)))
shift=json.loads((PROJECT/"cpu_replay.json").read_text())
for method,r in shift["solves"].items():
    for kind in ["homogeneous","heterogeneous"]:
        residuals=r[kind+"_original_residuals"]
        rows.append(dict(panel="cpu_replay",hardware="archived CPU FP64; model unrecorded",equation="archived discrete 3D VIE",
            shape=kind,arm=method,sources=len(residuals),passed=sum(x<=1e-5 for x in residuals),worst_residual=max(residuals),
            actual_iterations=sum(r[kind+"_iterations"]),budget="restart 24; maxiter 20 cycles",wall_s="unrecorded"))

new_t4 = OUT / "new_t4"
for panel, records in (
    ("scalar_shift_t4", [json.loads(p.read_text()) for p in sorted((new_t4/"scalar_shift").glob("*.json"))]),
    ("support_large_t4", json.loads((new_t4/"support_large/aggregate.json").read_text())["rows"]
     if (new_t4/"support_large/aggregate.json").is_file() else []),
):
    for record in records:
        data = record["residuals"]
        count = sum(x is not None and x <= 1e-5 for x in data)
        if len(data) != record["sources"] or count != record["qualified_sources"]:
            raise ValueError("A new T4 receipt disagrees with its per-source residuals")
        row = dict(panel=panel,hardware=record["device"],equation="common VIE",grid=record["n"],
                   D_lambda=record["diameter"],shape=record["shape"],eps_max=record["peak_eps"],
                   tan_delta=record["loss_tangent"],arm=record["arm"],sources=len(data),passed=count,
                   worst_residual=max(data) if None not in data else "nonfinite",
                   budget=record["max_steps_per_rhs"],wall_s=record["wall_seconds"],
                   uniform_active=record.get("uniform_active",""),shift=record.get("shift",""),
                   measured_fft_columns=record.get("all_fft_rhs",sum(record["stats"].get(s,0)
                                                                       for s in ("active_rhs_mvp","fp64_rhs_mvp"))),
                   setup_s=record.get("setup_seconds",""),shared_build_s=record.get("common_case_build_seconds",
                                                                                   record.get("common_preparation_seconds","")),
                   all_in_s=record.get("wall_with_case_build_and_admission_seconds",""))
        rows.append(row)
save_csv("table1_all_arms.csv", rows)

save_figures(rows, OUT)
render_atlas_page(rows, OUT)
print(Counter(r["panel"] for r in rows))
