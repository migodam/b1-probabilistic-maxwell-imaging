"""Assemble the readable paired tables from scored arrays and timing audits."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import campaign as run


DOMAINS = ("TM Classic", "TM Strong", "TE", "3D PEC")
METHODS = {
    "dbim": "DBIM–GN/LM", "tsom": "Port–TSOM", "fft_tsom": "FFT–TSOM", "shifted": "实移位",
    "prsom": "PR–SOM", "prsom_fourier": "PR–Fourier", "dual": "Woodbury LM",
    "takagi": "Takagi 延拓", "takagi_control": "Fourier 顺序对照",
}
SUMMARY_FIELDS = ("material_l2", "inside_l2", "background_rms", "iou", "h1_sigma", "h2_sigma",
                  "fit_wall_s", "fit_cpu_s", "paid_candidate_s", "train_rms_sigma", "train_objective",
                  "linear_tail_full", "linear_tail_interior", "affine_tail_full", "affine_tail_interior",
                  "terminal_affine_tail_interior", "candidate_current_interior", "selected_rank", "reached_rank")


def group(rows, domain, method=None):
    return [row for row in rows if row["domain"] == domain and (method is None or row["method"] == method)]


def values(rows, key):
    return [row[key] for row in rows if row.get(key) is not None]


def typical(rows, key):
    a = values(rows, key)
    return median(a) if a else None


def f(value, digits=3):
    return "—" if value is None else format(value, f".{digits}g")


def paired(rows, domain, candidate, control, qualified_only=False):
    a = {row["mother"]: row for row in group(rows, domain, candidate)}
    b = {row["mother"]: row for row in group(rows, domain, control)}
    details = {}
    for metric in ("material_l2", "iou", "h1_sigma", "h2_sigma", "train_rms_sigma", "train_objective",
                   "candidate_current_interior", "affine_tail_interior", "fit_wall_s"):
        delta = [(key, a[key][metric]-b[key][metric]) for key in sorted(a.keys() & b.keys())
                 if a[key].get(metric) is not None and b[key].get(metric) is not None
                 and (not qualified_only or (a[key].get("mesh_qualified") is not False
                                            and b[key].get("mesh_qualified") is not False))]
        if delta:
            diffs = [difference for _, difference in delta]
            direction = -1 if metric != "iou" else 1
            details[metric] = {"count": len(diffs), "wins": sum(d*direction > 1e-9 for d in diffs),
                               "ties": sum(abs(d) <= 1e-9 for d in diffs),
                               "median_delta": median(diffs), "differences": dict(delta)}
    return details


def aggregates(rows):
    result = {}
    for domain in DOMAINS:
        result[domain] = {}
        for method in METHODS:
            arm = group(rows, domain, method)
            if not arm:
                continue
            result[domain][method] = {
                "arms": len(arm), "scored": len(values(arm, "material_l2")),
                "mesh_qualified": sum(a.get("mesh_qualified") is True for a in arm),
                "both_waves_pass": sum(a.get("both_waves_pass") is True for a in arm),
                "wall_limits": sum(a["stop"] == "wall limit" for a in arm),
                **{key: typical(arm, key) for key in SUMMARY_FIELDS},
            }
    return result


def read_audit(out):
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((out / "dual_audit").glob("pec_voxel_*.json"))]


def summarize(out, site):
    rows = json.loads((out / "paired_results.json").read_text(encoding="utf-8"))
    summary = aggregates(rows)
    def comparisons(domain, qualified):
        pairs = (("prsom", "dbim"), ("prsom", "tsom"), ("prsom", "fft_tsom"),
                 ("prsom", "prsom_fourier"), ("dual", "dbim"), ("takagi", "dbim"),
                 ("takagi", "dual"), ("takagi", "takagi_control"))
        return {f"{a}/{b}": paired(rows, domain, a, b, qualified_only=qualified) for a, b in pairs}
    gates = {}
    for domain, limit in (("TE", .54), ("3D PEC", .60)):
        a = group(rows, domain, "prsom")
        material = [row.get("material_l2", float("inf")) <= limit for row in a]
        current = [row.get("affine_tail_interior") is not None and row["affine_tail_interior"] < .2 for row in a]
        gates[domain] = {"material_threshold": limit, "projection_threshold": .2,
                         "material_pass": sum(material), "current_pass": sum(current),
                         "joint_pass": sum(m and j for m, j in zip(material, current, strict=True))}
    report = {
        "summary": summary, "paired": {domain: comparisons(domain, False) for domain in DOMAINS},
        "paired_mesh_qualified": {domain: comparisons(domain, True) for domain in DOMAINS},
        "prsom_gates": gates,
    }
    run.write_json(out / "cohort_summary.json", report)
    lines = ["# 四组材料的逐件配对结果", "",
             "[逐件 CSV](paired_results.csv) · [物理方法](METHODS_ZH.md) · [复现与数组](REPRODUCE_ZH.md)",
             "", "每列中位数先按独立物体统计。留出为观测复波 RMS/σ。星号表示留出细网差超过 0.25σ。",
             "", "## 全组中位数", "",
             "| 组别 | 方法 | L2 | 内部 L2 | 背景 RMS | IoU | H1/σ | H2/σ | 墙钟 s | 20 s 止 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    aggregate_cols = ("material_l2", "inside_l2", "background_rms", "iou", "h1_sigma", "h2_sigma", "fit_wall_s")
    for domain in DOMAINS:
        for method, stats in summary[domain].items():
            numbers = " | ".join(f(stats[key]) for key in aggregate_cols)
            lines.append(f"| {domain} | {METHODS[method]} | {numbers} | {stats['wall_limits']}/{stats['arms']} |")
    for domain in DOMAINS:
        lines += ["", f"## {domain}", "",
                  "| 物体 | 方法 | L2 | IoU | 电流内区仿射尾 | H1/σ | H2/σ | 墙钟 s | 候选 s |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in sorted(group(rows, domain), key=lambda row: (row["mother"], tuple(METHODS).index(row["method"]))):
            mark = "*" if row.get("mesh_qualified") is False else ""
            record = [row["mother"], METHODS[row["method"]], f(row.get("material_l2")), f(row.get("iou")),
                      f(row.get("affine_tail_interior")), f(row.get("h1_sigma"))+mark, f(row.get("h2_sigma"))+mark,
                      f(row.get("fit_wall_s")), f(row.get("paid_candidate_s"))]
            lines.append("| " + " | ".join(record) + " |")
    audit = read_audit(out)
    if audit:
        lines += ["", "## 三维每体素材料方向的定时", "",
                  "| 网格 | 自由体素 | 端口实维 | Woodbury s | 密集 Cholesky s | 严格 Jacobi CG s | 严格先验 CG s | 旧容差 CG s | Woodbury 残差 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in audit:
            timings = row["methods"]
            keys = ("woodbury", "primal_dense", "primal_cg_exact", "primal_cg_prior", "primal_cg_legacy")
            seconds = " | ".join(f(timings.get(key, {}).get("median_wall_s")) for key in keys)
            rest = f(timings["woodbury"]["max_normal_relative_residual"])
            lines.append(f"| {row['grid_side']}³ | {row['free_voxel_coordinates']} | {row['real_data_rows']} | {seconds} | {rest} |")
    lines += ["", "## 同色标原图", "",
              "![二维 TM 经典材料对比](figures/tm_classic_materials.png)", "",
              "![二维 TM 强散射材料对比](figures/tm_strong_materials.png)", "",
              "![二维 TE 材料对比](figures/te_materials.png)", ""]
    for case in run.VECTOR_CASES:
        lines += [f"![{case} 三个中心切面](figures/{case}_cuts.png)", ""]
    (site / "RESULTS_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name in ("paired_results.csv", "cohort_summary.json"):
        (site / name).write_bytes((out / name).read_bytes())
    with (site / "cohort_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ("domain", "method", "scored", "arms", "mesh_qualified", "both_waves_pass", "wall_limits",
                   *SUMMARY_FIELDS)
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for domain, arm in summary.items():
            writer.writerows({"domain": domain, "method": method, **stats} for method, stats in arm.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=run.OUT)
    parser.add_argument("--site", type=Path, default=run.HERE)
    args = parser.parse_args()
    summarize(args.out.resolve(), args.site.resolve())


if __name__ == "__main__":
    main()
