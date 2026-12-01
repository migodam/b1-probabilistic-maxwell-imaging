"""Publishable solver tables, verified original residuals, and measured amortization."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_engine import METHODS, PEAKS, VIEWS, WIDTHS


NAMES = dict(zip(METHODS, ("九点／支撑", "九点／全格", "五点 CSLP", "周期 FFT",
                           "FFT–BiCGSTAB", "稠密 LU"), strict=True))
LEGEND = dict(zip(METHODS, ("9-point, support", "9-point, full", "5-point CSLP",
                            "Periodic FFT", "FFT–BiCGSTAB", "Dense LU"), strict=True))
MIB = 1024**2


def stat(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return median(values) if values else None


def format_value(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def pair_fields(pair):
    result = {"pair_wall_seconds": pair["wall_seconds"], "pair_cpu_seconds": pair["cpu_seconds"],
              "pair_qualified": pair["qualified"], "pair_deadline_exceeded": pair["deadline_exceeded"]}
    for orientation in ("forward", "adjoint"):
        arm = pair[orientation]
        result.update({orientation+"_"+key: val for key, val in (
            ("worst_relative_residual", arm["max_relative_residual"]),
            ("wall_seconds", arm["cost"]["wall_seconds"]),
            ("gpu_stream_seconds", arm["cost"]["cuda_stream_elapsed_seconds"]),
            ("worst_steps", max(arm["iterations"])),
            ("qualified_rhs", arm["qualified_rhs"]),
            ("total_rhs", len(arm["relative_residuals"])),
            ("fft_rhs", arm["cost"]["counts"].get("Green_FFT_2D_transforms", 0)),
            ("ifft_rhs", arm["cost"]["counts"].get("Green_IFFT_2D_transforms", 0)),
            ("krylov_rows", arm["cost"]["krylov_grid_rows"]),
            ("torch_peak_reserved_bytes", arm["cost"]["memory_end"].get("torch_peak_reserved_bytes")),
        )})
        if arm["converged"]:
            assert all(v is not None and 0 <= v <= 1e-8 for v in arm["relative_residuals"])
            assert all(arm["source_converged"])
        assert arm["cost"]["rtol"] == 1e-8
    if result["pair_qualified"]:
        assert result["forward_qualified_rhs"] == result["forward_total_rhs"]
        assert result["adjoint_qualified_rhs"] == result["adjoint_total_rhs"]
    return result


def base_fields(row):
    obs, setup = row["observation"], row.get("setup") or {}
    peak = row.get("device_peak") or {}
    return dict(id=obs["id"], cohort=obs["cohort"], index=obs["index"], scale=obs["scale"], side=obs["side"],
                material_family=obs["family"], peak=obs["peak_label"], sampled_peak=obs["sampled_peak"],
                support_cells=obs["support_cells"], full_to_support_rows=obs["full_to_support_rows"],
                tx=obs["tx_count"], rx=obs["rx_count"], method=row["method"], status=row["status"],
                backend=setup.get("backend"), hardware=row["hardware"].get("gpu", row["hardware"]["device"]),
                setup_wall_seconds=setup.get("wall_seconds"),
                factor_wall_seconds=setup.get("numerical_factor_wall_seconds"),
                factor_count=setup.get("counts", {}).get("LU", 0),
                symbolic_wall_seconds=setup.get("symbolic_analysis_wall_seconds"),
                factor_nnz=setup.get("factor_nonzeros"),
                dense_estimated_peak_bytes=setup.get("dense_estimated_peak_bytes"),
                dense_available_budget_bytes=setup.get("dense_budget_bytes"),
                dense_one_matrix_bytes=setup.get("dense_one_matrix_bytes"),
                cudss_peak_estimate_bytes=setup.get("cudss_memory_estimates_bytes", {}).get("peak_device"),
                sampled_gpu_peak_bytes=peak.get("device_global_sampled_peak_bytes"),
                sampled_gpu_idle_bytes=peak.get("device_global_before_bytes"),
                gpu_samples=peak.get("samples"), measured_wall_seconds=row["measured_wall_seconds"],
                cold_total_wall_seconds=row.get("cold_total_wall_seconds"),
                cold_total_cpu_seconds=row.get("cold_total_cpu_seconds"),
                utc_start=row.get("utc_start"), utc_end=row.get("utc_end"), remote_pid=row.get("remote_pid"),
                failure_reason=row.get("error"))


def guarded_rows(rows):
    bench, scaling = [], []
    for row in rows:
        base = base_fields(row)
        if row["status"] == "qualified" and row["method"].startswith("helmholtz"):
            assert base["factor_count"] == 1
        if row["panel"] == "benchmark":
            if row.get("cold"):
                base.update(pair_fields(row["cold"]))
                assert base["pair_qualified"] == row["qualified"]
            warm = [pair_fields(p) for p in row.get("warm", ()) if p["qualified"]]
            base["warm_wall_seconds"] = stat(p["pair_wall_seconds"] for p in warm)
            base["warm_cpu_seconds"] = stat(p["pair_cpu_seconds"] for p in warm)
            base["warm_qualified_repeat_count"] = len(warm)
            base["cold_qualified"] = row["qualified"]
            bench.append(base)
        else:
            pairs = row.get("scaling")
            if not pairs:
                scaling.extend(dict(base, tx=tx, pair_qualified=False) for tx in WIDTHS)
                continue
            for pair in pairs:
                scaling.append(dict(base, **({"tx": pair["tx_count"],
                                "cold_if_setup_at_width_seconds":
                                    pair["total_if_factor_built_for_width_once_wall_seconds"]} |
                                pair_fields(pair))))
    return bench, scaling


def write_csv(path, rows):
    columns = tuple(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)


def group_key(row):
    return (row["scale"], row["side"],
            "主组" if row["cohort"] == "main" else f"χ={row['peak']:g}", row["method"])


def pair_speed(rows, chosen, baseline, field="cold_total_wall_seconds"):
    by_case = defaultdict(dict)
    for r in rows:
        if r["cold_qualified"] and r.get(field) and r["method"] in (chosen, baseline):
            by_case[r["id"]][r["method"]] = r
    pairs = [v for v in by_case.values() if len(v) == 2]
    if not pairs:
        return dict(n=0, median_speedup=None, bootstrap_95=None)
    speeds = np.asarray([v[baseline][field]/v[chosen][field] for v in pairs])
    rng = np.random.default_rng(2026120106)
    samples = np.median(speeds[rng.integers(0, len(speeds), size=(5000, len(speeds)))], 1)
    return dict(n=len(pairs), median_speedup=float(np.median(speeds)),
                bootstrap_95=np.quantile(samples, [.025, .975]).tolist(),
                wins=int((speeds > 1).sum()), loss=int((speeds < 1).sum()))


def memory_mib(rows):
    return stat(r["dense_estimated_peak_bytes"]/MIB for r in rows
                if r["method"] == "dense_lu" and r["status"] == "unavailable"
                and r["dense_estimated_peak_bytes"])


def tables(bench, scaling, out):
    lines = ["## 全波求解器", "",
             "以下中位用时只统计逐源正向与伴随均通过原无损残差的运行。"
             "冷列包括公共原始算子装配、因子建立、全部数据搬运以及原方程审计。"
             "热列保留同一数值因子，各源解从零开始。NVML 是整卡采样峰值，"
             "以固定间隔记录。步数列先按源取最大再按材料取中位数。"
             "稠密臂的越限值按存储清单实算。", "",
             "|L/λ|网格|材料组|算法|原方程合格|冷／热秒|数值因子秒|源最大步数的中位 F／H|显存峰 MiB|",
             "|---:|---:|---|---|---:|---:|---:|---:|---:|"]
    grouped = defaultdict(list)
    for row in bench:
        if row["cohort"] in ("main", "contrast"):
            grouped[group_key(row)].append(row)
    for scale, side in VIEWS:
        for label in ("主组", *(f"χ={p}" for p in PEAKS)):
            for method in METHODS:
                rows = grouped.get((scale, side, label, method), ())
                if not rows:
                    continue
                valid = [r for r in rows if r["cold_qualified"]]
                summary = [stat(r.get(field) for r in valid) for field in
                           ("cold_total_wall_seconds", "warm_wall_seconds", "factor_wall_seconds",
                            "forward_worst_steps", "adjoint_worst_steps", "sampled_gpu_peak_bytes")]
                peak = None if summary[-1] is None else summary[-1]/MIB
                cold, warm, factor, fstep, hstep = (format_value(v, 0 if i > 2 else 3)
                                                  for i, v in enumerate(summary[:-1]))
                lines.append(f"|{scale}|{side}²|{label}|{NAMES[method]}|{len(valid)}/{len(rows)}|"
                             f"{cold}／{warm}|{factor}|{fstep}／{hstep}|{format_value(peak, 1)}|")
    lines.extend(["", "## 同材料配对加速与压力边界", "",
                  "每个速度倍数的括号内为共同通过原方程的材料数。"
                  "热配对要求两臂的重复求解也各自合格。", "",
                  "|L/λ|网格|材料组|支撑／全格九点 冷|支撑／全格九点 热|支撑九点／五点 冷|"
                  "支撑维数压缩中位|稠密越限预估峰 MiB|",
                  "|---:|---:|---|---:|---:|---:|---:|---:|"])
    summary = {}
    for scale, side in VIEWS:
        view = [r for r in bench if (r["scale"], r["side"]) == (scale, side)
                and r["cohort"] in ("main", "contrast")]
        if not view:
            continue
        key = f"{scale}:{side}"
        group_summary = {}
        for label in ("主组", *(f"χ={p}" for p in PEAKS)):
            rows = [r for r in view if group_key(r)[2] == label]
            if not rows:
                continue
            support = [r for r in rows if r["method"] == METHODS[0]]
            ratio = stat(r["full_to_support_rows"] for r in support)
            memory = memory_mib(rows)
            speeds = [pair_speed(rows, METHODS[0], baseline, field) for baseline, field in
                      ((METHODS[1], "cold_total_wall_seconds"), (METHODS[1], "warm_wall_seconds"),
                       (METHODS[2], "cold_total_wall_seconds"))]
            status = {method: dict(Counter(r["status"] for r in rows if r["method"] == method))
                      for method in METHODS}
            residual = {
                method: {orientation: max((r.get(f"{orientation}_worst_relative_residual")
                                            for r in rows if r["method"] == method and r["cold_qualified"]
                                            and r.get(f"{orientation}_worst_relative_residual") is not None),
                                           default=None)
                         for orientation in ("forward", "adjoint")}
                for method in METHODS
            }
            group_summary[label] = dict(kinetic=speeds[0], warm_vs_full9=speeds[1],
                                        cold_vs_full5=speeds[2], full_to_support_rows=ratio,
                                        dense_unavailable_mib=memory, status=status,
                                        worst_qualified_residual=residual)
            cells = ["—" if not p["n"] else f"{p['median_speedup']:.2f}× ({p['n']})" for p in speeds]
            lines.append(f"|{scale}|{side}²|{label}|" + "|".join(cells)
                         + f"|{format_value(ratio, 2)}|{format_value(memory, 1)}|")
        summary[key] = dict(group_summary.get("主组", {}), groups=group_summary)
    if scaling:
        lines.extend(["", "缩放图每格固定主材料 0000。六个横轴值分别实算一组前向和一组伴随，"
                      "相同稀疏因子在所有宽度之间复用。每个宽度的冷曲线为实测该宽度的求解时长"
                      "加实际建因子与公共准备时长。未过原残差的点留在逐宽账本中。"
                      " [96²–192² 摊销曲线](figures/solver_amortization.pdf)"])
    (out/"SOLVER_TABLES_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return summary


def figure(scaling, output):
    vals = tuple(view for view in VIEWS if any((r["scale"], r["side"]) == view for r in scaling))
    if not vals:
        return
    fig, axes = plt.subplots(2, len(vals), sharex=True, squeeze=False, figsize=(2.9*len(vals), 5.0),
                             layout="constrained")
    for col, (scale, side) in enumerate(vals):
        for method in METHODS:
            rows = [r for r in scaling if r["method"] == method and (r["scale"], r["side"]) == (scale, side)]
            rows.sort(key=lambda r: r["tx"])
            if not rows:
                continue
            widths = [r["tx"] for r in rows]
            y = [r.get("pair_wall_seconds", np.nan) if r["pair_qualified"] else np.nan for r in rows]
            amortized = [(r.get("cold_if_setup_at_width_seconds", np.nan))/(2*r["tx"])
                         if r["pair_qualified"] else np.nan for r in rows]
            axes[0, col].plot(widths, y, "o-", ms=3, lw=1.2, label=LEGEND[method])
            axes[1, col].plot(widths, amortized, "o-", ms=3, lw=1.2)
        axes[0, col].set_title(f"{scale}λ  {side}²")
        axes[1, col].set_xlabel("Each of forward and adjoint RHS")
        for ax in axes[:, col]:
            ax.set_xticks(WIDTHS, [str(n) for n in WIDTHS], fontsize=7)
            ax.grid(alpha=.22)
    axes[0, 0].set_ylabel("Warm pair (s)")
    axes[1, 0].set_ylabel("Cold cost per RHS (s)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    output.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(output/("solver_amortization"+suffix), dpi=240)
    plt.close(fig)


def validate_matrix(rows):
    expected = {(grid, cohort, index, peak, method) for grid, method in product(VIEWS, METHODS)
                for cohort, index, peak in ([("main", i, None) for i in range(12)]
                                            + [("contrast", i, p) for i, p in product(range(4), PEAKS)]
                                            + [("scaling", 0, None)])}
    matrix = set()
    for r in rows:
        obs = r["observation"]
        if obs["cohort"] == "development":
            continue
        group = "scaling" if r["panel"] == "scaling" else obs["cohort"]
        key = ((obs["scale"], obs["side"]), group, obs["index"],
               obs["peak_label"] if group == "contrast" else None, r["method"])
        if key in matrix:
            raise ValueError(f"Duplicate solver receipt: {key}")
        matrix.add(key)
    return len(expected & matrix), len(expected), sorted(expected-matrix, key=repr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.solver.rglob("*.json"))
            if "contended" not in p.relative_to(args.solver).parts]
    count, target, missing = validate_matrix(rows)
    if missing and not args.allow_partial:
        raise ValueError(f"Solver panel is incomplete, {count}/{target}; first missing {missing[0]}")
    bench, scaling = guarded_rows(rows)
    write_csv(args.out/"solver_results.csv", bench)
    write_csv(args.out/"scaling_results.csv", scaling)
    figure(scaling, args.out/"figures")
    summary = dict(solver_factor_records=count, planned_factor_records=target, missing=missing,
                   views=tables(bench, scaling, args.out))
    (args.out/"SOLVER_SUMMARY.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(count, target)


if __name__ == "__main__":
    main()
