"""Collect completed T4 solver panels and report matched-precision rankings."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


METHODS = {
    "plain": "GMRES", "bicgstab": "BiCGSTAB", "jacobi": "对角 GMRES",
    "jacobi_bicgstab": "对角 BiCGSTAB", "jacobi_long": "对角 GMRES(64)",
    "block": "Block-GMRES", "recycle": "Block-GMRES + 回收",
    "jacobi_recycle": "对角 Block-GMRES + 回收", "fourier": "Fourier–Local GMRES",
    "fourier_recycle": "Fourier–Local + 回收", "fourier_adapt": "Fourier–Local 自适应选参 + 回收",
    "passive_bulk": "被动 Fourier–Local GMRES", "passive_recycle": "被动 Fourier–Local + 回收",
    "vector_cbs": "共同离散 Vector CBS", "cie_state": "固定材料 CIE 状态迭代",
}


def case(row):
    return row["n"], row["diameter"], row["shape"], row["peak_eps"], row["loss_tangent"]


def cost(row):
    stats = row["stats"]
    bulk = stats.get("bulk_rhs_mvp", 0)
    physical = stats.get("active_rhs_mvp", 0) - bulk
    audit = stats.get("fp64_rhs_mvp", 0)
    cbs = stats.get("background_rhs", 0) + stats.get("cbs_rhs", 0)
    padded = stats.get("padded_rhs_mvp", 0) + stats.get("fp64_padded_rhs_mvp", 0) + cbs
    return {
        "physical_fp32": physical, "bulk_fp32": bulk, "original_fp64": audit, "periodic_cbs_fp32": cbs,
        "vector_fft_pairs": physical + bulk + audit + cbs, "scalar_3d_fft_count": 6 * padded,
    }


def report(panel, output):
    rows = [json.loads(path.read_text()) for path in sorted(panel.glob("n*.json"))]
    if not rows:
        raise ValueError(f"No solver receipts in {panel}")
    rows.sort(key=lambda row: (*case(row), row["arm"]))
    groups = defaultdict(list)
    tabular = []
    for row in rows:
        residuals = row["residuals"]
        if len(residuals) != row["sources"]:
            raise ValueError("Source count differs from the FP64 residual ledger")
        qualified = sum(value is not None and value <= 1e-5 for value in residuals)
        if qualified != row["qualified_sources"] or (qualified == row["sources"]) != row["same_precision"]:
            raise ValueError("Logged source qualification differs from the original residuals")
        worst = None if None in residuals else max(residuals)
        label = {field: row[field] for field in ("n", "diameter", "shape", "peak_eps", "loss_tangent", "arm")}
        record = {**label, "sources": row["sources"], "qualified": qualified, "worst_residual": worst,
                  "same_precision": row["same_precision"], "wall_seconds": row["wall_seconds"], **cost(row)}
        tabular.append(record)
        groups[case(row)].append(record)

    output.mkdir(parents=True, exist_ok=True)
    evidence = {"cases": len(groups), "rows": rows}
    for name in ("device", "common_preparation", "fp64_n24", "fp64_n32", "memory_samples"):
        path = panel / f"{name}.json"
        if path.is_file():
            evidence[name] = json.loads(path.read_text())
    (output / f"{panel.name}.json").write_text(json.dumps(evidence, allow_nan=False) + "\n")
    with (output / f"{panel.name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(tabular[0]))
        writer.writeheader()
        writer.writerows(tabular)

    print("| 网格 | 标称 D/λ | 几何 | 峰值介电常数 | 损耗角正切 | 全部源合格的方法与秒数 | 被动 Fourier–Local + 回收 |")
    print("|---|---:|---|---:|---:|---|---|")
    for (n, diameter, shape, eps, loss), group in groups.items():
        ordered = sorted(group, key=lambda row: row["wall_seconds"])
        passed = [r for r in ordered if r["same_precision"]]
        best = "、".join(f"{METHODS[r['arm']]} {r['wall_seconds']:.2f}" for r in passed) or "全部未达到"
        passive = next((r for r in group if r["arm"] == "passive_recycle"), None)
        ref = (f"{passive['qualified']}/{passive['sources']}，{passive['wall_seconds']:.2f} s，"
               f"{passive['vector_fft_pairs']:,} 列" if passive else "—")
        print(f"| {n}³ | {diameter:g} | {'双体' if shape == 'double' else '核壳'} | {eps:g} | {loss:g} | {best} | {ref} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.panel, args.output)


if __name__ == "__main__":
    main()
