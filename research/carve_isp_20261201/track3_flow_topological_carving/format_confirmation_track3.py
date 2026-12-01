"""Build the final main-report tables from the paired object CSV."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


NAMES = {
    "d_margin": "D1 测量裕量", "d_amplitude": "D2 实幅值", "hard_cie": "Hard-CIE",
    "soft_cie": "Soft-CIE", "nie": "NIE", "som": "SOM", "dbim": "DBIM",
}
QUEUES = (
    ("Fresh/fresh20", "新 20 件", ("material_nrmse", "hold_source_and_receiver")),
    ("Austria/austria", "Austria 六条件", ("material_nrmse",)),
    ("History/history96", "历史 96 件", ("material_nrmse", "hold_receiver_pair_complement")),
    ("Large/large6", "6λ", ("material_nrmse", "hold_source")),
    ("Large/large8", "8λ", ("material_nrmse", "hold_source")),
    ("Fresnel/fresnel2001", "Fresnel 2001", ("hold_source", "hold_receiver")),
    ("Fresnel/fresnel2005", "Fresnel 2005", ("hold_source", "hold_receiver")),
)
METRICS = {
    "material_nrmse": "材料全图 NRMSE", "hold_source_and_receiver": "未见交叉端口",
    "hold_source": "未见源", "hold_receiver": "未见接收", "hold_receiver_pair_complement": "半环接收补集",
}


def read(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(value, precision=3):
    return f"{float(value):.{precision}f}" if value else "—"


def table_path(name):
    return f"results/confirmation_tables/{name}"


def format_tables(path):
    abs_rows = read(path/"absolute.csv")
    pair_rows = read(path/"paired.csv")
    median = {(r["queue"],r["method"],r["metric"]):r["median_object_mean"] for r in abs_rows}
    lines = [
        "各对象先合并实际配对视图。下表为对象均值的中位数，所有列越低越好。"
        "不同电尺寸、观测来源和留出端口分别列示。所有方法、指标和停止原因见配对表。"
        f" [各臂绝对值]({table_path('absolute.csv')}) · [95% 配对区间]({table_path('paired.csv')})"
        f" · [逐观测矩阵]({table_path('paired_conditions.csv')}) · [完成分母]({table_path('coverage.csv')})",
        "",
        "| 独立面板 | 指标 | D1 | D2 | Hard-CIE | Soft-CIE | NIE | SOM | DBIM |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for queue,label,metrics in QUEUES:
        for metric in metrics:
            scores = [number(median.get((queue,arm,metric))) for arm in NAMES]
            lines.append("| "+" | ".join((label, METRICS[metric], *scores))+" |")
    lines += [
        "", "新 20 件的下表给出有方向的配对改善，正值表示 D 的误差较低。括号内为独立物体 bootstrap 的 95% 区间。",
        "", "| 精炼 | 对照 | 材料改善（95% CI） | 独立端口改善（95% CI） |",
        "|---|---|---:|---:|",
    ]
    paired = {(r["target"],r["baseline"],r["metric"]):r for r in pair_rows if r["queue"]=="Fresh/fresh20"}
    for route in ("d_margin","d_amplitude"):
        for base in tuple(NAMES)[2:]:
            cells = []
            for metric in ("material_nrmse","hold_source_and_receiver"):
                row = paired[(route,base,metric)]
                mean = number(row["improvement_mean"], 4)
                lower, upper = number(row["improvement_ci95_lower"], 4), number(row["improvement_ci95_upper"], 4)
                cells.append(f"{mean} ({lower}, {upper})")
            lines.append("| "+" | ".join((NAMES[route],NAMES[base],*cells))+" |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(format_tables(args.statistics)+"\n", encoding="utf-8")
