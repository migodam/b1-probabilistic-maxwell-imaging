"""Write a material-level calibration mechanism table from the resolved raw rows."""

import csv
from collections import defaultdict
from statistics import median

from export_tables import RF_NAME
from reference_inventory import HERE, OUT


def read(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def physical_family(case):
    if case.startswith("TEWB"):
        return "TE"
    if case.startswith("pmwb3d"):
        return "3D"
    return "TM · 350 MHz"


def group_medians(rows, source):
    by_object = defaultdict(list)
    actual = ("same_material_state_holdout_sigma", "observed_relative_delta_u_error",
              "estimated_out_of_state_sigma_max", "rf_schur_trace_loss", "wave_variance_rms_factor",
              "wave_variance_max_factor", "free_shallow_tail_schur_loss")
    for row in rows:
        case = row["case"]
        by_object[(physical_family(case),row["regime"],row["method"],case)].append(row)
    by_group = defaultdict(list)
    for key, observations in by_object.items():
        independent = {}
        for field in actual:
            values = [float(o[field]) for o in observations if o.get(field)]
            if values:
                independent[field] = max(values) if field == "estimated_out_of_state_sigma_max" else median(values)
        by_group[key[:3]].append(independent)
    result = []
    for (physics, regime, method), objects in by_group.items():
        med = {}
        for field in actual:
            values = [o[field] for o in objects if field in o]
            med[field] = sum(v>1. for v in values) if field == "estimated_out_of_state_sigma_max" else (
                median(values) if values else None)
        result.append(dict(physics=physics, regime=regime, method=method, source=source, materials=len(objects), **med))
    return result


def show(value, fmt=".3g"):
    return format(value, fmt) if value is not None else "—"


def main():
    primary = read(OUT/"rf/mechanisms.csv")
    all_rows = group_medians(primary, "Coupled calibration chart")
    source = OUT/"rf/scalar_solt_noise.csv"
    all_rows += group_medians(read(source), "Scalar SOL uncertainty or noisy empty reference")
    scalar_tm = OUT/"rf_tm/mechanisms.csv"
    if scalar_tm.is_file():
        all_rows += group_medians(read(scalar_tm), "TM RF-only board replay")
    base = HERE/"tables/RF_MECHANISMS"
    base.parent.mkdir(exist_ok=True)
    with base.with_suffix(".csv").open("w",newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    md = ["# 校准误差、无源性与局部信息", "", "除无源性栏外，每件材料先在采集频率上取中位数，再在物体间取中位数。无源性栏给出估计的新加载功率波曾出现最大奇异值大于一的独立材料数。模型波的端口、时间和噪声定义见各组来源。", "",
          "Schur 损失指实部和虚部的等精度局部方向中，消去不确定仪器后保留的信息迹所减少的比例。最大噪声倍数是原波标准差的最大放大因子。逐口标定的误差传播采用各自已付费的标量 SOL 观测。精确仪器对照在该项只计算扣除有噪空场的代价。", "",
          "| 场景 | 标定 | 误差模型 | 母材料数 | 留出加载 RMS/σ | 裸 ΔU 误差 (%) | 波奇异值 >1 | Schur 损失 | RMS 噪声倍数 | 最大噪声倍数 |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in all_rows:
        a = r["observed_relative_delta_u_error"]
        wave = r["same_material_state_holdout_sigma"]
        loss = r["rf_schur_trace_loss"]
        failure = r["estimated_out_of_state_sigma_max"] if wave is not None else None
        values = [f"{r['physics']} {r['regime']}", RF_NAME[r["method"]], r["source"], str(r["materials"]),
                  show(wave), show(None if a is None else 100*a), show(failure), show(loss),
                  show(r["wave_variance_rms_factor"]), show(r["wave_variance_max_factor"])]
        md.append("| " + " | ".join(values) + " |")
    base.with_suffix(".md").write_text("\n".join(md)+"\n")


if __name__ == "__main__":
    main()
