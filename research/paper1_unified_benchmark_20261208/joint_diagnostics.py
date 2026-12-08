"""Check saved joint RF maps on the same passive held load as the fixed maps."""

from collections import defaultdict
import csv
from dataclasses import replace
import json
from statistics import median

from rf_score import archive, diagnostics, gain_max, monitor_waves, rms
from rf_observation import Chart, SIGMA, load_observation, upper
from reference_inventory import HERE, OUT

import numpy as np


POLICIES = ("immediate_joint", "fisher_joint")
NAMES = {"immediate_joint": "即时联合更新", "fisher_joint": "Fisher 约束更新"}


def diagnose(path):
    metadata = json.loads(path.read_text())
    case, regime = metadata["mother"], metadata["regime"]
    result = {"mother": case, "regime": regime, "method": metadata["calibration"],
              "physics": "TE" if case.startswith("TEWB") else "3D", "status": metadata["status"]}
    candidate = path.with_suffix(".npz")
    if not candidate.is_file():
        return [result]
    selected = [row for row in metadata["history"] if row["selected"]][-1]
    if selected["wall_s"] != metadata["paid_candidate_s"]:
        raise ValueError(f"Trace and sealed RF candidate do not agree for {path.name}")
    observation = load_observation(case, regime, "native_five")
    fitted = tuple(Chart(*row) for row in archive(candidate)["fit_chart"])
    selected_observation = replace(observation, maps=fitted)
    truth = archive(OUT/"rf/sealed"/f"{case}__{regime}.npz")
    materials = truth["effective_z_reference"]
    ranks = selected.get("fisher_resolved_complex_rank", [None]*len(fitted))
    cache = {}
    rows = []
    for k, (z, maximum, rank) in enumerate(zip(materials, selected["raw_maximum_singular_value"], ranks, strict=True)):
        row = {**result, "frequency_multiplier": float(observation.frequencies[k]),
               "fitted_sigma_max": maximum, "fisher_complex_rank": rank,
               "previous_material_schur_loss": selected.get("previous_linearization_schur_fraction_lost")}
        try:
            estimated, reference, _, actual_chart, tail = monitor_waves(selected_observation, k, truth)
            row.update(loaded_error_sigma=rms(upper(estimated-reference))/SIGMA,
                       held_sigma_max=gain_max(estimated), reference_sigma_max=gain_max(reference))
            local = diagnostics(selected_observation, k, z, actual_chart, tail, cache)
            row.update(background_impedance_schur_loss=local.get("rf_schur_trace_loss"),
                       background_max_wave_noise_factor=local.get("wave_variance_max_factor"),
                       background_rms_wave_noise_factor=local.get("wave_variance_rms_factor"))
        except np.linalg.LinAlgError as error:
            row["diagnostic_failure"] = str(error)
        rows.append(row)
    return rows


def export_report(rows, path):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["physics"], row["regime"], row["method"]][row["mother"]].append(row)
    result = [
        "# 联合更新后的射频外推",
        "",
        "联合更新使用与固定五态相同的目标读数。波外推固定为真材料，预测同一个未参与校准的无源负载。表中的误差以 40 ms 共同接收噪底为单位。",
        "",
        "联合曲率列取最后一个被选中更新的前一次材料线性化，含该步阻尼。背景局部列使用被选中射频映射和独立五态背景读数计算方差传播，对两条策略应用同一计算。它衡量背景拟合在该映射处的一阶噪声代价。Fisher 更新后的有限样本不确定性和椭球边界还要根据具体估计轨迹判断。",
        "",
        "| 物理场景 | 射频更新 | 有外推/材料数 | 新负载 RMS/σ | 新负载曾有 σmax > 1 的件数 | 联合材料曲率损失 | 背景局部阻抗曲率损失 | 背景局部原波最大噪声倍数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    columns = ("loaded_error_sigma", "previous_material_schur_loss", "background_impedance_schur_loss",
               "background_max_wave_noise_factor")

    def summary(available, key):
        per_material = [[row[key] for row in records if row.get(key) is not None] for records in available]
        medians = [median(condition) for condition in per_material if condition]
        return f"{median(medians):.3g}" if medians else "—"

    for (physics, regime, method), group in sorted(grouped.items()):
        available = [[row for row in records if "held_sigma_max" in row] for records in group.values()]
        loaded, joint_loss, local_loss, noise = [summary(available, name) for name in columns]
        over = sum(any(row["held_sigma_max"] > 1 for row in records) for records in available)
        values = [f"{physics} {regime}", NAMES[method], f"{sum(map(bool, available))}/{len(group)}",
                  loaded, str(over), joint_loss, local_loss, noise]
        result.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(result)+"\n")


def main():
    design = json.loads((OUT/"predictions/design.json").read_text())
    paths = [OUT/"predictions"/("__".join(job)+".json") for job in design["jobs"] if job[2] in POLICIES]
    rows = [row for path in paths for row in diagnose(path)]
    keys = list(dict.fromkeys(field for row in rows for field in row))
    with (OUT/"backends/joint_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    export_report(rows, HERE/"tables/JOINT_RF_DIAGNOSTICS.md")
    print(f"{len(paths)} selected joint-fit records checked on an independent load")


if __name__ == "__main__":
    main()
