"""Write the Chinese audit summary from independent machine-readable evidence."""
from collections import defaultdict
from pathlib import Path
import json

from gates import metric, rows


HERE = Path(__file__).resolve().parent


def table(headers, data):
    return "\n".join(("| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in data)))


def main():
    payload = json.loads((HERE / "independent_gates.json").read_text())
    if not payload["official_replay_complete"]:
        raise RuntimeError("the nine-arm paired replay is incomplete")
    source = json.loads((HERE / "independent_audit.json").read_text())
    quad = json.loads((HERE / "fine_quadrature_audit.json").read_text())
    directional = json.loads((HERE / "directional_audit.json").read_text())
    timing = json.loads((HERE / "timing_audit.json").read_text())
    passivity = json.loads((HERE / "passivity_sensitivity.json").read_text())
    ranks = json.loads((HERE / "independent_rank.json").read_text())
    decomposition = json.loads((HERE / "local_decomposition.json").read_text())["cases"]
    nuisance_share = [row["fine_minus_coarse_training_total_squared_share"]["nuisance"] for row in decomposition.values()]
    stable_data_share = [row["fine_minus_coarse_training_postnuisance_squared_share"]["stable_material"]
                         for row in decomposition.values()]
    stable_material_share = [row["B_material_error_stable_fraction"] for row in decomposition.values()]
    scores = rows(HERE / "independent_metrics.csv")
    long_path = HERE / "long_comparison.csv"
    long_run = rows(long_path) if long_path.is_file() else []
    audit = payload["audit"]
    fine = source["fine"]
    fine_current = max(v["fine_state_relative_residual_max"] for v in fine.values())
    finite_difference = max(min(a["relative_differences"]) for a in directional)
    summary = [f"""# 独立物理重放与统计复核

正式四秒主裁决为 **{payload["decision"]}**。共核对 {source["data_rows"]} 份观测、{len(fine)} 个材料和 {audit["replay_rows"]} 个四秒及两秒端点记录。{audit["replay_valid_rows"]} 个端点有可用的时限内材料及负载数组。统计单位为 12 件 SRAP，16 与 24 个端口的结果在材料内配对。10% 单列为反证。

## 按冻结协议计算的主比较

{table(
    ("发射参考噪声", "B 的对照", "胜／平／负", "内部误差倍率", "精确单侧 p", "Holm p", "通过"),
    ((f'{r["noise_percent"]}%', r["comparator"], f'{r["wins"]}/{r["ties"]}/{r["losses"]}',
      f'{r["error_ratio"]:.4f}', f'{r["raw_p"]:.5f}', f'{r["holm_p"]:.5f}', "是" if r["passes"] else "否")
     for r in payload["paired_comparisons"]),
)}

{table(
    ("发射参考噪声", "B 内部相对 L2", "B 半峰 IoU", "B 干净探头误差", "B − 1.10 Oracle", "绝对门", "Oracle 门"),
    ((f'{r["noise_percent"]}%', f'{r["inside"]:.3f}', f'{r["iou"]:.3f}',
      f'{r["holdout_clean"]:.3f}', f'{r["oracle_gap"]:.3f}', "是" if r["absolute_pass"] else "否",
      "是" if r["oracle_pass"] else "否") for r in payload["absolute_and_oracle"]),
)}

逐对象符号、逐阵列效应、名义负载逐对象差和经典 CIE Oracle 对照均保存在 [统计与审计记录](independent_gates.json)。完整的[逐观测、方法、预算结果](independent_metrics.csv)包含全图、内部与空气相对 L2、半峰 IoU、四邻接前景分量、采用八邻接的封闭空气孔数、训练波、干净及含噪探头波和材料增量。空气相对 L2 用真值对比度全图能量归一。材料增量从每个方法自身估计负载下的留出预测扣去该负载下的空场，再与真负载下的细网增量比较。

## 状态、标定和时间

- 对 96² 保存的全套积分电流，按保存的各材料方脉冲核独立卷积，复算每一列原方程。最大的右端归一残差为 {fine_current:.3g}。另用自适应积分核对 15 个独立选定的格林元素，最大绝对差为 {quad["max_difference"]:.3g}，出现在自项。按原始电流复算所有训练与探头端口，核对每个公有文件 SHA256、原始噪声抽样、互易和两阵列共同端口的漂移。
- 对 32² 每个可用端点，用重新建的等面积圆盘稠密 Green 矩阵直接解原方程。重放器只依赖封存数组和 NumPy／SciPy。与封存的 b、K、内部端口反馈的最大相对差分别为 {audit["max_saved_b_difference"]:.3g}、{audit["max_saved_K_difference"]:.3g}、{audit["max_saved_H_difference"]:.3g}。独立电流方程、端口平衡和 K 互易的最坏相对残差为 {audit["max_independent_current_residual"]:.3g}、{audit["max_independent_port_equilibrium"]:.3g}、{audit["max_independent_reciprocity"]:.3g}。原始波材料与负载的独立解析导数在固定夹具上用点差验证，三个方向各自最佳步长的最大相对差为 {finite_difference:.3g}。
- 生成的细网和可用端点的最大 S 奇异值分别为 {audit["max_generated_S_singular"]:.6f}、{audit["max_rebuilt_S_singular"]:.6f}，超过 1+10⁻⁹ 的端点为 {len(audit["passivity_over_1e_9"])} 个。程序的负载盒固定。在线步骤实际检查电流方程、端口平衡和互易。被动性数值这项由离线独立重放补测。
- A 臂有 {passivity["four_second_count"]} 条四秒预测和 {passivity["two_second_count"]} 条两秒预测超出被动界。[敏感性复算](passivity_sensitivity.json)把这些状态视为不可用、各项误差按 +∞、IoU 按零计，并保留全部材料配对。另有四个原生 Oracle CIE 端点超出被动界，均来自调谐闭壳 r=24 的 1% 和 3% 两例及各自的嵌套前缀。冻结的 B／J／X／Oracle 比较采用封存原数组。
- 初版在线计时的两个检查时刻之间有 {timing["selected_late"]} 个入选数组跨过四秒整，最大超出 {1e3 * timing["max_lateness_seconds"]:.3f} 毫秒。独立核对 {timing["repaired"]} 条更正数据对应原轨迹可用时限内的最优迭代，且两秒数组逐位相同。[时限更正核对](timing_audit.json)
- 静态核对在线入口显示，普通臂只读取公开字段，Oracle 通过独立文件额外读 d_true，判选只比较该臂已验收目标值。独立重放按原生目标及截止前时戳复核四秒和两秒选择。降解为无候选的行按冻结合同参与裁决，避免删样。墙钟含初始化、求解、线搜索和物理审计，公共读盘及保存另计。配对运行同机四单线程进程，顺序按观测 ID 轮转。二秒行的完整臂运行时间和候选到达时刻分别保存。
- 主候选 B 和 J 的四秒运行均在墙钟结束停止，B 和 J 的验收次数中位数分别为 {audit["method_audit"]["raw_profile"]["accepted_median"]:.1f} 和 {audit["method_audit"]["joint"]["accepted_median"]:.1f}。主候选 B 四秒端点中，{audit["profile"]["selected_nuisance_pg_exceeds_threshold"]} 个内层负载投影梯度仍不小于 2×10⁻⁷。其实际中位及最大分别为 {audit["profile"]["selected_nuisance_pg_median"]:.3g}、{audit["profile"]["selected_nuisance_pg_max"]:.3g}。全部轨迹中累计 {audit["profile"]["optimizer_incomplete_evals_total"]} 次内层尚未达到门限的评估。材料端点的计算余量与重建误差分别看待。
- 原生名义 CIE、原生 Oracle CIE 分别在 {audit["method_audit"]["blind_native"]["selected_initial_count"]}、{audit["method_audit"]["oracle_native"]["selected_initial_count"]} 条四秒条件下保留了零对比初值。原生 Oracle 的 16 端口 SRAP 内部误差在 1%、3%、5% 下的中位数分别为 .431、.447、.453，并有相应的半峰 IoU .532、.509、.461。其两阵列合并结果给出 B 相对它的正差距，详见统计记录。
"""]
    unqualified = [(r["observation_id"], r["method"], r["budget_seconds"], r["status"])
                   for r in audit["no_valid_candidates"]]
    if unqualified:
        summary.append("\n" + table(("无有效数组的条件", "方法", "预算 (s)", "状态"), unqualified) + "\n")
    rank_notes = defaultdict(list)
    for condition, row in ranks.items():
        r = 16 if "__r16__" in condition else 24
        rank_notes[r].append((row["projected_material_rank_rtol_1e_9"],
                              row["projected_material_singular_values_gt_1"]))
    forward = audit["SRAP_forward"]
    forward_rows = []
    for eta in ("1", "3", "5", "10"):
        f = forward[eta]
        forward_rows.append((eta, *(f'{100 * f[k]["median"]:.2f}%'
                                   for k in ("actual_training_noise_total", "actual_training_noise_target",
                                             "actual_holdout_noise_target", "noise_offdiagonal_inverse_relative_target"))))
    stress_rows = [(key, f'{q["empty_ratio"]:.3f}', f'{q["stress_empty_sigma"]:.4f}',
                    f'{q["stress_loaded_sigma"]:.4f}', f'{q["stress_empty_condition"]:.2f}',
                    f'{q["stress_loaded_condition"]:.2f}')
                   for key, q in audit["stress_qualification"].items()]
    summary.append(f"""
## 解释的证据边界

{table(("名义噪声 (%)", "训练总波实际噪声", "训练材料增量实际噪声", "探头材料增量实际噪声",
        "逆后非对角噪声／细网目标非对角量"), forward_rows)}

这里各列为 12 件 SRAP 在两阵列共 24 条条件上的描述中位数。真负载下，32² 面积平均真图和 96² 正演的离散化差异，相对训练总波和训练材料增量的中位数分别是 {100 * forward["1"]["fine_projected_coarse_truth_clean_mismatch"]["median"]:.2f}% 与 {100 * forward["1"]["fine_projected_coarse_truth_target_mismatch"]["median"]:.2f}%，相对探头材料增量是 {100 * forward["1"]["fine_projected_coarse_truth_heldout_target_mismatch"]["median"]:.2f}%。离散化误差与观测噪声共同改变了在线目标，给出了同一真材料在两种网格上的实际输出偏差。网格差、噪声和非凸优化的相对影响在这个配对合同下共同存在。

{table(
    ("端口数", "样例数", "相对 10⁻⁹ 秩范围", "大于单位噪声尺度的奇异值数范围"),
    ((r, len(items), f"{min(a for a, _ in items)}–{max(a for a, _ in items)}",
      f"{min(b for _, b in items)}–{max(b for _, b in items)}") for r, items in sorted(rank_notes.items())),
)}

对预定奥地利、SRAP s2d_005、随机与调谐偏心壳共八个条件，在 η=3% 的粗网真值处，将 1024 个实材料方向的波形导数投影到所有局域复负载一阶方向的正交补。矩阵按复噪声 RMS σ_b 缩放。互易且扣除恰好 2r 个实负载方向后的一阶上限为 r(r−1)。调谐条件下部分负载在盒边界，谱使用完整无约束负载切空间的投影。该局部数值结果量化弱测量方向。材料正性与有限改变量的可区分性仍需各自证明。完整[奇异值谱](independent_rank.json)可复算。

这八例进一步将 96² 与 32² 的干净波差分投影到一阶子空间。差分平方能量的 {100 * min(nuisance_share):.1f}%–{100 * max(nuisance_share):.1f}% 落在负载方向。投影掉负载方向之后，{100 * min(stable_data_share):.1f}%–{100 * max(stable_data_share):.1f}% 的剩余数据差分能量落在高于单位噪声尺度的材料方向。B 的材料误差平方能量也有 {100 * min(stable_material_share):.1f}%–{100 * max(stable_material_share):.1f}% 落在对应的右奇异向量张成空间。这些样例同时见到弱观测方向和落在可测方向的模型及重建误差。线性分解的基点为真材料和真负载。[八例分解](local_decomposition.json)

{table(("端口数", "调谐空环／常规空环中位 σmin", "空环 σmin", "装载 σmin", "空环条件数", "装载条件数"), stress_rows)}

两种空环通过预设调谐资格。闭壳装入后的 r=24 条件离小奇异值更远。调谐与常规条件共享壳材料和网格，并各自生成噪声。两个调谐条件均不额外计入推断。原五端口四像素 [历史锚点重放](anchor/multipixel_inverse_locality_results.json) 用相对 K 的 1% 噪声复现 200 次试验的中位误差 .50525。发射参考噪声与相对 K 噪声的实际数值关系在本轮逐个记录。
""")
    examples = [r for r in scores if float(r["budget_seconds"]) == 4 and int(r["r"]) == 24 and
                int(r["noise_percent"]) == 3 and r["method"] in ("raw_profile", "joint", "oracle", "explicit") and
                (not r["object_id"].startswith("s2d_") or r["object_id"] == "s2d_005")]
    summary.append(f"""
## 固定条件成图

[固定色标 0–6](figures/material_panels_truth_scale.png) · [完整材料盒 0–20](figures/material_panels_full.png) · [误差随噪声及端口数](figures/inside_error_by_noise.png)

固定 24 端口与 3% 噪声下，显式法在双环画出两个高对比区域。其中半峰掩码只有一个孔，真图有两个孔。显式法峰值 19.11，约为真峰值 4.5 的 4.25 倍，内部误差仍为 1.029。B 在双环和调谐闭壳的内部平均值只达 .030 和 .051，真值分别为 3.049 和 4.236。调谐闭壳的 B 图在内核附近有少量亮点，真实壳壁及闭腔从半峰掩码中消失。Austria 低对比范例的显式法画出环状细线，局部峰值升到 6.97，真峰值为 3.0。

{table(
    ("材料", "负载", "方法", "内部 L2", "IoU", "真值孔／重建孔", "重建峰值"),
    ((r["object_id"], r["drift"], r["method"], f'{metric(r,"inside"):.3f}', f'{metric(r,"iou"):.3f}',
      f'{r["true_holes"]}/{r["pred_holes"]}', f'{float(r["chi_max"]):.3f}')
     for r in examples if r["has_candidate"] == "True"),
)}

[复算代码](replay.py) · [统计代码](gates.py) · [观测与离散化核对表](independent_cases.csv) ·
[细网 Green 抽样](fine_quadrature_audit.json) · [导数点差](directional_audit.json)
""")
    if long_run:
        long_b = [row for row in long_run if row["method"] == "raw_profile"]
        summary.append(f"""
## 四例追加预算

{table(
    ("冻结 ID", "内部 L2（4 → 12 秒）", "原始波残差（4 → 12 秒）", "干净探头误差（4 → 12 秒）"),
    ((row["observation_id"],
      *(f'{float(row[field + "_4s"]):.4f} → {float(row[field + "_12s"]):.4f}'
        for field in ("inside", "raw_relative_fit", "holdout_clean"))) for row in long_b),
)}

对这四个对象共 28 次追加运行独立重放，四条 B 的训练残差均下降，内部误差只有 s2d_016 下降，最大半峰 IoU 是 .0683。四秒条件为原批的同一封存端点。十二秒为另一次同机运行，作为观察优化时间影响的分支。完整[2／4／12 秒配对记录](long_comparison.csv)包含七个共同约化后端及各自的成本。
""")
    (HERE / "REVIEW_ZH.md").write_text("\n".join(summary))


if __name__ == "__main__":
    main()
