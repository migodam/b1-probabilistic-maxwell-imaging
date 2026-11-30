"""Build the Chinese delivery and handoff from actual sealed Track C results."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from analyze_track_c import EDITORIAL_NAME as NAME, LEARNED, METHODS, REFERENCES, COMBOS
from eval_inputs import TAP_ROOT

HERE = Path(__file__).resolve().parent


def json_file(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def csv_file(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def field(v, places=3):
    return "—" if v is None else f"{v:.{places}f}"


def choice(value):
    return "通过" if value else "未过"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def figure(label, path):
    return f"![{label}]({path})"


def run():
    gate = json_file("offline/gate_summary.json")
    summary, decisions = gate["summary"], gate["verdict"]
    training = json_file("weights/TRAINING.json")
    data = json_file("train_data/MANIFEST.json")
    develop = json_file("INFERENCE_POLICY.json")
    mechanism = json_file("offline/mechanism_summary.json")
    prior = json_file("PHYSICS_VERIFICATION.json")
    audit_layers = csv_file("offline/layers.csv")
    scores = csv_file("offline/scores.csv")
    real_pairs = csv_file("offline/fresnel_pairwise.csv")
    if len(scores) != gate["scores"]:
        raise ValueError("Score count mismatch")
    text = ["# 感应电流学习能否替代长物理反演",
            "**" + "。".join(f"{NAME[arm]} 为 {decisions[arm]}" for arm in LEARNED) + "。**",
            (f"96 件材料中，ICLM-VL、VL-SOM-Net 和 Stage 1 修订物理分别有 "
             f"{summary['iclm_vl']['native']['hq']}、{summary['vl_som_net']['native']['hq']}、"
             f"{summary['avl_repaired']['native']['hq']} 件达到高质量。22 条 Fresnel 条件中，对修订物理同时达到"
             f"端口质量与五倍墙钟的，分别为 {gate['comparisons']['iclm_vl']['avl_repaired']['measured']['quality_and_5x']}/22、"
             f"{gate['comparisons']['vl_som_net']['avl_repaired']['measured']['quality_and_5x']}/22。"
             "[独立裁决](ASTRA_DECISION_ZH.md)"),
            "开跑前固定三道验收。第一道要求 96 件材料的高质量数上升且全图和背景误差下降，同时核对 Austria 六条件。第二道要求六种阵列无材料失控且不劣于两条长物理，另在 16 件相同数据的双网格上复核。第三道逐条比较 22 条 Fresnel 观测，所有可用留出轴均持平或改善，端到端墙钟至少快五倍。两条长参考各自比较。高质量为全图 L2≤0.50、IoU≥0.70，失控为全图 L2>1.50。[冻结验收](GATES_ZH.md)",
            table(["学习臂", "长参考", "96 件", "Austria", "六阵列", "双网格", "Fresnel 精度和 5×同得"], [
                [NAME[a], NAME[b], choice(g["native"]["go"]), choice(g["austria"]["go"]), choice(g["arrays_go"]),
                 choice(g["grid_go"]), str(g["measured"]["quality_and_5x"]) + "/22"]
                for a in LEARNED for b in REFERENCES for g in [gate["comparisons"][a][b]]
            ]),
            "[逐观测总表](offline/scores.csv) · [逐门判读表](offline/gate_summary.json) · [复现说明](REPRODUCE_ZH.md)",
            "## 96 件材料与 Austria"]
    text.append("96 件含 R13 48 件、R14 24 件、SRAP 24 件。SRAP 满环和半环先按材料平均，再与其他物体等权。Austria 六条件共用同一几何模板。区间来自按材料配对重采样一万次。")
    text.append(table(["方法", "96 件高质量", "96 件失控", "全图 L2", "内部 L2", "背景 L2", "IoU", "Austria 全图 L2",
                       "Austria 背景 L2", "Austria 原门"],
                      [[NAME[a], summary[a]["native"]["hq"], summary[a]["native"]["runaway"],
                        *(field(summary[a]["native"][metric]) for metric in ("rel_l2", "int_l2", "bg_l2", "iou")),
                        field(summary[a]["austria"]["rel_l2"]), field(summary[a]["austria"]["bg_l2"]),
                        f"{summary[a]['austria_gate_count']}/6"] for a in METHODS]))
    for a in LEARNED:
        details = []
        for b in REFERENCES:
            c = gate["comparisons"][a][b]["native"]
            l2 = c["rel_l2"]
            details.append(f"相对 {NAME[b]} 的全图 L2 变化 {l2['delta']:+.3f}（95% 区间 "
                           f"[{l2['interval'][0]:+.3f}, {l2['interval'][1]:+.3f}]），{l2['wins']} 胜、{l2['ties']} 平、"
                           f"{l2['losses']} 负，高质量差 {c['hq_delta']:+d} 件")
        text.append(NAME[a] + "。" + "。".join(details) + "。[逐观测材料差](offline/synthetic_pairwise.csv)")
    amplitudes = mechanism["target_amplitude"]
    text.append(f"两条学习臂的全图失控都是 0/96，背景误差低于两条长参考。主要损失在目标内部。"
                f"按真实目标区计算去宿主后的有符号投影增益，理想值为 1。96 件的中位数在 ICLM-VL 为 "
                f"{amplitudes['iclm_vl']['median_target_aligned_gain']:.3f}、VL-SOM-Net 为 "
                f"{amplitudes['vl_som_net']['median_target_aligned_gain']:.3f}、Stage 1 修订物理为 "
                f"{amplitudes['avl_repaired']['median_target_aligned_gain']:.3f}。低于半幅的分别为 "
                f"{amplitudes['iclm_vl']['below_half']}、{amplitudes['vl_som_net']['below_half']} 和 "
                f"{amplitudes['avl_repaired']['below_half']} 件。[内部对比度逐案](offline/target_amplitude.csv)")
    text.append(figure("Austria 六条件重建，所有方法使用同一材料色标", "figures/austria_six.png"))
    text.append("## 阵列与双网格")
    names = dict(pw360_10x20="满环", pw180_10x20="180°", pw120_10x20="120°", ls_arc_10x20="线源弧阵",
                 ls_line_opposite_10x20="对侧线", ls_line_same_10x20="同侧线", random_missing="随机缺测")
    text.append("阵列用同六件物体配对。随机缺测从原满环每源移除四个接收值，保留的复场逐元素相同。线源弧阵作为七列中的附加配对。格内为全图 L2 / 背景 L2 / 失控数。")
    text.append(table(["阵列"] + [NAME[a] for a in METHODS],
                      [[label, *(f"{v['rel_l2']:.3f} / {v['bg_l2']:.3f} / {v['runaway']}"
                                   for a in METHODS for v in [summary[a]["arrays"][key]])]
                       for key, label in names.items()]))
    text.append(figure("同一 SRAP 材料七阵列，同色标", "figures/srap_010_arrays.png"))
    text.append("16 件 R13/R14 的测量来自原 36² 正演网格。两次反演使用完全相同的原带噪端口，网格为原 24² 和训练从未使用的 36²。用各自真材料评分，并把两幅图按面积平均至共同的 12² 网格再比较。[配对核对与评分](offline/grid_scores.csv) · [新网格算子出处](GRID_TRANSFER_ZH.md)")
    text.append(table(["学习臂", "长参考", "反演网格", "全图 L2 差", "背景 L2 差", "高质量差"],
                      [[NAME[r["arm"]], NAME[r["reference"]], int(r["side"]), field(float(r["relative_l2_change"])),
                        field(float(r["background_change"])), int(r["hq_diff"])]
                       for r in csv_file("offline/grid_pairwise.csv")]))
    text.append(figure("同一带噪测量的双网格反演配对", "figures/paired_inverse_grid.png"))
    text.append("## Fresnel 2001 与 2005 暗室")
    text.append("共五件实物、22 个观测条件。2005 原档六条保留有向未见源，同时排除反向端口已入训练的通道后另算误差。16 条配平条件有独立未见源和独立未见接收。误差是复数场相对 L2。表内为各组条件中位，逐件统计按实物合并。实测只有端口评分和同色标材料图。[独立留出细表](offline/fresnel_pairwise.csv)")
    text.append(table(["观测组", "方法", "未见源", "未见接收", "端到端墙钟 s"], [
        [name, NAME[arm], field(summary[arm][name]["source"]), field(summary[arm][name]["receiver"]),
         field(summary[arm]["times"][name])]
        for name in COMBOS for arm in METHODS
    ]))
    speed = gate["timing"]
    text.append(f"RTX 4060 Laptop GPU 上共有 {speed['runs']} 条逐次计时。每次从读取实测公开输入计至完成原频审计和输出材料，含加载权重、建基、传输与必要回退。旧物理按既有 CUDA Graph，新模型为 CUDA eager。计时轮转方法次序。计时重跑材料与正式材料的最大相对差为 {field(speed['worst_timing_material_drift'], 7)}。[逐次计时日志](offline/time_fresnel.json) · [终点一致性](offline/timing_endpoint_equivalence.csv)")
    if speed["environment"] == "paired_under_recorded_concurrent_load" or speed["samples_with_another_python_gpu_worker"]:
        text.append(f"计时设备同时有其他计算任务，{speed['samples_with_another_python_gpu_worker']} 次采样发现额外的 Python GPU 进程。速度比适用于这次共同负荷下的顺序配对。各条件两次实测及设备记录一并保存。[计时与负荷](offline/time_fresnel.json)")
    tv = speed["no_extra_python_at_adjacent_samples"]
    if all(x["conditions"] > 0 for x in tv.values()):
        text.append("只保留前后设备采样均未出现额外 Python 任务的轮次，"
                    + "。".join(f"{NAME[a]} 对 {NAME[b]} 仍有 {c['fivefold']}/{c['conditions']} 条达到五倍，"
                              f"最小速度比 {c['min_speed']:.2f}×"
                              for a in LEARNED for b in REFERENCES for c in [tv[a + "/" + b]])
                    + "。[速度敏感性复算](offline/gate_summary.json)")
    text.append(table(["学习臂", "长参考", "源不劣", "接收不劣", "所有可用轴不劣", "快 5×", "质量且快 5×", "速度比中位"],
                      [[NAME[a], NAME[b], f"{v['source_wins_or_ties']}/22", f"{v['receiver_wins_or_ties']}/16",
                        f"{v['quality']}/22", f"{v['fivefold']}/22", f"{v['quality_and_5x']}/22",
                        f"{v['speed_median']:.2f}×"]
                       for a in LEARNED for b in REFERENCES for v in [gate["comparisons"][a][b]["measured"]]]))
    for a in LEARNED:
        for b in REFERENCES:
            subset = [r for r in real_pairs if (r["new_arm"], r["long_arm"]) == (a, b)]
            winner = min(subset, key=lambda r: float(r["held_source_difference"]))
            failure = max(subset, key=lambda r: float(r["held_source_difference"]))
            text.append(f"{NAME[a]} 对 {NAME[b]} 的留出源变化，最有利条件为 `{winner['obs_key']}` "
                        f"（{float(winner['held_source_long']):.3f} → {float(winner['held_source_candidate']):.3f}），"
                        f"最不利条件为 `{failure['obs_key']}`（{float(failure['held_source_long']):.3f} → "
                        f"{float(failure['held_source_candidate']):.3f}）。")
    floor = {
        a: [r for r in real_pairs if r["new_arm"] == a and r["long_arm"] == "avl_repaired"
            and r["both_available_axes_ok"] == "True"
            and float(r["held_source_candidate"]) >= 1.
            and (not r["held_receiver_candidate"] or float(r["held_receiver_candidate"]) >= 1.)]
        for a in LEARNED
    }
    if any(floor.values()):
        text.append("零散射预测的复场相对误差恒为 1。"
                    "。".join(f"{NAME[a]} 有 {len(v)} 个条件在各可用端口轴上持平或优于修订长物理，"
                             "这些条件的新预测误差均不低于 1" for a, v in floor.items()) +
                    "。[暗室逐条误差](offline/fresnel_pairwise.csv)")
    text.append(figure("实际端到端墙钟与两类看不见端口误差", "figures/fresnel_speed_accuracy_pareto.png"))
    text.append(figure("Fresnel 2001 四条配平条件", "figures/fresnel_2001_balanced.png"))
    text.append(figure("Fresnel 2005 六条原档条件", "figures/fresnel_2005_original.png"))
    text.append(figure("Fresnel 2005 十二条配平条件", "figures/fresnel_2005_balanced.png"))
    text.append("## 检验的物理改动")
    text.append(r"""共同的原频状态是 \(E=B+G_0 J\)，\(J=\chi E\)。接收用每源实际掩码 \(M\)。初始确定性电流来自逐源掩码可见谱，保留 \(\sigma_k\ge0.12\sigma_1\) 的模式。可见方向与补空间都可更新。VL-SOM-Net 把确定性电流、真实 Lippmann–Schwinger 前向和八次电流/材料交替串接。ICLM-VL 的三个局部块更新感应电流，末块以解析状态方程读出材料。两者各自连同无学习的八步对照完整评测。文献 ICLM、SOM-Net 及限角 CIE-SOM-Net 均是先例。本轮比较加入原频留出源监督、保尺度门和可变采样后的实效。[ICLM](https://www.ece.nus.edu.sg/stfpage/elechenx/Papers/Wei_TAP_2019.pdf) · [SOM-Net](https://arxiv.org/html/2209.03567) · [CIE-SOM-Net](https://doi.org/10.1109/TAP.2023.3305834)""")
    text.append(r"""每层在原频目标中做解析线步。虚拟吸收使用 \(k+i\,0.9/L\) 的盘元 Green 算子提出电流搜索方向，原频导数对齐与原频线最小化控制更新。材料用 \(q=\chi/(1+\beta\chi)\) 的闭式最小二乘恢复。卷积采用局部感受野并跨层共享权重。输入包含绝对端口残差、相对拟合、原状态幅值、伴随数据残差的原始幅度、\(k_0h,k_0L,\beta\) 和解析步尺度。学习幅度取状态与数据缺口和解析可行步尺度中的较小值。理论驻点的可行步归零，含噪测试在 4% 数据残差处同样归零。[电流展开实现](vl_current.py) · [独立实测前数值检查](PHYSICS_VERIFICATION.json)""")
    text.append(r"""训练损失同时包含材料和背景、辅助电流端口误差、原状态残差、原频全源复场及源、接收、缺测留出项。未输入源的电流由同一预测材料在 \((I-\operatorname{diag}(\chi)G_0)J=\operatorname{diag}(\chi)B\) 上求解。原频隐式伴随把留出复场的梯度传回材料和权重。CUDA 对确定为零的材料行消元并复用支撑 LU。遇到较大支撑或难解系统就回退到原频 Krylov。每次求解资格由原方程残差决定。[原频隐式伴随](implicit_maxwell.py) · [训练入口](train_current.py)""")
    started = data["folds"]
    text.append(f"使用 {started['train']['unique_materials']} 件独立程序材料训练，{started['validation']['unique_materials']} 件"
                f"独立程序材料选择权重，合计 {sum(x['views'] for x in started.values())} 条采集。最大真场状态残差 "
                f"{max(s['max_state_residual'] for s in started.values()):.2e}。网格为 24²、32²、40²，物理尺度、源/收位置、缺测掩码、1%–25% 噪声和复幅相扰动独立变化。"
                "训练和选择只打开该程序生成的文件。正式对象和几何属于训练外队列，且保留历史曝露身份。[独立生成器](train_data.py) · [训练记录](weights/TRAINING.json)")
    text.append(table(["方法", "参数", "选权重轮", "独立验证全图 L2", "留出源平方损失", "留出接收平方损失", "在线选择"], [
        [NAME[a], training["parameters"][a], p["epoch"], field(values["l2"]),
         field(values["held_source"]), field(values["held_receiver"]), develop["freeze"][a]]
        for a in LEARNED for p in [training["best"][a]]
        for values in [training["epochs"][p["epoch"]-1]["validation"][a]]
    ]))
    independent = json_file("development/physical_step_comparison.json")["measures"]
    control, visible, receiver = (independent[name] for name in
        ("current_line", "visible_dark_lines", "receiver_normal_precondition"))
    text.append(f"32 件独立开发材料上，关掉学习后，双方向更新的全图 L2 从 {control['rel_l2']:.3f} 降到 "
                f"{visible['rel_l2']:.3f}，接收曲率预条件降到 {receiver['rel_l2']:.3f}。"
                f"两者改善源和接收预测，背景误差从 {control['bg_l2']:.3f} 升到 "
                f"{visible['bg_l2']:.3f}、{receiver['bg_l2']:.3f}。正式两臂使用原单方向。"
                "[独立开发对照](development/physical_step_comparison.json)")
    text.append("## 逐层残差与代价边界")
    fail = sum(r["status"] != "qualified" for r in audit_layers)
    trace_counts = Counter(r["arm"] for r in audit_layers)
    text.append(f"每条推理保留逐层辅助端口残差和原状态缺口。预先列定的 32 条诊断观测追加了 "
                f"{sum(trace_counts.values())} 次原频材料端口重算，{fail} 次未达数值资格。辅助电流与真实材料端口两条曲线并列。"
                "离线曲线费用单列，与训练费用和正式单件推理时间各有记录。[逐层审计数据](offline/layers.csv)")
    align = mechanism["real_layer_alignment"]
    text.append(f"22 条实测的共同原频初值残差中位为 {align['iclm_vl']['exact_seed']:.3f}。"
                f"ICLM-VL 的末层原频残差为 {align['iclm_vl']['exact_terminal']:.3f}，VL-SOM-Net 为 "
                f"{align['vl_som_net']['exact_terminal']:.3f}。逐条比较末层，原频材料残差与辅助电流残差之比"
                f"的中位数分别为 {align['iclm_vl']['exact_over_aux']:.2f} 和 "
                f"{align['vl_som_net']['exact_over_aux']:.2f}。"
                "辅助电流对输入的拟合仍有较大部分不能由材料的原频正演复现。[逐案残差对齐](offline/auxiliary_vs_exact.csv)")
    text.append(figure("辅助电流端口与原频材料端口误差的逐层变化", "figures/layer_data_residuals.png"))
    text.append(figure("原始状态残差的逐层变化", "figures/layer_state_residuals.png"))
    text.append(f"合计训练轮耗时 {sum(r['wall_s'] for r in training['epochs'])/3600:.2f} 小时，训练计时单列。"
                f"独立物理与梯度检查覆盖 {len(prior['checks'])} 项。"
                "首个训练版本因单样例与变长组批数值不一致而停止。原误差记录、稳定读出复核及首跑日志一并保留。"
                "Fresnel 原样的接收轴空白反映实测拆分，后续频率与布局都按其各自掩码计算。"
                "[逐案计算成本](offline/cost_ledger.csv) · [独立验收设计](ASTRA_DESIGN_ZH.md) · [数值核验](PHYSICS_VERIFICATION.json) · [原请求](ORIGINAL_REQUEST_ZH.txt)")
    report = "\n\n".join(text) + "\n"
    (HERE / "REPORT_C_ZH.md").write_text(report, encoding="utf-8")
    handoff = [
        "# Track C 交接", text[1],
        f"冻结评分覆盖 {gate['observations']} 条公开观测、{gate['scores']} 个方法端点，另有 16 件双网格配对。"
        "逐层残差、同色标重建、暗室两轴和重复计时在总报告中可查。",
        "[中文报告](REPORT_C_ZH.md) · [逐观测总表](offline/scores.csv) · [独立留出与速度](offline/fresnel_pairwise.csv) · "
        "[复现入口](REPRODUCE_ZH.md) · [本轮正式封存](PREDICTION_SEAL.json)",
        "对外比较先使用同一原频 Maxwell 资格和实际源收掩码。各正式条件已用于本轮离线评分，新拟合迭代需要独立开发条件。",
    ]
    (HERE / "CHAT_HANDOFF.md").write_text("\n\n".join(handoff) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
