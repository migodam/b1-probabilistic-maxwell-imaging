"""Write the Chinese results tables from the committed paired endpoint ledger."""

from argparse import ArgumentParser
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name

LABELS = {"zero_loose": "零 + 松 CG", "zero_jacobi_loose": "零 + 松 Jacobi CG",
          "zero_tight2": "零 + Jacobi 10⁻²", "zero_tight3": "零 + Jacobi 10⁻³",
          "zero_tight4": "零 + Jacobi 10⁻⁴", "zero_woodbury": "零 + Woodbury",
          "classic": "Classic-Born + Jacobi", "pf": "PF-Born + Jacobi",
          "adaptive": "零 + 自适应 CG"}
DOMAINS = {"TM Classic": "二维 TM 经典", "TM Strong": "二维 TM 强散射", "TE": "二维 TE", "3D PEC": "单 PEC 面三维"}


def read(path):
    return json.loads(path.read_text())


def f(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def endpoints(stat):
    median = stat["median"]
    return [f(median[k]) for k in ("material_l2", "iou", "h1_sigma", "h2_sigma",
                                   "inside_l2", "background_rms", "h1_clean_sigma", "h2_clean_sigma")]


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
            *["| " + " | ".join(str(v) for v in row) + " |" for row in rows], ""]


def condition(cell):
    name = DOMAINS[cell["domain"]]
    if cell["domain"] == "3D PEC":
        name += f" {cell['grid']}³"
    return f"{name} · {cell['budget_s']:g} 秒 · {cell['independent_objects']} 件"


def render(summary, audit):
    out = ["# 同一带噪原波的求解器结果", "",
           "同一独立母材料配对运行。每件的 12 秒结果取自其真实 20 秒轨迹已经完成原波审计的前缀。"
           "跨预算、网格和重放噪声的结果分表。H1 为未见端口，H2 为未见频率，按独立原波噪声归一。"
           "下表的中位数以物体计，线性步误差以完整执行的实际步骤计。", "",
           "[逐件端点和双留出](solver_results.csv) · [每组配对与留一数据](solver_summary.json) ·"
           " [训练与留出复算](delivery_audit.json) · [固定切线用时](CROSSOVER_ZH.md)", "",
           f"独立复算查验 {audit['endpoint_rows']} 条端点登记，其中 {audit['paid_selection_reproduced']} 条有合法候选，"
           f" {audit['independent_holdouts_reproduced']} 条可从独立复波数组重算。", "",
           "![三维连续材料与留出波](figures/pec_endpoints.png)", ""]
    for cell in summary["main"]:
        out.extend([f"## {condition(cell)}", ""])
        rows = []
        for name, stat in cell["methods"].items():
            med, line = stat["median"], stat["linear"]
            total = f(med["parent_measured_wall_s"]) if cell["budget_s"] == 20. else f(med["fit_wall_s"])
            times = [f(med["paid_candidate_s"]), total, f(med["linear_completed_wall_s"]),
                     f(line["median_step_wall_s"], 4), f(med["linear_iterations"], 0)]
            rows.append([LABELS[name], f"{stat['scored']}/{stat['objects']}", *endpoints(stat), *times,
                         f"{line['above_requested_tolerance']}/{line['completed']}"])
        out.extend(table(["配置", "有解", "材料 L₂", "IoU", "H1/σ", "H2/σ", "内部 L₂", "背景 RMS",
                          "H1 清洁偏差/σ", "H2 清洁偏差/σ", "入选墙钟 s", "消耗或截止 s",
                          "线性累计 s", "每个线性步 s", "CG 步数", "线性超容差/完成"], rows))
        delta = []
        for name in ("zero_tight2", "zero_tight3", "zero_tight4", "classic", "pf", "adaptive"):
            pairing = cell["paired"].get(f"{name}/zero_woodbury")
            if not pairing:
                continue
            race = cell["paid_objective_races_vs_woodbury"][name]
            ds = pairing["delta_summary"]
            delta.append([LABELS[name], f"{pairing['joint_3_strictly_better']}/{pairing['scored_pairs']}",
                          *(f(ds[k]["median"]) for k in ("material_l2", "h1_sigma", "h2_sigma")),
                          f"{race['reached']}/{race['enrolled']}", race["earlier"],
                          f(race["median_time_ratio_on_reaches"])])
        out.extend(table(["与 Woodbury 配对", "三项全好", "ΔL₂ 中位", "ΔH1/σ 中位", "ΔH2/σ 中位",
                          "达到对方最终训练目标", "更早达到件数", "已达件耗时比"], delta))

    out.extend(["## EIV 三档噪声重放", "",
                "中高档有同噪声零初值、Classic、PF 和实际计门费的固定 EIV 0.5 切换。"
                "原档沿用主配对的两种暖启动和零初值。下表三项是材料、H1、H2 都严格改善的独立对象数。"
                "ROI 与留出未用于在线初始化。留一阈值是离线分流敏感性，因为从已支付的两个端点选分支，回退支未另付计算门值的费用。", ""])
    gates = []
    for content in summary["eiv"]:
        for noise, lane in content["noise_cells"].items():
            counts = [f"{lane[key]['joint_3_strictly_better']}/{lane[key]['scored_pairs']}"
                      if lane[key]["scored_pairs"] else "—"
                      for key in ("pure_pf_vs_classic", "pure_pf_vs_zero", "actual_fixed_gate_vs_zero")]
            physics = DOMAINS[content["domain"]]
            if content["domain"] == "3D PEC":
                physics += f" {content['grid']}³"
            gates.append([physics, f"{content['budget_s']:g}", noise,
                          lane["independent_objects"], f(lane["eiv_median"]),
                          lane["fixed_0p5_pf_uses"] if lane["actual_fixed_gate_vs_classic"]["scored_pairs"] else "—",
                          *counts])
    out.extend(table(["物理族", "预算 s", "噪声档", "母体", "EIV 中位", "固定门启用",
                      "PF 对 Classic 三项全好", "PF 对零起步三项全好", "实际门控对零起步三项全好"], gates))
    out.extend(["![线性步费用和 EIV](figures/cost_eiv.png)", "", "## 连续材料同色标比较", "",
                "二维各图对应同一物体原图和重建，数字为材料 L₂ 与 IoU。三维在相同真实几何中心取三个正交切面。"
                "误差以完整张量体积计，色图显示其迹的三分之一。", "",
                "[二维 TM 经典](figures/maps_tm_classic.png) · [二维 TM 强散射](figures/maps_tm_strong.png) ·"
                " [二维 TE](figures/maps_te.png)", "",
                " · ".join(f"[PEC {i:02d}](figures/cuts_pmwb3d_blind_{i:02d}.png)" for i in range(6)), ""])
    return "\n".join(out)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    content = render(read(args.out / "solver_summary.json"), read(args.out / "delivery_audit.json"))
    (HERE / "RESULTS_ZH.md").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()

