"""Print the engineering table from the saved CPU timings and fault trials."""

import csv
import json
from pathlib import Path
from statistics import median

from engineering_cases import CASES, OUTPUT


HERE = Path(__file__).resolve().parent
BRIDGE_LABELS = {
    "separate_polarizations": "Separate polarization rings",
    "single_ring": "One ring",
    "two_open_tolerant": "Four-edge-connected ladder",
}
PHYSICS = {"te": "2-D TE", "pec": "3-D single PEC"}


def read_table(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def complete_rows(category, physics, setting, pairs, rhs, direct_cpu, reuse_cpu):
    low, high = min(d/r for d, r in pairs), max(d/r for d,r in pairs)
    wall = [d/r for d, r in pairs]
    return {"test":category,"physics":physics,"setting":setting,"mothers":len(pairs),
            "direct_wall_s_median":median(d for d,_ in pairs),
            "reuse_wall_s_median":median(r for _,r in pairs),
            "direct_cpu_s_median":median(direct_cpu),"reuse_cpu_s_median":median(reuse_cpu),
            "material_rhs":rhs,"paired_median_wall_speedup":median(wall),
            "paired_min_wall_speedup":low,"paired_max_wall_speedup":high}


def timing_rows(timing, loads):
    output = []
    for physics, expected in CASES.items():
        records = [case for case in timing["per_case"] if case["physics"] == physics]
        if {case["material_id"] for case in records} != set(expected):
            raise ValueError(f"Missing CPU measurements for {physics}")
        for count in (1, 2, 3, 4, 5, 6):
            subset = [r for r in loads if r["physics"]==physics and int(r["loads"])==count]
            if {r["material_id"] for r in subset} != set(expected):
                raise ValueError(f"Missing {count}-load replay in {physics}")
            pairs = [(float(r["direct_wall_s"]),float(r["schur_wall_s"])) for r in subset]
            direct_cpu = [float(r["direct_cpu_s"]) for r in subset]
            schur_cpu = [float(r["schur_cpu_s"]) for r in subset]
            rhs = f"{subset[0]['direct_material_rhs']}/{subset[0]['reused_material_rhs']}"
            output.append(complete_rows("load",physics,count,pairs,rhs,direct_cpu,schur_cpu))
        extras_wall, extras_cpu, combined_wall, combined_cpu = [], [], [], []
        for case in records:
            for i, (extra, combined) in enumerate(((extras_wall, combined_wall),(extras_cpu, combined_cpu))):
                extra.append(tuple(median(r["tangent_times_wall_cpu"][arm][i] for r in case["times"])
                                   for arm in ("independent","reuse")))
                combined.append(tuple(median(r["tangent_times_wall_cpu"][arm][i]+
                                             r["direct_schur_times_wall_cpu"]["reuse"][0][i]
                                             for r in case["times"]) for arm in ("independent","reuse")))
        rhs = records[0]["ports"]
        output.append(complete_rows("tangent",physics,"Jacobian after state solve",extras_wall,f"{rhs}/0",
                                    [p[0] for p in extras_cpu],[p[1] for p in extras_cpu]))
        output.append(complete_rows("tangent",physics,"One load and Jacobian",combined_wall,f"{2*rhs}/{rhs}",
                                    [p[0] for p in combined_cpu],[p[1] for p in combined_cpu]))
    return output


def write_mixed_table(path, clock, bridge):
    bridge = [{"test":"bridge",**r} for r in bridge]
    header = list(dict.fromkeys(key for row in clock+bridge for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(clock+bridge)


def short(value):
    return f"{float(value):.3f}"


def gain(row):
    value = row["paired_median_wall_speedup"]
    lo, hi = row["paired_min_wall_speedup"], row["paired_max_wall_speedup"]
    return f"{value:.2f} ({lo:.2f}--{hi:.2f})"


def bridge_result(row):
    unique = float(row["mean_unique_correct_rate"])
    lower = float(row["median_materialwise_delta_admittance_rel_l2"])
    upper = float(row["median_materialwise_worst_fault_and_gauge_rel_l2"])
    return (f"{100*unique:.0f}%", f"{100*lower:.2f}%", f"{100*upper:.2f}%")


def markdown(clock, bridge, timing, bridge_contract):
    max_l = max(v for c in timing["per_case"] for r in c["times"] for v in r["loaded_wave_error_sigma"])
    max_t = max(r["tangent_relative_difference"] for c in timing["per_case"] for r in c["times"])
    max_c = max(c["material_direction_central_relative_error"] for c in timing["per_case"]
                if c["material_direction_central_relative_error"] is not None)
    max_state = max(r["state_diagnostics"][arm]["relative_state_residual"]
                    for c in timing["per_case"] for r in c["times"] for arm in ("direct","reuse"))
    max_passive = max(r["max_wave_sigma_max"] for c in timing["per_case"] for r in c["times"])
    lines = [
        "# 同一材料上的求解费用与断桥容错",
        "",
        f"在六件 TE 和六件单 PEC 双极化材料的封存候选上，每件在中心频率轮转顺序实测 {timing['repetitions']} 次。"
        f"直接与复用最多相差 {max_l:.2g}σ。互易切线对独立接收解的最大相对差 {max_t:.2g}，中心差分最大相对差 "
        f"{max_c:.2g}。线性场的最大相对残差 {max_state:.2g}，原波最大奇异值 {max_passive:.4f}。",
        "",
        "| 电磁模型 | 计算 | 直接或独立解 RHS | 复用 RHS | 墙钟中位（s），两种路线 | CPU 中位（s），两种路线 | 逐件墙钟倍率中位与范围 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in clock:
        if r["setting"] not in (1, 6, "One load and Jacobian", "Jacobian after state solve"):
            continue
        setting = {1:"单端接",6:"六端接","One load and Jacobian":"单端接与切线",
                   "Jacobian after state solve":"已有场后构造切线"}[r["setting"]]
        d, s = r["material_rhs"].split("/")
        lines.append(f"| {PHYSICS[r['physics']]} | {setting} | {d} | {s} | "
                     f"{short(r['direct_wall_s_median'])} / {short(r['reuse_wall_s_median'])} | "
                     f"{short(r['direct_cpu_s_median'])} / {short(r['reuse_cpu_s_median'])} | {gain(r)} |")
    opened = sum(int(r["paired_settings"]) for r in bridge)
    lines.extend([
        "",
        "墙钟倍率按同一件材料的两路线时间相除，再以六件报告中位与范围。模型装配单独计费。切线对照双方从同一已算正演状态开始，比较独立求接收场或复用发射场。单端接与切线同时把共同的一次开路状态费用加回。",
        "",
        f"桥路试验遍历每种布线的零、一、二处已诊断开路，共 {opened:,} 组。每件使用同一复热噪声和同一桥态残余方向，"
        f"桥态残余幅值 {bridge_contract['switch_residual_amplitude']:.3g}。成功率由材料内求平均后再在六件中等权汇总。"
        "分量相对符号欠定时，以所得解及全部等价分量翻号分别计算差分导纳误差。右列先对每件取最坏故障及最坏符号，再报中位。",
        "",
        "| 电磁模型 | 布线 | 开路数 | 最坏平方割 | 唯一正确符号 | 所选解 ΔY 误差 | 最坏故障与等价符号 ΔY 误差 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in bridge:
        success, point, worst = bridge_result(r)
        lines.append(f"| {PHYSICS[r['physics']]} | {BRIDGE_LABELS[r['layout']]} | {r['open_bridges']} | "
                     f"{float(r['mincut_w2_worst']):.4f} | {success} | {point} | {worst} |")
    lines.extend([
        "",
        "全端口诊断在 TE 读 16 个电端口，三维读训练阵列的 12 个电端口。两处开路能切断单环的符号关系，四边连通布线仍保留至少两条割边。"
        "此处的 60 dB 是合成残余的波幅，与真实开关板的器件隔离对应关系有待实测。对任意相位残余的特殊案例可查宽带分析。",
        "",
        "[可重放合同](engineering_design.md) · [逐件工程表](engineering_results.csv) · [宽带泄漏分析](../port_maxwell_wideband_blind_20261208/theory/THEORY_ZH.md)",
        "",
    ])
    return "\n".join(lines)


def latex(clock, bridge):
    lines = [
        r"% Engineering comparison, read from the saved timing and fault trials.",
        r"\begin{tabular}{llrrrr}",
        r"\hline",
        r"Model & Calculation & RHS & Direct (s) & Reuse (s) & Speedup \\",
        r"\hline",
    ]
    for r in clock:
        setting = {1:"One load",6:"Six loads","One load and Jacobian":"One load and tangent"}.get(r["setting"])
        if setting:
            lines.append(f"{PHYSICS[r['physics']]} & {setting} & {r['material_rhs']} & "
                         f"{short(r['direct_wall_s_median'])} & {short(r['reuse_wall_s_median'])} & "
                         f"{r['paired_median_wall_speedup']:.2f} "+r"\\")
    lines.extend([r"\hline",r"\end{tabular}","",r"\begin{tabular}{llrrrr}",r"\hline",
                  r"Model & Bridge layout & Opens & Cut & Unique sign & Worst $\Delta Y$ error \\",
                  r"\hline"])
    for r in bridge:
        success, _, worst = bridge_result(r)
        lines.append((f"{PHYSICS[r['physics']]} & {BRIDGE_LABELS[r['layout']]} & {r['open_bridges']} & "
                      f"{float(r['mincut_w2_worst']):.4f} & {success} & {worst} ").replace("%",r"\%")+r"\\")
    lines.extend([r"\hline",r"\end{tabular}",""])
    return "\n".join(lines)


def main():
    timing = json.loads((OUTPUT/"timing_contract.json").read_text())
    bridge_contract = json.loads((OUTPUT/"bridge_contract.json").read_text())
    loads = read_table(OUTPUT/"timing_loads.csv")
    bridge = read_table(OUTPUT/"bridge_summary.csv")
    clock = timing_rows(timing, loads)
    write_mixed_table(HERE/"engineering_results.csv", clock, bridge)
    (HERE/"engineering_results.md").write_text(markdown(clock,bridge,timing,bridge_contract),encoding="utf-8")
    (HERE/"engineering_results.tex").write_text(latex(clock,bridge),encoding="utf-8")


if __name__ == "__main__":
    main()
