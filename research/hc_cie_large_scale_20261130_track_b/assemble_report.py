"""Assemble the Chinese research report from sealed scores and frozen decisions."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from analyze import LABELS, PRIMARY, TIERS, read_metrics

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}"


def subset(rows, **criteria):
    return [r for r in rows if all(r[k] == v for k, v in criteria.items())]


def one(rows, **criteria):
    return subset(rows, **criteria)[0]


def main():
    frozen = json.loads((HERE / "FROZEN.json").read_text())
    s = json.loads((RESULTS / "summary.json").read_text())
    cfg = frozen["physical"]
    all_rows = read_metrics(RESULTS / "metrics.csv")
    seal = json.loads((RESULTS / "confirmation" / "SEALED_PREDICTIONS.json").read_text())
    runtime = json.loads((RESULTS / "confirmation" / "BATCH_COMPLETE.json").read_text())
    schedule = json.loads((RESULTS / "confirmation" / "RUN_SCHEDULE.json").read_text())
    by_scale = s["phase"]
    production = [q for q in by_scale if q["electrical"] == "all"]
    count = s["costs"]
    extents = list(csv.DictReader((RESULTS / "object_extents.csv").open()))
    seal_count = seal["paid_candidates"]
    backend = cfg.get("backend", "gmres")
    overall = "GO，达到有限孔径追加条件" if s["half_trigger"] else "NO-GO，未达到主算子条件"
    if s["half_trigger"]:
        half = (RESULTS / "half_summary.md").read_text()
    else:
        half = "确认组未触发追加的 180° 半环条件，本轮盲测覆盖满环。"
    outcome = []
    for arm in ("b1", "b2"):
        a = one(production, method=arm)
        passed = [r["electrical"] for r in by_scale if r["electrical"] in TIERS and r["method"] == arm
                  and r["stable"]]
        maximum = (f"两档噪声均成功的最大已测方域为 **{max(passed)}λ**"
                   if passed else "4λ、6λ、8λ 均没有跨噪声稳定成功，上限无法从本轮建立")
        outcome.append(f"- **{LABELS[arm]}**，跨噪声稳定成功 **{a['stable']}/{a['n']}**。"
                       f"5% 噪声达标 {a['n05']}/{a['n']}，10% 噪声达标 {a['n10']}/{a['n']}。{maximum}。")
    out = ["# 密阵单频 4λ–8λ 成像：区域分解与虚拟聚焦", "",
           f"**裁决为 {overall}。** {seal_count} 次封存反演覆盖 16 件独立材料、两档配对噪声。"
           "以下电尺寸以成像方域宽计，材料实际跨度在观测表单列。", "", *outcome, "",
           half, "",
           "## 单频状态与局部提议", "",
           r"令 \(G_0,S,B\) 分别为原频体传播、接收和入射。\(P_p\) 是窗口注入，\(m_p\) 是窗内总材料。"
           r"\(H_p\) 用原频背景求解，\(u_p\) 是相对于背景的局部附加电流。下式同时给出 B1 与 B2。", "",
           r"\[\begin{aligned}"
           r"A_b&=I-\operatorname{diag}(m_b)G_0,\quad J_b=A_b^{-1}\operatorname{diag}(m_b)B,\quad E_b=B+G_0J_b,\quad R=Y-SJ_b,\\"
           r"u_p&=\(m_p-P_p^*m_b\)\odot(P_p^*E_b+P_p^*G_{k+i\alpha}P_pu_p),\quad R\simeq H_pu_p,\quad H_p=SA_b^{-1}P_p,\\"
           r"W_p&=\operatorname{qr}\{w_{p,j}\},\quad w_{p,j}=\arg\min_{b_{p,j}w=1}"
           r"\big(\|B_{\rm out}w\|^2/n+\eta\|w\|^2\big),\quad (E_b,R)\mapsto(E_bW_p,RW_p),\\"
           r"m_{\rm next}&=\Pi_{[0,6]}\left[m_b+0.7\sum_p P_p"
           r"\{a_p\odot\(m_p-P_p^*m_b\)\}\right],\quad \sum_p P_pa_p=\mathbf 1,\\"
           r"m_{\rm pick}&=\arg\min_{m\ {\rm paid}}\left[\|F_0(m)-Y\|_F^2/(2\|Y\|_F^2)+\mathcal R(m)\right]."
           r"\end{aligned}\]", "",
           "窗口边长 2λ，滑移 1.5λ，窗口交接用归一化正弦平方权。CIE 逐像素使用总材料分母 "
           r"\(1+\beta m_p\)，允许 \(m_p-P_p^*m_b\) 正负双向。B1 用原发射列，B2 用四个正交源组合。"
           "B1/B2 每扫的背景固定，整域原频状态合格后再刷新背景。"
           "前三次扫掠的虚损深度按窗口边长乘 α 取 1、0.25、0，随后保持无损。"
           r"精确局部 Green 是 \(P_p^*G_0A_b^{-1}P_p\)，主试验把它近似为有耗的自由空间窗内传播。"
           "原频背景照明和畸变辐射依旧由原方程计算。该选择使大网格可跑，也保留了窗外返回波的近似误差这一限制。"
           "原频评分正则项为 1e-4 的弱平滑加 TV。"
           " [窗口公式和正负扰动复核](ASTRA_DESIGN_B_ZH.md)", "",
           "虚拟照明沿用同频场的线性叠加。白噪声下薄 QR 让四列的协方差为 σ²I，"
           "保留的是原始发射方向的一部分。Xu 等的 FBE-CIE-I 引入低空间频率电流基；"
           "本轮 FBE-CIE 是同合同的空间带宽延拓实现，"
           "用同一实材料盒与原频资格来隔离频带机制。"
           " [Bevacqua 与 Isernia](https://arxiv.org/abs/2012.15252) · "
           "[Xu 等的 FBE-CIE-I](https://doi.org/10.1109/TMTT.2020.2978165) · "
           "[Zhong 等的多尺度差分 CIE](https://arxiv.org/abs/2211.15618)", "",
           "## 观测、盲法与时间", "",
           "细网格用不同格距、格心位移与面积求积生成单频复场，反演只读单份带噪训练复场。"
           "5% 与 10% 是同一件材料的配对视图。两级噪声、未见发射及未见接收角均由离线评分器单独处理。"
           "所有选择先按原始全矩阵物理目标封存，后评分真值。历史压力试验的 0/448 来自 "
           "8 个独立材料、64 个视图与 7 臂。该试验用较少角度，本轮特别提高角采样。"
           " [历史压力总表](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_tap_campaign_20261130/) · "
           "[观测和逐源生成审计](INPUT_PROTOCOL_ZH.md)", "",
           "| 方域 | 独立材料 | 反演 → 生成网格 | 发射 × 接收 | 2ka | 材料半峰直径 λ | 粗细网格端口差（中位 / 最大） | 每臂上限 |",
           "|---|---:|---|---:|---:|---:|---:|---:|"]
    for tier, side, tx, rx in zip(TIERS, (64,96,128), (40,56,76), (48,64,80), strict=True):
        group = subset(all_rows, electrical=tier, method="soft")
        lengths = [float(r["support_halfpeak_diameter_lambda"]) for r in extents if float(r["electrical"]) == tier]
        out.append(f"| {tier}λ | {len(lengths)} | {side}² → {2*side}² | {tx} × {rx} | "
                   f"{2*np.sqrt(2)*np.pi*tier:.2f} | {min(lengths):.2f}–{max(lengths):.2f} | "
                   f"{np.median([r['grid_gap'] for r in group]):.1%} / {max(r['grid_gap'] for r in group):.1%} | "
                   f"{frozen['wall_budget_sec'][str(tier)]} s |")
    dev = frozen["development_selection"]
    out.extend(["",
        f"4λ 开发先行，完成后开展 6λ 开发。按两个尺寸的开发观测原物理目标，全域 VL 冻结 "
        f"αL={frozen['global_loss_depth']}。局部定标在 6λ 对照比较共享剩余端口与独立提议，"
        f"两机制两件的平均相对收益为 {dev['shared_port_mean_gain']:.1%}，"
        f"正式选用{'共享剩余端口' if frozen['shared_port_residual'] else '每扫的同一原残差'}。"
        "第二个控制保持四列数目、用固定随机正交组合，损耗关闭与小秩背景返回控制也保留在开发表。"
        "运行采用零材料、统一盒与统一弱先验，无已知轮廓和多频延拓。"
        " [冻结参数](FROZEN.json) · [4λ 开发表](results/dev4.csv) · [6λ 开发表](results/dev6.csv)", "",
        f"正式反演在 **{seal['host']}** 的同一类处理器上按观测轮转五臂。"
        f"{schedule['workers']} 个单线程工作进程，Windows 处理器掩码 {schedule['core_mask']}。"
        f"稀疏预条件时的同一四阶九点 Helmholtz 因子可复用给每个发射与互易接收，"
        f"采用 {backend}，按原 VIE 每源残差 ≤{cfg['rtol']:.0e} 审计。"
        f"合格候选总数 {count['original_qualified_candidates']}，重新计算选择目标最大差 "
        f"{seal['max_recomputed_phi_difference']:.2g}。"
        f"实付 {count['total_cpu_s']:,.1f} CPU 秒、{count['sum_run_wall_s']:,.1f} 条目累计墙钟秒、"
        f"{count['total_fft_2d']:,} 次二维 FFT/IFFT，整批墙钟 {runtime['batch_wall_s']:,.1f} 秒。"
        f"候选原频计费包含未完成尝试。独立离线原频留出预测合格 {count['held_state_qualified']}/{seal_count}。"
        " [物理算子核查](physical_verification.json) · [端口结果和费用](results/metrics.csv)", "",
        "## 成像相变与配对比较", "",
        "高质量按材料 L2≤0.50 且半峰 IoU≥0.70。相变图每格显示两档噪声均达标的物体数/"
        "独立物体数，横轴是方域电尺寸，纵轴是材料峰值。", "",
        "![稳定成像相变图](figures/phase_boundary.png)", "",
        "| 方法 | 4λ 稳定 /5 | 6λ 稳定 /5 | 8λ 稳定 /6 | 全组材料 L2 | 内部 L2 | 空域 L2 | 半峰 IoU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for arm in PRIMARY:
        row = one(production, method=arm)
        rates = [one(by_scale, electrical=tier, method=arm)["stable"] for tier in TIERS]
        medians = [fmt(row[key]) for key in ("median_rel_l2", "median_int_l2", "median_bg_l2", "median_iou")]
        out.append("| " + " | ".join(map(str, [LABELS[arm], *rates, *medians])) + " |")
    out.extend(["",
        "连续指标先对同一对象的 5%、10% 取平均，再在对象间取中位。空域用真峰 10% 以下的格点，"
        "材料误差归一化见源码。端口误差保留复振幅和相位。", "",
        "| 方法 | 原物理训练 L2 | 未见发射 L2 | 未见发射和接收 L2 | CPU 秒 | 墙钟秒 | 2D 变换 |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for arm in PRIMARY:
        r = one(production, method=arm)
        out.append(f"| {LABELS[arm]} | {fmt(r['median_train_res'])} | "
                   f"{fmt(r['median_held_tx_error']) if 'median_held_tx_error' in r else '部分未合格，见逐行表'} | "
                   f"{fmt(r['median_held_tx_rx_error']) if 'median_held_tx_rx_error' in r else '部分未合格，见逐行表'} | "
                   f"{fmt(r['median_cpu_s'],1)} | {fmt(r['median_wall_s'],1)} | {r['median_fft_2d']:,.0f} |")
    out.extend(["",
        "下表给出在第三阶段内至少完成一次原频审计的观测数。"
        "它也反映大尺寸端口审计消耗，所有最终交付的材料都按原频重新正演。", "",
        "| 方法 | 4λ /10 | 6λ /10 | 8λ /12 |",
        "|---|---:|---:|---:|"])
    for arm in PRIMARY:
        reached = [sum(r["qualified_third_phase"] for r in
                       subset(all_rows, method=arm, electrical=tier)) for tier in TIERS]
        out.append(f"| {LABELS[arm]} | {reached[0]} | {reached[1]} | {reached[2]} |")
    out.extend(["",
        "![材料、端口与费用随尺寸变化](figures/accuracy_and_cost.png)", "",
        "| 方域 | 方法 | 该尺寸最强全局臂 | 材料 L2 配对中位差 | 材料胜数 | 内外同胜 | 独占稳定成功 |",
        "|---|---|---|---:|---:|---:|---:|"])
    for c in s["comparisons"]:
        if c["strongest_global"] and c["electrical"] in TIERS:
            out.append(f"| {c['electrical']}λ | {LABELS[c['arm']]} | {LABELS[c['reference']]} | "
                       f"{c['delta_l2']:+.4f} | {c['wins']}/{c['n']} | {c['int_bg_joint_wins']}/{c['n']} | "
                       f"{len(c['exclusive_stable'])} |")
    out.extend(["",
        "最强全局臂是在该尺寸离线按对象材料 L2 中位值决定的比较参照，线上每臂仍只用原始端口目标。"
        "另从支出最少的同组 CPU 截止处按原目标重选，查共享负载对结论的影响。", ""])
    for arm in ("b1", "b2"):
        cpu = [r for r in s["common_cpu_comparisons"] if r["arm"] == arm and r["strongest_global"]
               and r["electrical"] == "all"][0]
        p = one(production, method=arm)
        out.append(f"- {LABELS[arm]} 在共同 CPU 前缀相对 {LABELS[cpu['reference']]} 的材料中位差为 "
                   f"{cpu['delta_l2']:+.4f}。16 个对象总体稳定成功率的单侧精确 95% 上界为 "
                   f"{p['exact_one_sided95_hi']:.1%}，该概率口径须假设对象可交换。")
    best_l2 = min(r["rel_l2"] for r in all_rows)
    best_iou = max(r["iou"] for r in all_rows)
    matched_b1 = [q for q in s["comparisons"] if q["strongest_global"] and q["arm"] == "b1"]
    b2_rejected = []
    for path in sorted((RESULTS / "confirmation").glob("*_b2.json")):
        receipt = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
            maxima = np.max(arrays["candidates"], axis=1)
        b2_rejected.extend(r["phi"] for r in receipt["history"] if r["kind"] == "original_audit"
                           and r["qualified"] and maxima[r["candidate"]] > 0)
    if not s["half_trigger"]:
        out.extend(["",
            f"五种方法在任一噪声档都没有高质量结果。全表最好材料 L2 为 {best_l2:.3f}，最高半峰 IoU 为 {best_iou:.3f}，"
            "两个极值各自统计。B1 在 6λ 和 8λ 的正收益集中在内部，背景误差同时下降的对象为零。"
            "4λ 的 B1 总体分布中位值略低，按同一对象配对后中位差为 "
            f"{one(matched_b1, electrical=4)['delta_l2']:+.3f}。"
            "独立终审从封存的材料数组逐条复算全图 L2 与 IoU。 [独立终审](ASTRA_FINAL_B_ZH.md)", "",
            f"B2 的 {len(b2_rejected)} 个非零材料候选全部通过原频状态方程审计，"
            f"原选择目标范围仍为 {min(b2_rejected):.3f}–{max(b2_rejected):.3f}，高于空气初值的 0.500。"
            "因此 32 个观测均选回空气。8λ 的正式 B2 未能在上限内完成第三扫的资格，"
            "这一点限制了对完整无损续跑的归因。", ""])
        probe = RESULTS / "lossless_probe.md"
        if probe.exists():
            out.extend([probe.read_text(encoding="utf8").strip(), ""])
    figures = s["examples"]
    out.extend(["", "## 同色标实例", "",
        "所有图都使用同一对比度色标 [0,6]。下面三例依次为本地机制相对全局臂的最佳配对差、"
        "一件闭环、最高对比 8λ 中的一个大例。全部 16 件与两档噪声在图册逐张呈现。", "",
        "![独立材料的同色标盲成像](figures/same_color_examples.png)", "",
        "[32 个观测的同色标图册](figures/material_atlas.pdf) · [相变图 PDF](figures/phase_boundary.pdf)", ""])
    for name, level, context in ((figures["best_paired_material_delta"], .05, "最佳配对差"),
                                (figures["annulus"], .05, "闭环"),
                                (figures["high_contrast_8lambda"], .1, "高对比 8λ")):
        rr = subset(all_rows, object_id=name, noise_level=level)
        local = min((r for r in rr if r["method"] in PRIMARY[3:]), key=lambda x: x["rel_l2"])
        base = min((r for r in rr if r["method"] in PRIMARY[:3]), key=lambda x: x["rel_l2"])
        out.append(f"- **{context} {name}**，χ 峰值 {local['chi_peak']:.1f}，噪声 {level:.0%}。"
                   f"{LABELS[local['method']]} 材料、内部、空域、IoU 为 "
                   f"{local['rel_l2']:.3f} / {local['int_l2']:.3f} / {local['bg_l2']:.3f} / {local['iou']:.3f}，"
                   f"{LABELS[base['method']]} 为 {base['rel_l2']:.3f} / {base['int_l2']:.3f} / "
                   f"{base['bg_l2']:.3f} / {base['iou']:.3f}。原端口误差为 "
                   f"{local['train_res']:.3f} 与 {base['train_res']:.3f}，粗细网格差 {local['grid_gap']:.1%}。")
    out.extend(["", "## 聚焦是路径改造，窗外响应仍然存在", "",
        "用本轮 40、56、76 个发射角优化任意源权，中央 2λ 方窗可容纳的最大入射能量分别为 "
        "**53.3%、35.7%、26.9%**。正式四列权按半径 .75λ 聚焦，4λ、6λ、8λ 中央圈内占比分别 "
        "**31.85%、21.06%、15.78%**。8λ 要包住 80% 权重能量需要半径 **3.53λ**。"
        "短虚拟斑周围依旧有照明，强散射还会把窗外波带回总场。", "",
        r"单接收器源噪声方差为 \(\sigma^2\) 时，单虚拟源的方差为 \(\sigma^2\|w\|_2^2\)。"
        r"同点场幅下，相对匹配相位的标准差倍率 \(\sqrt{n_T}\|w\|_2\) 可以超过 1。"
        "白化后的投影信号只保留全阵列白化信号在该子空间的能量。"
        "在四件开发材料上，5%、10% 原噪声的投影 SNR 分别为约 26.0–29.8、20.0–23.8 dB，"
        "与条件功率计算相差最多 0.45 dB。8λ 曲线只使用公开几何。", "",
        "![聚焦半径和信噪比](figures/focus_snr.png)", "",
        "[聚焦原数据和曲线](figures/focus_snr_points.csv) · [数学与四列核查](ASTRA_DESIGN_B_ZH.md)", "",
        "## 相位回绕、模型误差和适用范围", "",
        "在 4λ 开发件 B_P01，沿真材料比例 t 的原频端口误差在空气点先上升，"
        "真值方向的初始导数在带噪细网、无噪细网、无噪粗网分别为 +1.257、+1.242、+1.188。"
        "六个固定源的稳定端口有 66/169 条在材料轴上越过一整圈，"
        "离散误差曲线在 t=.3 附近存在中途极小，流程选空气仍能取得更低的物理目标。"
        "6λ 的 B_P03、B_P04 在空气点真方向初导数分别为 −1.071、−2.772，"
        "但路径随后仍出现局部极值。粗网无噪声对照也保留了这些极值。"
        "这把相位障碍定位到具体材料方向，并表明它的初始符号会随材料变化。", "",
        "![全波相位展开与真材料轴的误差](figures/phase_wrap/heterogeneous_phase_diagnostic.png)", "",
        "在 B_P01 的独立有符号窗扰动中，精确背景窗口复原全端口改动的相对误差为 5.51e-11。"
        "保留精确背景收发，只用裸窗传播时端口改动误差为 4.23%，再加入局部虚损为 6.25%。"
        "另外，6λ 开发件 B_P03 在固定八个端口发射下，取消细格平移改变细网复场 1.08%，"
        "与粗格复场的差仍约 42%。这两条证据分别限定了局部算子近似和粗模型的解释范围。"
        "2λ 空气窗在峰值 χ=2.5–5 的均匀目标内部跨越约 3.7–4.9 个介质波长，"
        "而原始相位与窗外回波依然参与数据。", "",
        f"当前裁决约束的是本轮材料族、角度密度、噪声、零初值与实际时钟下的两套简化机制。"
        "作为历史尺度参照，方域约 2.67λ 的 Austria 半环在全域 VL 的档案分数为材料 L2 0.316、IoU 0.824。"
        "历史对象、设备与观测合同不同，本轮两条局部机制的有效上限仍须按上述独立盲测计。"
        " [相位重放](PHASE_WRAP_DIAGNOSTIC_ZH.md) · [细格平移控制](P03_UNSHIFT_DIAGNOSTIC.json) · "
        "[共同 CPU 前缀](results/common_cpu_scores.csv)", "",
        "## 复现与交接", "",
        "[逐观测评分与实际费用](results/metrics.csv) · [按对象统计](results/summary.json) · "
        "[原频选点封存](results/confirmation/SEALED_PREDICTIONS.json) · [复现入口](REPRODUCE_ZH.md) · "
        "[交接](TASK_RESUME.md) · "
        "[封存数组与实际在线观测](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/track-b-single-frequency-20261130)", ""])
    (HERE / "REPORT_B_ZH.md").write_text("\n".join(out), encoding="utf8")


if __name__ == "__main__":
    main()
