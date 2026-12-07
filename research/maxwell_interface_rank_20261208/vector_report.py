"""Assemble results and the sigma budget from all sealed 3-D arms."""

import json
from pathlib import Path

from scipy.stats import chi2, ncx2

from vector_data import OUT


HERE=Path(__file__).resolve().parent
GROUPS=("port","freq")
LABELS=("球","圆角非球","非球薄壳","连续弱背景与强核")
METHODS={('voxel','repeat'):"体素／等扫",('voxel','new'):"体素／OED",
         ('trace','repeat'):"共享迹／等扫",('trace','new'):"共享迹／OED",('tv','new'):"像素 DBIM＋TV／OED"}


def display(pair):
    return ' / '.join(f"{v:.3f}" if v is not None else "—" for v in pair)


def pair(row,key):
    return [row['observations'][name].get(key) for name in GROUPS]


def main():
    data=OUT/'vector_scores'
    table=json.loads((data/'vector_scores.json').read_text())
    assert len(table)==20
    threshold=chi2.ppf(.95,20)
    for row in table:
        for group in row['observations'].values():
            group['pass_probability_conditional_on_reference']=float(ncx2.cdf(threshold,20,20*group['clean']**2))
    keys=list(dict.fromkeys(q['identity'] for q in table))
    names=dict(zip(keys,LABELS))
    s=["# 三维全矢量盲测复波与偏差账本", "",
       "四件独立母体各用同一份带噪合法块。所有预测封存后才读两份独立评分波。",
       "真值引擎为解析 Mie、独立笛卡尔电／磁偶极及独立的连续径向 Maxwell。每组十个复条目。",
       "噪声是功率波的 proper 复高斯，复 RMS 为 2e−4，参考面理想固定。增采组是 389.73 MHz，"
       "对照组是在原设置重测一次，两组各再计 8 发。", "",
       "## 逐臂真实评分", "",
       "| 母体 | 前端／采集 | 材料相对 L2 | 拟合复 RMS | 独立角／第三频（σ） | 共同高阶重解（σ） | 拟合墙钟 s |",
       "|---|---|---:|---:|---:|---:|---:|"]
    for r in table:
        label=names[r['identity']]
        method=METHODS[(r['front'],r['acquisition'])]
        s.append(f"| {label} | {method} | {r['material']:.4f} | {r['fit_sigma']:.3f} | "
                 f"{display(pair(r,'noisy'))} | {display(pair(r,'common_noisy'))} | {r['fit_seconds']:.2f} |")
    s+=["","共享迹与体素的共同重解评价同一冻结的连续材料，采用高阶未栅格化界面。"
        "独立笛卡尔偶极再重解另记在机器表。像素控制的共同重解用 36³ 同体积细化。",
        "CPU 与其他付费任务并发。墙钟是实账，因子化和 Green RHS、迹 RHS 留在结果字段。", "",
        "## 严格双门计数与误差预算",""]
    for k,v in METHODS.items():
        group=[r for r in table if (r['front'],r['acquisition'])==k]
        native=sum(r['pass_both'] for r in group)
        engineering=sum(r['three_both'] for r in group)
        revised=sum(max(pair(r,'common_noisy'))<=1.25320455 for r in group)
        s.append(f"- {v} 为 {native}/4 严格双门，{engineering}/4 工程 3σ 双门，高阶复核 {revised}/4 严格双门。")
    s+=["","下面对主共享迹每臂保留清洁偏差及三项预算。共同状态下的清洁偏差包含估计误差和材料图外误差。"
        "参考差是同一连续真材料的两独立精度级估计，非认证上界。首次评分前未使用这些列。","",
        "| 母体／臂 | 实际噪声 | 原生清洁偏差 | 原生到高阶 | 高阶清洁偏差 | 独立参考差 | 记录的三项和 | 条件过门概率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        if r['front']!='trace':
            continue
        label=names[r['identity']]+"／"+("等扫" if r['acquisition']=='repeat' else "OED")
        s.append("| "+label+" | "+" | ".join(display(pair(r,k)) for k in
                 ('noise_rms','clean','native_vs_common','common_clean','independent_reference_difference',
                  'bound_conditional_empirical','pass_probability_conditional_on_reference'))+" |")
    s+=["","用三项和做 90% 覆盖检查需要参考误差的真正上界。若直接比较的是已知真均值、噪声独立，"
        "记录的清洁总偏差可直接代入非中心卡方。工程 3σ、统计 1.253σ 与 90% 覆盖三条线各自裁决。","",
        "独立偶极相对共同重解的差、独立重解后的噪声残差、真实材料内部／背景误差保留在 "
        "[逐行 JSON](vector_scores.json)，原复数数组见[复现包](REPRODUCE_ZH.md)。","",
        "![真实留出与对照](vector_heldout.png)","",
        "三正交切面：[强球](vector_cuts_01.png) · [圆角非球](vector_cuts_02.png) · "
        "[薄壳](vector_cuts_03.png) · [连续弱背景与强核](vector_cuts_04.png)。",""]
    (HERE/'VECTOR_ZH.md').write_text("\n".join(s))
    patch=["| 维度 | 独立对象 | 完成的主臂 | 数值入口 |","|---|---:|---:|---|",
           "| TE | 4 | 24 | [逐物体、双留出、FVM 复核](te_REPORT_ZH.md) |",
           "| 3D | 4 | 20 | [逐物体、双留出、误差预算](VECTOR_ZH.md) |"]
    path=HERE/'REPORT_ZH.md'
    body=path.read_text()
    if '<!-- SCORES_INSERT -->' in body:
        path.write_text(body.replace('<!-- SCORES_INSERT -->','\n'.join(patch)))
    (HERE/'vector_scores.json').write_text(json.dumps(table,indent=2,allow_nan=False)+'\n')
    (HERE/'vector_scores.csv').write_text((data/'vector_scores.csv').read_text())


if __name__=="__main__":
    main()
