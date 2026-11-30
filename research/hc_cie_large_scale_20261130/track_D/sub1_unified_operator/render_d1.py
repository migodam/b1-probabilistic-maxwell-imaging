"""Render the paired D1 paper figures and Chinese report."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND","Agg")
from run_d1 import ROOT,STAGE
from inventory import inp,load_archive,old_prediction,read
from score_d1 import OLD_METHOD,prediction_file

import numpy as np
from matplotlib import pyplot as plt

ARMS=(OLD_METHOD,"continuous","zero")
LABELS={OLD_METHOD:"Archived router","continuous":"Continuous dose","zero":"Zero dose"}
GROUPS={"native96":"96 件原观测","matched_full_half":"96 件满/半配平",
        "native_R13_R14":"R13/R14 原 72 件，同 300 更新",
        "native_R13":"R13","native_R14":"R14","native_SRAP_full":"SRAP 满环",
        "native_SRAP_half":"SRAP 半环","SRAP_all_layouts":"SRAP 六阵列",
        "SRAP_pw120":"SRAP 120°","SRAP_ls_arc":"SRAP 柱源弧阵","SRAP_ls_line_opposite":"SRAP 对侧线",
        "SRAP_ls_line_same":"SRAP 同侧线","Austria6":"Austria 六条件",
        "noise_all":"噪声扫描","noise_05":"5%","noise_10":"10%","noise_20":"20%","noise_30":"30%",
        "Fresnel_2001_balanced":"Fresnel 2001 配平","Fresnel_2005_balanced":"Fresnel 2005 配平",
        "Fresnel_2005_original":"Fresnel 2005 原六组"}


def fmt(x):
    return "—" if x is None or x=="" else f"{float(x):.4g}"


def interval(d):
    ci=d["delta_boot95"]
    return fmt(d["delta_mean"])+(f" [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else "")


def save_plot(fig,path):
    fig.savefig(path,dpi=160,bbox_inches="tight")
    plt.close(fig)


def plot_dose(rows, dest):
    rows=[r for r in rows if r["arm"]=="continuous" and r["alias"]=="False" and r["status"]=="SCORED"]
    groups=defaultdict(list)
    for r in rows:
        k=r["observation_id"]
        family=("Fresnel" if r["measured"]=="True" else "Austria" if k.startswith("austria_")
                else "R13/R14" if k.startswith(("r13_","r14_")) else "SRAP")
        groups[family].append(r)
    fig,axs=plt.subplots(1,2,figsize=(10.5,4),layout="constrained")
    for family, items in groups.items():
        d=[float(r["applied_optical_depth"]) for r in items]
        axs[0].scatter([float(r["k0L"]) for r in items],d,label=family,alpha=.55,s=16)
        axs[1].scatter([float(r["visibility"]) for r in items],d,label=family,alpha=.55,s=16)
    for ax,x in zip(axs,("Electrical size kL","Born observability factor")):
        ax.set_xlabel(x)
        ax.set_ylabel("Initial dose alpha L")
        ax.legend()
    save_plot(fig,dest/"dose.png")


def plot_differences(report,dest):
    labels=("native96","matched_full_half","native_R13","native_R14","native_SRAP_full",
            "native_SRAP_half","SRAP_all_layouts","SRAP_pw120","SRAP_ls_arc",
            "SRAP_ls_line_opposite","SRAP_ls_line_same","Austria6","noise_all")
    short=("Native 96","Matched 96","R13","R14","SRAP full","SRAP half","SRAP six arrays",
           "SRAP 120 deg","SRAP line-source arc","SRAP opposite line","SRAP same line",
           "Austria six","Noise scan")
    fig,axs=plt.subplots(1,2,figsize=(10.4,5.4),sharey=True,layout="constrained")
    for ax,com,title in zip(axs,("continuous_vs_old_router","continuous_vs_zero"),
                           ("Continuous minus archived router","Continuous minus zero dose")):
        for j,label in enumerate(labels):
            v=report["pairs"][com][label].get("rel_l2")
            if v is None:
                continue
            x=v["delta_mean"]
            bounds=v["delta_boot95"]
            if bounds:
                ax.hlines(j,*bounds,colors="#33526d",linewidth=1.5)
            ax.plot(x,j,"o",color="#ad432b",markersize=5)
        ax.axvline(0.,color="black",linewidth=.6)
        ax.set_yticks(range(len(short)),short)
        ax.set_xlabel("Object-paired full-map L2 difference")
        ax.set_title(title,fontsize=9)
    axs[0].invert_yaxis()
    save_plot(fig,dest/"paired_material.png")


def plot_mask_scale(cases,dest):
    fig,axs=plt.subplots(2,3,figsize=(10.5,5.2),layout="constrained")
    labels=("Fisher observability", "Born field power ratio", "Initial dose alpha L")
    metrics=("visibility","born_field_power_ratio","alpha_L")
    for j,case in enumerate(cases):
        for ax,label,metric in zip(axs[j],labels,metrics,strict=True):
            for name,arm in case["arms"].items():
                values=list(arm["fixed_work_sigma"].values())
                ax.plot([q["sigma_work"] for q in values],[q[metric] for q in values],
                        marker="o",label=f"{name} ({arm['receiver_arc_deg']:.0f} deg)")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(label,fontsize=9)
            ax.set_xlabel("Common working noise scale")
        axs[j,0].set_ylabel("Fresnel 2001" if j==0 else "Fresnel 2005")
        axs[j,2].legend(fontsize=7)
    save_plot(fig,dest/"mask_scale.png")


def maps(key, archive, manifest, predictions):
    canonical=manifest["observations"][key].get("stored_as",key)
    paths=(old_prediction(archive[key],canonical),
           *(prediction_file(predictions,canonical,a) for a in ARMS[1:]))
    values=[]
    for path in paths:
        if not path.is_file():
            values.append(None)
            continue
        with np.load(path,allow_pickle=False) as z:
            field=z["material"]
            side=int(round(np.sqrt(len(field))))
            values.append(field.reshape(side,side))
    if manifest["observations"][key]["measured"]:
        truth=None
    else:
        truth=inp.load_truth(key).reshape(values[0].shape)
    return [truth,*values]


def plot_materials(keys,archive,manifest,predictions,lookup,path):
    fig,axs=plt.subplots(len(keys),4,figsize=(9.3,2.12*len(keys)),layout="constrained",squeeze=False)
    for j,key in enumerate(keys):
        row=lookup[key]
        values=maps(key,archive,manifest,predictions)
        max_value=max(float(v.max()) for v in values if v is not None)
        min_value=min(float(v.min()) for v in values if v is not None)
        min_value=min(0.,min_value)
        for i,x in enumerate(values):
            at=axs[j,i]
            if x is not None:
                im=at.imshow(x,cmap="inferno",vmin=min_value,vmax=max(max_value,1e-9),
                             origin="lower",interpolation="nearest")
            elif i==0:
                at.text(.5,.5,"Fresnel measurement",ha="center",va="center",transform=at.transAxes,fontsize=8)
            else:
                at.text(.5,.5,"Numerical failure",ha="center",va="center",transform=at.transAxes,fontsize=8)
            if i==0:
                at.set_ylabel(key.replace("__","\n"),fontsize=6.5)
                if x is not None:
                    at.set_title("Ground-truth contrast",fontsize=8)
            else:
                q=row.get(ARMS[i-1],{})
                metric="held_source_primary" if values[0] is None else "rel_l2"
                at.set_title(LABELS[ARMS[i-1]]+"  "+fmt(q.get(metric)),fontsize=8)
            at.set_xticks([])
            at.set_yticks([])
        fig.colorbar(im,ax=axs[j,:],shrink=.7,label="Contrast")
    save_plot(fig,path)


def plot_heldouts(keys, lookup, results, figures):
    fig,axs=plt.subplots(4,4,figsize=(11.3,8.0),layout="constrained",squeeze=False)
    for row,(name,key,split) in enumerate((name,key,split) for name,key in keys for split in ("source","receiver")):
        held=inp.load_heldout(key,split)
        files=[STAGE/"results/heldout_predictions"/f"{key}__avl_repaired__cuda_graph.npz"]
        files.extend((results/"heldout_predictions"/f"{key}__{arm}.npz") for arm in ARMS[1:])
        reference=np.max(abs(held.Y[held.mask]))
        matrices=[abs(held.Y)/reference]
        for arm,path in zip(ARMS,files,strict=True):
            with np.load(path,allow_pickle=False) as a:
                if not np.array_equal(a[f"{split}_mask"],held.mask):
                    raise RuntimeError(f"test mask differs from actual ports for {path}")
                delta=a[f"{split}_pred"]-held.Y
            relative=np.linalg.norm(delta[held.mask])/np.linalg.norm(held.Y[held.mask])
            metric="held_source_primary" if split=="source" else "held_receiver_res"
            if not np.isclose(relative,float(lookup[key][arm][metric]),rtol=5e-9,atol=1e-10):
                raise RuntimeError("scored actual-port discrepancy")
            matrices.append(abs(delta)/reference)
        upper=max(np.max(q[held.mask]) for q in matrices)
        for column,q in enumerate(matrices):
            ax=axs[row,column]
            im=ax.imshow(np.ma.masked_where(~held.mask,q),cmap="magma",vmin=0,vmax=upper,
                         origin="lower",interpolation="nearest",aspect="auto")
            if column==0:
                ax.set_ylabel(f"{name}\nUnseen {split}",fontsize=8)
                ax.set_title("Measured amplitude",fontsize=8)
            else:
                ax.set_title(LABELS[ARMS[column-1]]+" error",fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(im,ax=axs[row,:],label="Norm. magnitude")
    fig.supxlabel("Transmitters by column and receivers by row")
    save_plot(fig,figures/"heldout_ports.png")


def report_text(stats, rows, out):
    hold=stats["coverage"]
    qual=stats["quality"]["native96"]
    allpairs=stats["pairs"]
    a=allpairs["continuous_vs_old_router"]["native96"]["rel_l2"]
    ab=allpairs["continuous_vs_zero"]["native96"]["rel_l2"]
    oldhist=read(ROOT/"OBSERVATION_SUMMARY.json")
    old_branch=oldhist["old_branches"]
    with (ROOT/"OBSERVATION_LEDGER.csv").open(encoding="utf-8",newline="") as stream:
        historical_ledger=[r for r in csv.DictReader(stream) if r["alias"]=="False"]
    tests=read(ROOT/"qualification/PROJECTION_CHECK.json")
    s_error=max(x["maximum_woodbury_direct_error"] for x in tests)
    p_error=max(x["fp32_vs_fp64_relative_error"] for x in tests)
    qualified=read(ROOT/"qualification/PROXIMAL_CUDA.json")
    q_steps=[step for trial in qualified for step in trial["tests"]]
    assert all(q["qualifies"] for q in q_steps)
    q_range=max(max(q["result_fp32_vs_fp64"],q["field_fp32_vs_fp64"]) for q in q_steps)
    q_residual=max(q["gradient_fp32_relative"] for q in q_steps)
    dose_values=np.array([float(r["applied_optical_depth"]) for r in rows
                          if r["arm"]=="continuous" and r["alias"]=="False" and r["status"]=="SCORED"])
    mask_diagnostics=read(ROOT/"MASK_GEOMETRY_DIAGNOSTIC.json")
    row_lookup={(r["observation_id"],r["arm"]):r for r in rows if r["status"]=="SCORED"}
    old_gate=read(STAGE/"results/repair06_stage1_gate.json")
    lines=[
        "# D1 单一连续虚损的三臂消融",
        "",
        f"96 件原观测按物体配对，新连续算子相对旧路由的全图 L2 差为 {interval(a)}，"
        f"相对完全同实现的零剂量为 {interval(ab)}。负差表示连续算子误差较低。"
        "本轮冻结实现未达到替代旧路由所需的成像表现。",
        "",
        f"共 {hold['observation_ids']} 个归档 ID、{hold['physical_observations']} 个不同观测。"
        f"封存 {hold['new_predictions']} 个新预测和 {hold['failed_predictions']} 个最终计算失败。"
        f"离线评分失败 {hold['failed_scoring']} 个。",
        "96 件由 R13 48 件、R14 24 件与 SRAP 24 件组成。Austria 六条件为同一几何族，"
        "噪声组 16 个条件有两个物体簇。SRAP 六阵列共 72 条原观测。"
        "Fresnel 2001 是两件实物的四条 2 GHz 配平观测。2005 是三件实物的六条原观测及十二条配平观测，"
        "频率和连续/交错布局按实物聚合。母材料和历史评分均已曝光，"
        "本次反演进程只接收训练读数与公开仪器算子。",
        "",
        "## 方法与对照",
        "",
        f"旧 `avl_repaired` 按原源码辨识实际分支。去别名后原频 DR {old_branch['lossless_DR']}，"
        f"封顶 CIE {old_branch['capped_CIE']}，无损 Hard-CIE {old_branch['lossless_Hard_CIE']}。"
        "旧版在 $0<\\lVert\\mathrm{FFT}(G_0)\\rVert_\\infty<\\beta_0$ 且反演格点数 ≤2304 时"
        "执行原频 DR，数据球半径由训练接收谱尾部估计。"
        "其余走三阶段 CIE。计算虚拟接收入射被真实发射张成空间覆盖的能量比 c，"
        "以及实际逐源接收块的保留奇异值稳定比 s，按 $(1-c)s^2\\ge0.5$ 保留硬锁并关闭剂量。"
        "其余 CIE 用历史电尺寸窗和 DPCS 实材料读出来限制虚拟吸收。",
        "旧源码含尾球不可达回退，实际归档逐 ID 另外登记。Fresnel 六条经典观测均为无损 Hard，"
        "2001 配平观测实际走原频 DR。",
        "",
        "新算法仅用同一组实盒材料投影和软数据近端。"
        "对开放收发边构造白化实 Born 矩阵 A，在 25 个固定实余弦模态上令 F=AᵀA。"
        "可观测因子为 det(F)/det(I+F)，岭解诱导的一阶内场扰动相对功率为 u。"
        "将两因子与电尺寸窗组合，得",
        "",
        "```text",
        "alpha0 L = det(F)/det(I+F) * u/(1+u) * (kL)^2/((kL)^2+(2*pi)^2) / (1+(kL/17)^10)",
        "```",
        "",
        "剂量随小尺寸、低加载和任一所测方向退化而平滑趋零。电尺寸窗也限制极大尺寸的剂量。"
        "有限 25 方向的弱可观测不等同于未知物体自身的全波遮挡证书。"
        "额定剂量分三阶段取 1、1/4、0，零剂量对照在同一实现乘 0。"
        "原频 Toeplitz 核只对传播滞后乘指数衰减，入射、接收及自项保留原物理。"
        "统一算法的两个投影均由实际掩码和公开盒给定。独立真值和留出始终在封预测后读取。",
        "",
        f"连续臂起始剂量的最小值、中位数、最大值为 {fmt(dose_values.min())}、"
        f"{fmt(np.median(dose_values))}、{fmt(dose_values.max())}。"
        "固定数据且单独减小接收算子增益的诊断显示，在中等衰减时岭模型会把同一读数解释为更强的内部加载。"
        "例如 Fresnel 2001 的初始剂量先从 0.070 升至 0.496，再随接收算子趋零而归零。"
        "共同重标定接收、数据及噪声坐标则保持剂量。两种干预仅使用公开算子和训练读数。",
        "",
        "固定相对惩罚 $w=\\sqrt{2\\lVert B\\rVert^2/M}/\\sigma_w$ 对实际端口施加软近端。"
        "在缩放流 x=J/6 的坐标下，"
        "对公开入射 b、反射点 (p,q) 及 Gα 求解",
        "",
        "```text",
        "min_x ||x-p||² + ||b+6 Gα x-q||² + ||w(6 S x-Y)||²",
        "```",
        "",
        "对 $H=I+(6G_\\alpha)^*(6G_\\alpha)=LL^*$，先在双精度中预计算法向分解和"
        "三角白化后各接收块的薄 SVD。"
        "由 $L^{-1}T^*=U\\Sigma V^*$ 及 $z=L^{-1}[p+(6G_\\alpha)^*(q-b)]$，"
        "在旋转坐标用 $z+U[(\\Sigma/(1+\\Sigma^2))V^*y-(\\Sigma^2/(1+\\Sigma^2))U^*z]$，"
        "随后以 $L^{-*}$ 左乘得到流。这里 T、y 是实际接收和数据乘同一权后的量。"
        "整个仿射近端在双精度内执行，场和流回到公共迭代状态时才舍入为单精度。"
        "双精度搭建和各次近端计入现场费用。",
        "同一设备调度为三段各 100 次，"
        "每 50 次按原频全波和共同 smooth/TV 目标核查。最小合格目标选点，另保存末点。"
        "旧路由的 DR 分支做 300 次，CIE 分支做 900 次且有不同更新及前端投影。"
        "旧 DR 材料档保留原频目标选点和末点，CIE 另保留第 0 段材料。"
        "归档逐次原频评分仍在，按任意时间截点复算材料或留出误差需要当时未保存的材料。"
        "旧组沿用原点选取及实际已付时间。新组独立保留全部审计材料检查点、原频目标及墙钟。",
        "新旧差属于完整方案差，下表的连续对零剂量才隔离虚损增量。",
        f"两个公开资格点上，Woodbury 与直接 fp64 法方程的最大相对差为 {s_error:.2e}，"
        f"混合精度与完全 fp64 投影的最大相对差为 {p_error:.2e}。零剂量核与原频核逐元素相等。",
        f"XINAN 对四病例、两剂量的公共资格共 {len(q_steps)}/{len(q_steps)} 通过。"
        f"最大混合精度场流差为 {q_range:.2e}，最大相对近端梯度为 {q_residual:.2e}。"
        "改写公开场景标签的 9 步资格输出逐元素一致。当仅余 8 条复读数时，25 方向行列式及剂量均为零。",
        "",
        "| 96 件原观测，高质量门 | 材料数 | 高质量 | 失控 |",
        "|---|---:|---:|---:|",
    ]
    for arm in ARMS:
        q=qual[arm]
        lines.append(f"| {LABELS[arm]} | {q['objects']} | {q['high_quality']} | {q['runaway']} |")
    lines.extend(["","先按物体平均连续误差与 IoU，高质量为 L2≤0.5 且 IoU≥0.7，失控为 L2>1.5。",
                  "",
                  "## 等复读数掩码的剂量诊断",
                  "",
                  "同一件公开训练原场内保留原发射列，每源留下相同读数。"
                  "集中掩码取最短共同覆盖弧，分散掩码取原合法接收的等序分位。"
                  "2001 的发收半径不同。2005 从已去互易的配平训练档取子集。"
                  "噪声的公共参考取原接收谱尾估计与两子集工作下限的较大值。"
                  "试验保持原复场样本，工作尺度两臂同步倍增。",
                  "",
                  "| 归档 | 子掩码 | 复读数 | 接收覆盖弧 | 公共工作噪声 | O | u | 初始剂量 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for d,name in zip(mask_diagnostics,("2001 单柱","2005 Twin 8 GHz"),strict=True):
        for arm,label in (("concentrated","集中"),("dispersed","分散")):
            item=d["arms"][arm]
            fit=item["fixed_work_sigma"]["1"]
            lines.append(f"| {name} | {label} | {item['training_channels']} | "
                         f"{item['receiver_arc_deg']:.0f}° | {fmt(fit['sigma_work'])} | "
                         f"{fmt(fit['visibility'])} | {fmt(fit['born_field_power_ratio'])} | "
                         f"{fmt(fit['alpha_L'])} |")
    lines.extend(["",
                  "2001 分散布局提高 O，加载下降令公共噪声参考下的剂量略减。"
                  "共同把工作尺度加倍后，两布局剂量顺序反转。2005 中集中掩码的岭加载极端偏大，"
                  "但较弱的 25 方向覆盖压低了剂量。这些剂量都受电尺寸窗约束。"
                  "该诊断只涉及归档观测上的局部 Born 量，未增加预测或外推真实物体遮挡程度。",
                  "",
                  "[工作噪声敏感性图](results/figures/mask_scale.png) · "
                  "[逐脉冲实际掩码与谱代理](MASK_GEOMETRY_DIAGNOSTIC.json)",
                  "",
                  "## 配对差和不确定性","",
                  "连续减对照，误差负值为改善。区间按独立物体配对重采样 10,000 次。"
                  "单物体缺少统计自由度；两三件的区间只描述现有样本。多亚组区间未作多重比较校正。",
                  "",
                  "| 条件 | 指标 | 观测/物体 | 连续−旧路由，95% CI | 连续−零剂量，95% CI | 剂量胜/负/平 |",
                  "|---|---|---:|---:|---:|---:|"])
    for group,label in GROUPS.items():
        keys=("held_source_primary","held_receiver_res") if group.startswith("Fresnel") else ("rel_l2",)
        for key in keys:
            l=allpairs["continuous_vs_old_router"][group].get(key)
            r=allpairs["continuous_vs_zero"][group].get(key)
            if l and r:
                lines.append(f"| {label} | {key} | {r['observations']}/{r['objects']} | {interval(l)} | "
                             f"{interval(r)} | {r['wins']}/{r['losses']}/{r['ties']} |")
    native=allpairs["continuous_vs_zero"]["native96"]
    r13_14=allpairs["continuous_vs_zero"]["native_R13_R14"]
    lines.extend(["",
                  f"纯剂量在原 96 件上的背景 L2 差为 {interval(native['bg_l2'])}，"
                  f"IoU 差为 {interval(native['iou'])}。在同 300 步的 R13/R14 原 72 件，"
                  f"内部材料误差差为 {interval(r13_14['int_l2'])}。"
                  "背景范数的减小伴随重叠和目标内部的损失。对侧线的全图误差上升，"
                  "原六个 Fresnel 的去互易源误差按三个对象平均也有小幅上升。",
                  "",
                  "表内完整条件、内部与背景误差、IoU、原频训练误差和单件差值见 `results/PAIRED.json`。"
                  "六条经典实测优先采用去互易的留出源；16 条配平实测使用两类真实留出。"
                  "没有真值材料图的实物只用预测复场进行定量比较。",
                  "",
                  "## Austria 六个重复条件","",
                  "| 观测 | 旧路由 L2 | 连续 L2 | 零剂量 L2 | 原阶段门 |",
                  "|---|---:|---:|---:|---:|"])
    quality_counts=defaultdict(int)
    for j, gate in enumerate(old_gate["austria"]):
        key=gate["obs_key"]
        margin=gate["threshold"]
        values=[row_lookup.get((key,arm),{}).get("rel_l2") for arm in ARMS]
        for arm,val in zip(ARMS,values,strict=True):
            if val and (float(val)<margin if j<2 else float(val)<=margin):
                quality_counts[arm]+=1
        lines.append("| "+" | ".join([key,*map(fmt,values),fmt(margin)])+" |")
    lines.extend(["",
                  f"按原门计数，旧路由 {quality_counts[OLD_METHOD]}/6、连续 {quality_counts['continuous']}/6、"
                  f"零剂量 {quality_counts['zero']}/6。前两条件用严格小于。全部属于同一几何族。",
                  "",
                  "## 逐实测观测","",
                  "单元顺序为旧路由 / 连续 / 零剂量。原六组的接收留出在本合同中缺失。",
                  "",
                  "| 归档 ID | 未见源相对复场误差 | 未见接收相对复场误差 |",
                  "|---|---:|---:|"])
    for key in inp.FRESNEL_2001_IDS+inp.FRESNEL_2005_IDS+inp.FRESNEL_2005_BALANCED_IDS:
        cells=[]
        for metric in ("held_source_primary","held_receiver_res"):
            cells.append(" / ".join(fmt(row_lookup.get((key,arm),{}).get(metric)) for arm in ARMS))
        lines.append("| "+" | ".join([key,*cells])+" |")
    lines.extend(["",
                  "旧闸门的原六条 Fresnel 指标另按原合同保留完整原留出源，包含少数反向重复。",
                  "",
                  "| 方法 | 旧口径源留出中位误差 | Twin 6 源误差 |",
                  "|---|---:|---:|"])
    for arm in ARMS:
        scores=[row_lookup.get((k,arm),{}).get("held_source_res") for k in inp.FRESNEL_2005_IDS]
        med=np.median(list(map(float,scores))) if all(scores) else None
        lines.append(f"| {LABELS[arm]} | {fmt(med)} | {fmt(scores[1])} |")
    lines.extend([
                  "",
                  "## 原图与端口复核","",
                  "材料图首两行分别取新两臂全图 L2 差最负和最正的归档条件。"
                  "SRAP 020 半环的剂量增量让全图 L2 由 4.447 减至 1.000，因为原频审计改选了空气初值。"
                  "Austria 3.5 半环在 30% 噪声时则从空气选点换成接近材料上界的伪影，L2 从 1.000 升到 3.599。"
                  "Austria 7 的两种新图都出现强背景斑块，旧图保留主要环体。"
                  "相同色标显示低误差方向上的变化也可能只是压掉背景。"
                  "R13 0044 在三个臂分别得 1.104、1.084、1.110 的全图 L2，"
                  "连续臂小幅改善了全图误差，和旧臂相比 IoU 仍由 0.269 下降至 0.236。",
                  "",
                  "16 条配平 Fresnel 的两个新臂均按原频目标选回零材料。两种留出的新预测均为零散射，"
                  "相对复场误差同时为 1。端口图用各实际留出矩阵的最大实测幅值归一，保留原合法读数掩码。",
                  "",
                  "[实际留出复场的逐端口误差图](results/figures/heldout_ports.png)",
                  "",
                  "## 同机实付成本","",
                  "| 方案 | 不同观测 | 合计 CPU 秒 | 合计墙钟秒 | 墙钟中位数 | 原频合格/失败审计 | 总更新 | 选回初值 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        c=stats["cost"][arm]
        lines.append(f"| {LABELS[arm]} | {c['count']} | {fmt(c['CPU_s'])} | {fmt(c['wall_s'])} | "
                     f"{fmt(c['wall_median_s'])} | {int(c['qualified_audits'])}/{int(c['failed_audits'])} | "
                     f"{int(c['updates'])} | {c['no_progress']} |")
    lines.extend(["",
                  "| 旧路由实际分支 | 不同观测 | 每例更新 | 实际复精度 | 合计墙钟秒 | 墙钟中位秒 |",
                  "|---|---:|---:|---|---:|---:|"])
    for name in ("lossless_DR","capped_CIE","lossless_Hard_CIE"):
        group=[r for r in historical_ledger if r["old_data_regime"]==name]
        steps=" / ".join(sorted({r["old_updates"] for r in group}))
        dtypes=" / ".join(sorted({r["old_actual_dtype"] for r in group}))
        wall=[float(r["old_wall_s"]) for r in group]
        lines.append(f"| {name} | {len(group)} | {steps} | {dtypes} | "
                     f"{fmt(sum(wall))} | {fmt(np.median(wall))} |")
    lines.extend(["","历史和新均使用 XINAN 同一设备，各自实际并发与精度见原回执。"
                  "新两臂的公共迭代状态为 complex64，仿射近端为 complex128。"
                  "DR 与 CIE 的一次更新代表不同的算子工作。"
                  "历史主表墙钟取原实付记录，新主表取设备上下文到完整选点返回的墙钟。"
                  "共同输入读取与预测落盘另有收据。12:30（SGT）主线程检查到 XINAN 同时还有两个任务的 GPU 上下文。"
                  "这些墙钟反映实际过程开支。隔离速度比需要同负载、同工作合同的计时。",
                  f"新组连续与零剂量的投影器搭建合计分别是 "
                  f"{fmt(stats['cost']['continuous']['projection_setup_wall_s'])} 和 "
                  f"{fmt(stats['cost']['zero']['projection_setup_wall_s'])} 墙钟秒。各自实际的双精度接收 "
                  f"SVD 次数为 {stats['cost']['continuous']['receiver_fp64_svd']} 和 "
                  f"{stats['cost']['zero']['receiver_fp64_svd']}。",
                  "",
                  "[冻结](FREEZE_D1_ZH.md) · [复现](REPRODUCE_D1_ZH.md) · "
                  "[XINAN 近端资格](qualification/PROXIMAL_CUDA.json) · [同机负载记录](CONCURRENCY_NOTE_ZH.md) · "
                  "[原观测配对账](OBSERVATION_LEDGER.csv) · [全部评分](results/SCORES.csv) · "
                  "[配对置信区间](results/PAIRED.json) · [逐物体差值](results/PAIRED_OBJECTS.csv) · "
                  "[主队列和失格尝试费用](results/EXECUTION_LEDGER.json) · "
                  "[剂量图](results/figures/dose.png) · "
                  "[配对图](results/figures/paired_material.png) · [材料和实物同色标图](results/figures/materials.png)",
                  ""])
    out.write_text("\n".join(lines),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--predictions",type=Path,default=ROOT/"predictions_cuda")
    p.add_argument("--results",type=Path,default=ROOT/"results")
    args=p.parse_args()
    r=args.results
    with (r/"SCORES.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    stats=read(r/"PAIRED.json")
    figures=r/"figures"
    figures.mkdir(exist_ok=True)
    plot_dose(rows,figures)
    plot_differences(stats,figures)
    plot_mask_scale(read(ROOT/"MASK_GEOMETRY_DIAGNOSTIC.json"),figures)
    manifest,archive=load_archive()
    lookup=defaultdict(dict)
    for row in rows:
        lookup[row["observation_id"]][row["arm"]]=row
    candidates=[]
    for key,t in lookup.items():
        a,b=t.get("continuous",{}),t.get("zero",{})
        if a.get("rel_l2") and b.get("rel_l2") and key==a["canonical_id"]:
            candidates.append((float(a["rel_l2"])-float(b["rel_l2"]),key))
    ex=list(dict.fromkeys([min(candidates)[1],max(candidates)[1],inp.AUSTRIA_IDS[4],
                          inp.FRESNEL_2001_IDS[0],inp.FRESNEL_2005_IDS[0]]))
    plot_materials(ex,archive,manifest,args.predictions,lookup,figures/"materials.png")
    plot_heldouts([("2001 single cylinder",inp.FRESNEL_2001_IDS[0]),
                   ("2005 Twin at 8 GHz","fresnel_2005_FoamTwinDielTM_8GHz__continuous")],
                  lookup,r,figures)
    report_text(stats,rows,ROOT/"REPORT_D1_ZH.md")
    print("Report and figures written")


if __name__=="__main__":
    main()
