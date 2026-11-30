"""Chinese reader report and publication figures from completed scoring."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json

from common import ARMS, HERE, LAYOUTS, SPLITS, directions, json_write, load, np
import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, pyplot as plt

ARM_TITLES = dict(soft_cie="Soft-CIE", hard_cie="Hard-CIE", nie="NIE", som="SOM")
CLUSTER_NAMES = {
    "F01-offset-cylinder":"2001 · 单介质圆柱",
    "F01-two-cylinders":"2001 · 双介质圆柱",
    "FoamDielInt":"2005 · 内嵌塑料柱／泡沫柱",
    "FoamDielExt":"2005 · 外置塑料柱＋泡沫柱",
    "FoamTwinDiel":"2005 · 内外塑料柱＋泡沫柱",
    "FoamMetExt":"2005 · 泡沫柱＋铜管",
}
PLOT_CLUSTERS = {
    "F01-offset-cylinder":"2001 offset dielectric",
    "F01-two-cylinders":"2001 double dielectric",
    "FoamDielInt":"2005 FoamDielInt",
    "FoamDielExt":"2005 FoamDielExt",
    "FoamTwinDiel":"2005 FoamTwinDiel",
    "FoamMetExt":"2005 FoamMetExt",
}
LAYOUT_TITLES = dict(continuous="Continuous", interleaved="Interleaved")
ENDPOINTS = ("raw","light")
GEOMETRY_PROPERTIES = ("q_cell_bin_count","sigma_min_unit_noise","incident_energy_proxy","sigma_min_by_max")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(key, digits=3):
    return "—" if key in ("",None) else f"{float(key):.{digits}f}"


def fdelta(row):
    return float(row["delta"])


def only_primary_metric(row):
    return row["calibration"]=="multipole" and row["split"]=="double"


def geom_summary(rows):
    group = defaultdict(dict)
    for row in rows:
        group[row["case"]][row["layout"]] = row
    ratios = {cohort:{} for cohort in ("primary","model_mismatch","all")}
    for cohort in ratios:
        items = [p for p in group.values() if cohort=="all" or p["continuous"]["tier"]==cohort]
        for field in GEOMETRY_PROPERTIES:
            ratio = np.asarray([float(p["interleaved"][field])/float(p["continuous"][field]) for p in items])
            ratios[cohort][field] = dict(n=len(ratio), increases=int(np.sum(ratio>1)),
                                         defeats=int(np.sum(ratio<1)),
                                         median=float(np.median(ratio)),
                                         minimum=float(np.min(ratio)), maximum=float(np.max(ratio)))
    return ratios


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".png"),dpi=185,bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"),bbox_inches="tight")
    plt.close(fig)


def bands_and_examples(pairs):
    by_case = defaultdict(list)
    for row in pairs:
        if only_primary_metric(row) and row["endpoint"]=="raw" and row["delta"]!="":
            by_case[row["case"]].append(row)
    candidates = [(case, values[0]["year"], int(values[0]["GHz"]), values[0]["tier"],
                   float(np.mean([fdelta(row) for row in values]))) for case,values in by_case.items()
                  if len(values)==len(ARMS)]
    examples = []
    groups = [(name,[r for r in candidates if r[3]=="primary" and limits[0]<=r[2]<=limits[1]])
              for name,limits in (("low",(1,4)),("mid",(5,8)),("high",(9,18)))]
    groups.extend((("archive_2001",[r for r in candidates if r[1]=="2001"]),
                   ("hybrid",[r for r in candidates if r[3]=="model_mismatch"])))
    seen = set()
    for name, options in groups:
        if not options:
            continue
        for direction, func, sign in (("positive",max,1),("negative",min,-1)):
            ask = func(options,key=lambda row: row[-1])
            focus = func(by_case[ask[0]],key=fdelta)
            if sign*ask[-1]<=0:
                alternatives = [(r[0],func(by_case[r[0]],key=fdelta)) for r in options]
                focus_case, focus = func(alternatives,key=lambda item: fdelta(item[1]))
                if sign*fdelta(focus)<=0:
                    continue
                ask = next(r for r in options if r[0]==focus_case)
                direction += "_single_arm"
            if ask[0] in seen:
                continue
            seen.add(ask[0])
            examples.append(dict(band=name, direction=direction, case=ask[0],
                                 mean_delta=ask[-1], tier=ask[3], focus_arm=focus["arm"],
                                 focus_delta=fdelta(focus)))
    return examples


def material_figures(out, examples, cases, pairs):
    indexed = {(r["case"],r["arm"],r["endpoint"]):r for r in pairs if only_primary_metric(r)}
    for example in examples:
        case_id = example["case"]
        case = cases[case_id]
        plot = out/"figures"/f"material_{example['band']}_{example['direction']}"
        fig, ax = plt.subplots(4,4,figsize=(9,8),layout="constrained",sharex=True,sharey=True)
        norm = colors.PowerNorm(.5,vmin=0.,vmax=20.)
        size = case["width"]*50  # centimeters over the symmetric half width
        title = case_id.replace("_"," ")
        fig.suptitle(f"{title}  ·  same scale for all images",fontsize=12)
        image = None
        for i,arm in enumerate(ARMS):
            for j,(endpoint,layout) in enumerate((v,l) for v in ENDPOINTS for l in LAYOUTS):
                axis = ax[i,j]
                if i==0:
                    axis.set_title(f"{LAYOUT_TITLES[layout]} · {endpoint}",fontsize=8)
                if j==0:
                    axis.set_ylabel(ARM_TITLES[arm]+"\ny (cm)",fontsize=8)
                if i==3:
                    axis.set_xlabel("x (cm)",fontsize=8)
                vals = load(out/"runs"/f"{case_id}__{layout}__{arm}.npz")
                if f"m_{endpoint}" not in vals:
                    axis.text(.5,.5,"No endpoint",transform=axis.transAxes,ha="center",fontsize=8)
                    continue
                image = axis.imshow(vals[f"m_{endpoint}"].reshape(case["side"],-1), origin="lower",
                                    extent=(-size,size,-size,size),cmap="magma",norm=norm,
                                    interpolation="nearest")
                err = indexed[(case_id,arm,endpoint)][layout]
                axis.text(.03,.96,f"hold {number(err)}",color="white",va="top",transform=axis.transAxes,
                          fontsize=7,bbox=dict(facecolor="#151620",alpha=.65,pad=2,linewidth=0))
        if image is not None:
            fig.colorbar(image,ax=ax.ravel().tolist(),label=r"Contrast $\chi=\epsilon_r-1$",
                         shrink=.85,ticks=[0,.5,1,2,4,8,16,20])
        example["material_figure"] = str(plot.with_suffix(".png").relative_to(out))
        save_figure(fig,plot)


def held_curve(out, example):
    case = example["case"]
    arm=example["focus_arm"]
    first = load(out/"predictions"/f"{case}__continuous__{arm}.npz")
    second = load(out/"predictions"/f"{case}__interleaved__{arm}.npz")
    measured = load(out/"held_fields"/f"{case}.npz")
    field = measured["Y"]
    mask = first["double"]
    src = int(np.argmax(mask.sum(axis=0)))
    br = mask[:,src]
    bearing = measured["rx_angles"][first["receiver_ids"][br]]
    fig, axes = plt.subplots(2,1,figsize=(6.8,4.5),sharex=True,layout="constrained")
    fig.suptitle(case.replace("_"," ")+f" · {ARM_TITLES[arm]} raw · held source {int(first['source_ids'][src]+1)}")
    for axis, quadrature, label in zip(axes,(np.real,np.imag),("Real","Imaginary"),strict=True):
        axis.scatter(bearing,quadrature(field[br,src]),c="#202125",s=10,label="Measured",zorder=5)
        for color,pred,layout in (("#bd5a28",first,"Continuous"),("#187480",second,"Interleaved")):
            if "multipole_raw" in pred:
                axis.plot(bearing,quadrature(pred["multipole_raw"][br,src]),color=color,label=layout,linewidth=1.6)
        axis.grid(alpha=.22)
        axis.set_ylabel(label+" field")
    axes[0].legend(frameon=False,fontsize=8,ncol=3)
    axes[-1].set_xlabel("Held receiver azimuth (degree)")
    plot = out/"figures"/f"held_complex_{example['band']}_{example['direction']}"
    save_figure(fig,plot)
    example["port_figure"] = str(plot.with_suffix(".png").relative_to(out))


def ewald_figure(out, options, cases):
    selected = sorted(options,key=lambda e:e["band"]!="archive_2001")
    chosen = list(dict.fromkeys(e["case"] for e in selected if e["tier"]=="primary"))[:6]
    if not chosen:
        return
    fig, axes = plt.subplots(len(chosen),2,figsize=(6.3,2.3*len(chosen)),squeeze=False,layout="constrained")
    fig.suptitle("Observed Ewald differences at matched independent-edge counts",fontsize=11)
    for i, case_id in enumerate(chosen):
        r = load(out/"held_fields"/f"{case_id}.npz")
        tx_dir,rx_dir = directions(r["tx_angles"]),directions(r["rx_angles"])
        width = cases[case_id]["width"]
        frequency = cases[case_id]["frequency_GHz"]
        k = 2*np.pi*frequency*1e9/299792458.
        cell = 2*np.pi/width
        for j, layout in enumerate(LAYOUTS):
            axis = axes[i,j]
            rec,src = np.nonzero(r[layout])
            q = k*(tx_dir[src]+rx_dir[rec])
            lattice = np.unique(np.rint(q/cell).astype(int),axis=0)*cell
            axis.scatter(*lattice.T,s=20,marker="s",c="#bdd1c9",linewidths=0)
            axis.scatter(*q.T,s=4,c="#23666a",alpha=.65,linewidths=0)
            axis.set(aspect="equal",xlim=(-2*k,2*k),ylim=(-2*k,2*k),
                     title=f"{LAYOUT_TITLES[layout]} · {len(lattice)} cells")
            axis.set_title(axis.get_title(),fontsize=8)
            if j==0:
                axis.set_ylabel(case_id.replace("_"," ")+"\n"+r"$q_y$ (rad/m)",fontsize=7)
            if i==len(chosen)-1:
                axis.set_xlabel(r"$q_x$ (rad/m)",fontsize=8)
            axis.tick_params(labelsize=7)
    save_figure(fig,out/"figures"/"ewald_fresnel")


def frequency_figure(out, rows):
    fig, axes = plt.subplots(2,2,figsize=(9.2,6.2),layout="constrained",sharex=True,sharey=True)
    fig.suptitle("Double-held Fresnel field error by frequency",fontsize=12)
    palette = ("#4f6cab","#574178","#274d36","#459383","#a17a22","#b65f3c")
    for axis, arm in zip(axes.ravel(), ARMS, strict=True):
        for index,cluster in enumerate(PLOT_CLUSTERS):
            marks = [r for r in rows if r["cluster"]==cluster and r["arm"]==arm and
                     r["endpoint"]=="raw" and only_primary_metric(r) and r["delta"]!=""]
            f = sorted((float(r["GHz"]),float(r["delta"])) for r in marks)
            if f:
                axis.plot(*np.asarray(f).T,marker="o",ms=3.5,linewidth=1.2,color=palette[index],
                          label=PLOT_CLUSTERS[cluster],linestyle="--" if cluster=="FoamMetExt" else "-")
        axis.axhline(0,c="#333333",lw=.8)
        axis.set_title(ARM_TITLES[arm],fontsize=10)
        axis.set(xlabel="Frequency (GHz)",ylabel="Continuous − interleaved error")
        axis.grid(alpha=.18)
    handle, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handle,labels,loc="outside lower center",ncol=3,frameon=False,fontsize=8)
    save_figure(fig,out/"figures"/"frequency_differences")


def report(out, cases, stats, family, pairs, geometry, examples):
    co = json.loads((out/"COSTS.json").read_text())
    actual = json.loads((out/"SCORE_RECEIPT.json").read_text())
    seals = json.loads((out/"RUN_SEAL.json").read_text())
    prediction_seal = json.loads((out/"PREDICTION_SEAL.json").read_text())
    table = {(r["cohort"],r["arm"],r["endpoint"],r["calibration"],r["split"]):r for r in stats}
    ftab = {(r["arm"],r["endpoint"],r["aggregation"]):r for r in family if only_primary_metric(r)}
    all_methods = [table["dielectric",a,e,"multipole","double"] for a in ARMS for e in ENDPOINTS]
    light_worsens = sum(float(table["dielectric",arm,"light","multipole","double"][field])>
                        float(table["dielectric",arm,"raw","multipole","double"][field])
                        for arm in ARMS for field in ("continuous_mean","interleaved_mean"))
    favor_methods = sum(float(row["mean_delta"])>0 for row in all_methods if row["mean_delta"]!="")
    full_methods = sum(int(row["sweep_wins"])==int(row["sweep_conditions_expected"]) for row in all_methods)
    unanimous = sum(int(row["wins"])==5 for row in all_methods)
    matched_primary = [r for r in pairs if r["tier"]=="primary" and only_primary_metric(r) and r["delta"]!=""]
    raw_pairs = [r for r in matched_primary if r["endpoint"] == "raw"]
    light_pairs = {(r["case"],r["arm"]):r for r in matched_primary if r["endpoint"]=="light"}
    reversed_scores = sum(fdelta(row)*fdelta(light_pairs[(row["case"],row["arm"])])<0 for row in raw_pairs
                          if (row["case"],row["arm"]) in light_pairs)
    raw_worst = min(raw_pairs,key=fdelta)
    raw_best = max(raw_pairs,key=fdelta)
    tradeoffs = sum(float(row["interleaved_training"])<float(row["continuous_training"])
                    and fdelta(row)<0 for row in raw_pairs)
    worst_diagnostics = [row for row in read_csv(out/"PORT_SCORES.csv")
                         if row["case"]==raw_worst["case"] and row["arm"]==raw_worst["arm"]
                         and row["endpoint"]=="raw" and only_primary_metric(row)]
    worst_diag = {r["layout"]:r for r in worst_diagnostics}
    geometry_rows = [r for r in read_csv(out/"GEOMETRY.csv") if r["case"]==raw_worst["case"]]
    geometry_by_layout = {r["layout"]:r for r in geometry_rows}
    worst_q = float(geometry_by_layout["interleaved"]["q_cell_bin_count"])/float(geometry_by_layout["continuous"]["q_cell_bin_count"])
    worst_sigma = float(geometry_by_layout["interleaved"]["sigma_min_unit_noise"])/float(geometry_by_layout["continuous"]["sigma_min_unit_noise"])
    metric = geometry["primary"]
    q, sigma, power, normalized_sigma = (metric[k] for k in GEOMETRY_PROPERTIES)
    hybrid_geom=geometry["model_mismatch"]
    hybrid_q=hybrid_geom["q_cell_bin_count"]
    hybrid_sigma=hybrid_geom["sigma_min_unit_noise"]
    budget_file=out/"long30"/"BUDGET_SUMMARY.json"
    budget=json.loads(budget_file.read_text()) if budget_file.is_file() else None
    selected_host = {}
    partition = out/"COMPUTE_PARTITION.json"
    if partition.is_file():
        selected_host = json.loads(partition.read_text())
    sections = [
        "# Fresnel 暗室实证｜连续和交错采集的真正双留出",
        "",
        f"交错布局在全介质实测的 {q['increases']}/{q['n']} 个档案条件扩大了 Ewald 频谱占据，"
        f"中位增加到连续布局的 **{q['median']:.2f} 倍**。有限距离 Born 灵敏矩阵在 ROI 的 25 个低阶实空间模式上，"
        f"最小奇异值在 {sigma['increases']}/{sigma['n']} 个条件上提高，中位倍率 **{sigma['median']:.1f}**。"
        f"倍数范围分别为 {q['minimum']:.2f}–{q['maximum']:.2f} 和 {sigma['minimum']:.2f}–{sigma['maximum']:.1f}。"
        f"这两个量只用几何、训练掩码和空场，后者以等单位噪声计算。介质组的 σmin/σmax 比例也在全部 {q['n']} 个条件提高，中位为 {normalized_sigma['median']:.1f} 倍。"
        f"铜管／泡沫的 {hybrid_q['n']} 个条件中，这两个量也均提高，中位分别为 {hybrid_q['median']:.2f} 倍和 {hybrid_sigma['median']:.1f} 倍。",
        "",
        f"真正双留出复场上，**{favor_methods}/8** 个「反演器×端点策略」的配置等权平均差有利于交错。"
        f"其中 **{unanimous}/8** 个在五个介质配置平均后全胜，**{full_methods}/8** 个在每次档案扫描都全胜。"
        f"主介质组中 raw 转 light 有 {reversed_scores} 个扫描×反演器的布局胜负严格翻转。"
        f"固定 10 秒总上限后用 2 秒追加轻校正，在 {light_worsens}/8 个算法×布局组合中提高了绝对留出误差。 "
        "用相同收发边预算时，硬件对线性观测的收益和盲反演的收益可以分开验算。",
        "",
        "## 档案和同一批未见端口",
        "",
        "2001 测量于 1999 年 9 月，由 Belkebir、Saillard 和 Fresnel 暗室团队公开。2005 测量于 2004 年 6 月，由 Geffrin、Sabouroux、Eyraud 公开。"
        "这六个配置、各原始复场和部分频率已有历史曝光。这次冻结了不同的同时未见源和未见接收组合。"
        "2001 的 4/8 GHz 在两个扫描文件里各实测一次，同一实物频率先作等权平均，同材料的频点仍不当作独立样本。"
        "2001 单／双柱具有相同标称材质与几何规格，现存说明没有逐件序列号。2005 三套介质对象共用泡沫／塑料元件系列，已做合并敏感性。"
        " [2001 原始说明](https://www.fresnel.fr/perso/belkebir/Articles/Ip01Introduction_Belkebir.pdf) · [2005 暗室论文表 1 及图 5](https://doi.org/10.1088/0266-5611/21/6/S09)",
        "",
        "| 独立摆位配置 | TM 扫描条件／唯一 GHz | 训练独立边／臂 | 训练 Tx／Rx 姿态（连续；交错） | 双留出边（源×接收位置） | 源／接收单侧额外留出 | 状态 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for cluster, title in CLUSTER_NAMES.items():
        rows = [c for c in cases.values() if c["cluster"]==cluster]
        row=rows[0]
        h=row["hold_counts"]
        d=row["held_directions"]["double"]
        used = [row["geometry"][layout] for layout in LAYOUTS]
        poses = "；".join(f"{len(a['source_ids'])}/{len(a['receiver_ids'])}" for a in used)
        assert all(r["hold_counts"]==h for r in rows)
        sections.append(f"| {title} | {len(rows)}/{len({r['frequency_GHz'] for r in rows})} | {row['geometry']['continuous']['count']} | "
                        f"{poses} | {h['double']}（{d['sources']}×{d['receivers']}） | {h['source_only']}/{h['receiver_only']} | "
                        f"{'模型失配压力' if row['tier']=='model_mismatch' else '主比较'} |")
    sections += [
        "",
        "训练保留原逐源缺测，连续与交错逐源配平；各留出组中的无向边互斥，真实端口方向没有插补。2005 同半径端口在两臂训练的 Tx、Rx 中都没有出现过，"
        "2001 的同角源和接收天线相差 4 cm，属于两个物理位置。两种布局是同一套旋转角档案内的反事实子采样。"
        "匹配的资源是采样边数及逐臂的发射姿态数，接收角姿态总数随布局变化。机械扫描档案不能核算安装固定阵元的成本。"
        "源、接收位置的笛卡尔积中只计档案实际有读数的边，所以双留出边数小于笛卡尔积规模。",
        "",
        "140 个档案文件频率条目中，51 个全介质 TM 和 17 个铜管／泡沫 TM 全数保留。"
        "剔除 28 个 2001 非指定金属记录和 44 个 2005 TE 记录。TE 需要不同的极化传输算子。"
        "2005 公开附件中的单连通内嵌目标、分离双目标及介质／金属复合目标均有 TM 结果。"
        "铜管病例用和介质组同一有盒实标量代理，预测误差包含这个模型失配。 [逐文件逐频纳入和剔除清单](CENSUS.csv)",
        "",
        "## 双留出预测",
        "",
        "每个端点先用训练全波代价封存，再用未见源入射空场和未见接收坐标做原频全波预测。"
        "下表是连续减交错的相对复场 L2，正值表示交错预测更准。各配置先平均同频扫描，再平均频率，最终五个配置等权。"
        "区间为配置聚类 bootstrap 百分位 95%，符号检验按配置做。五配置全胜时两侧精确 p 仍为 0.0625，样本规模限制了总体推断。",
        "",
        "| 算法 | 端点 | 连续误差 | 交错误差 | 平均改善 [95%] | 配置胜/负/平 | 扫描胜/负/平 | 配置符号检验 p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in all_methods:
        alg = ARM_TITLES[row["arm"]]
        sections.append(f"| {alg} | {row['endpoint']} | {number(row['continuous_mean'])} | {number(row['interleaved_mean'])} | "
                        f"{number(row['mean_delta'])} [{number(row['ci_95_low'])}, {number(row['ci_95_high'])}] | "
                        f"{row['wins']}/{row['losses']}/{row['ties']} | "
                        f"{row['sweep_wins']}/{row['sweep_losses']}/{row['sweep_ties']} | {number(row['exact_sign_p'],4)} |")
    sections += [
        "",
        f"最大 raw 正贡献为 {raw_best['case']}／{ARM_TITLES[raw_best['arm']]}，"
        f"误差 {number(raw_best['continuous'])} → {number(raw_best['interleaved'])}。"
        f"最弱为 {raw_worst['case']}／{ARM_TITLES[raw_worst['arm']]}，"
        f"误差 {number(raw_worst['continuous'])} → {number(raw_worst['interleaved'])}。"
        "以 245–305° 档案角的共同空场标定预测，接收未见和发射未见同时满足。"
        "历史单侧留出 8/8 使用分别留出的源组和接收组，本轮双留出使用两者交集。"
        " [逐扫配对](PAIRED_SWEEP_SCORES.csv) · [逐频配对](PAIRED_FREQUENCY_SCORES.csv) · [配置配对](PAIRED_PHYSICAL_CONFIGURATIONS.csv)",
        "",
        f"最弱例的交错采样仍把 Ewald 格数提高为 {worst_q:.2f} 倍，有限距离 σmin 提高为 {worst_sigma:.1f} 倍。"
        f"同例训练误差 {number(raw_worst['continuous_training'])} → {number(raw_worst['interleaved_training'])}，"
        f"双留出复场方向相干 {number(worst_diag['continuous']['coherence'])} → {number(worst_diag['interleaved']['coherence'])}，"
        f"预测／测量幅度范数比 {number(worst_diag['continuous']['amp_ratio'])} → {number(worst_diag['interleaved']['amp_ratio'])}。 "
        f"即使允许诊断用理想单一复增益，交错端点的留出误差下限仍为 {number(worst_diag['interleaved']['oracle_scalar_error'])}。"
        f"全介质 raw 共有 {tradeoffs} 次出现交错训练误差下降、双留出误差上升。",
        "",
        "![各配置跨频的双留出复场误差变化](figures/frequency_differences.png)",
        "",
        "## 配置依赖、标定与金属压力病例",
        "",
        "| 算法 | 端点 | 2001 介质配置差中位 | 2005 介质配置差中位 | 合并 2005 泡沫系列后等权均值（3 单位） | 两时代都合并后等权均值（2 单位） | 复合金属模型失配均值 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    ftypes = ("2001_configuration_median","2005_dielectric_configuration_median",
              "2001_two_configs_and_2005_dielectric_collapsed","2001_and_2005_dielectric_both_collapsed")
    for arm in ARMS:
        for end in ENDPOINTS:
            values = [ftab.get((arm,end,label), {}).get("median_delta" if label.endswith("median") else "mean_delta") for label in ftypes]
            hybrid = table["hybrid",arm,end,"multipole","double"]
            sections.append(f"| {ARM_TITLES[arm]} | {end} | "+" | ".join(number(v) for v in values+[hybrid.get("mean_delta")])+" |")
    sections += [
        "",
        "对共享材料系列的合并只显示敏感性，保留源数据及配置差异。这里的暗室对象都是同一实验站的档案配置，"
        "因此配置平均主要回答本档案的反事实布阵。 [材料族敏感性](PAIRED_FAMILY_SENSITIVITY.csv)",
        "",
        f"介质组交错／连续空场入射能量代理比为 {power['minimum']:.3f}–{power['maximum']:.3f}。档案含每源合适的空场标定，"
        "没有可供这两个数字子阵匹配的 Tx 发射能量记录或重复采集噪声方差。近场 σmin 会受入射标定、归一化和选择的 25 模态影响；"
        "分箱和导数的量纲、值、时间见几何表。下表在同一封存材料上，将预测入射换成原作者对径单点圆柱标定，比较布局差对空场估计的敏感性。",
        "",
        "| 方法 | 端点 | 多极的介质配置平均改善 | 对径单点标定下的平均改善 | 多极额外源留出改善 | 多极额外接收留出改善 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        for end in ENDPOINTS:
            vals = [table["dielectric",arm,end,cal,split].get("mean_delta")
                    for cal,split in (("multipole","double"),("cylindrical","double"),
                                      ("multipole","source_only"),("multipole","receiver_only"))]
            sections.append(f"| {ARM_TITLES[arm]} | {end} | "+" | ".join(number(v) for v in vals)+" |")
    sections += [
        "",
        "复场诊断另外保存预测／测量范数比、方向相干及理想单一复增益可达到的误差；理想复增益诊断在封存后用留出读数计算，"
        "主分数始终使用原值。实测对形态图没有逐像素材料真值。低频向高频的结果还包含标定、波长网格、散射多径难度等变化。"
        "按 18 GHz 的 2005 网格，空气中约 5 像素／波长，塑料中约 2.9 像素／波长，铜管薄壁更超出实标量模型。"
        " [所有原复场与标定诊断分数](PORT_SCORES.csv) · [Ewald 及有限距离 Born](GEOMETRY.csv)",
        "",
        "![等边数的 Ewald 频谱占据](figures/ewald_fresnel.png)",
        "",
        "## 同色标盲图与原复场",
        "",
        "下面按频段和 2001 档案展示四算法 raw 平均差的正、负代表。"
        "一个频段若同方向的平均差缺失，取该频段有实测反例的单算法极值。 "
        "图中颜色共用 [0,20] 的对比度范围，色阶以平方根拉开低对比度变化。每幅图保留 raw 与 light。"
        "复场小图取指定算法 raw 在一个共同双留出源上的真实端口样本。材料图角注误差使用全部双留出端口。",
        "",
        "| 频段和方向 | 例子 | 四算法平均差 | 复场图算法与差 | 图 |",
        "|---|---|---:|---|---|",
    ]
    for example in examples:
        sections.append(f"| {example['band']} · {example['direction']} | {example['case']} | {number(example['mean_delta'])} | "
                        f"{ARM_TITLES[example['focus_arm']]} {number(example['focus_delta'])} | "
                        f"[同色标原图]({example['material_figure']}) · [复场]({example['port_figure']}) |")
    if examples:
        e=examples[0]
        sections.extend(["",f"![同色标材料例]({e['material_figure']})"])
    sections += [
        "",
        "## 实际预算和复算",
        "",
        f"封存了 {len(seals['entries'])} 个反演运行。{actual['valid']}/{actual['expected']} 个预期的「同一配置频次×算法×端点×评分集×标定」配对有有限预测。"
        f"原反演 {co['totals']['raw_CPU']:.1f} CPU 秒，另付轻校正 {co['totals']['extra_light_CPU']:.1f} CPU 秒。"
        f"加载训练归档 {co['totals']['input_load_CPU']:.1f} CPU 秒，离线原频预测全流程 {prediction_seal['full_CPU_seconds']:.1f} CPU 秒。"
        f"数据生成 {sum(r['prepare_cpu'] for r in cases.values()):.1f} CPU 秒。"
        + (f"{len(selected_host['completed_remote_cases'])} 个整组条件由 XINAN 的同一 CPU 亲和区域付费，其他整组在 Mac 完成。"
           "跨主机预算轨迹分别记账，显式对应于每对布局。" if selected_host else "运行使用 Mac 本地同一单线程数值库。"),
        "",
        "| 反演器 | raw 完成日程 | raw 到时 | 其他失败 | raw 空气端点 | raw 最后阶段 1/2/3 | light 接受追加候选 | raw CPU 中位秒 Mac／XINAN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm,row in co["arm"].items():
        sections.append(f"| {ARM_TITLES[arm]} | {row['schedule_finish']} | {row['time_limit']} | {row['failures']} | "
                        f"{row['raw_air']} | {row['last_stage_1']}/{row['last_stage_2']}/{row['last_stage_3']} | "
                        f"{row['light_accepted']} | "
                        f"{number(co['hardware'].get('Mac',{}).get('raw_cpu_p50_by_arm',{}).get(arm),2)}／"
                        f"{number(co['hardware'].get('XINAN',{}).get('raw_cpu_p50_by_arm',{}).get(arm),2)} |")
    sections += [
        "",
        "Soft-CIE 用原 Track 4 软可见电流的逐源掩码适配。Hard-CIE/NIE 调用 SRAP 既有双 β 硬锁和单 β NIE，"
        "保留原闭式 NIE 材料读出和递进傅里叶空间。SOM 用作者式 (28)、(30)、(34) 的单重接收 SVD 与全正交补，"
        "在逐源掩码和 [0,20] 实对比合同下迭代。可用候选的原频物理目标、光滑与 TV 外部评分一致，"
        "算法本身各有来源约定。达到 CPU 预算仍有选到已原频审计的合法早期点的情形。"
        "NIE 从盒内变换量反解 χ 时，上界可有浮点舍入误差。评分范围校验使用 32 个机器刻度的浮点容差，封存材料和场保持原样。",
        "",
        "[冻结合同](FREEZE_ZH.md) · [复现入口](REPRODUCE_ZH.md) · [成本表](COSTS.json) · "
        "[两臂掩码回执](CASES_AND_MASKS.json) · [所用统计](PAIRED_STATISTICS.csv)",
    ]
    if budget:
        by_budget={(r["arm"],r["endpoint"]):r for r in budget["stats"]}
        sections.extend([
            "",
            "## 30 秒预算敏感性",
            "",
            "预先指定的八个历史频次在一台机器上执行。同一条 30 秒轨迹同时封存第 10 秒前的合法端点。"
            "这些频次有意复用 Track 4，五配置等权，适用于本历史子集。",
            "",
            "| 反演器 | 同轨迹 10 s 平均差 | 30 s 平均差 | 30 s 扫描胜/负/平 |",
            "|---|---:|---:|---:|",
        ])
        for arm in ARMS:
            short=by_budget[arm,"raw10_prefix"]
            long=by_budget[arm,"raw"]
            sections.append(f"| {ARM_TITLES[arm]} | {number(short['mean_delta'])} | "
                            f"{number(long['mean_delta'])} | {long['sweep_wins']}/{long['sweep_losses']}/{long['sweep_ties']} |")
        som_long=by_budget["som","raw"]
        soft_long=by_budget["soft_cie","raw"]
        sections.extend([
            "",
            f"30 秒控制下，SOM 改善 {som_long['sweep_wins']} 个扫描，退化 {som_long['sweep_losses']} 个。"
            f"Soft-CIE 改善 {soft_long['sweep_wins']} 个扫描。这批档案支持相同独立边数下的几何覆盖收益，"
            "反演收益需明示算法、预算及目标条件。"
            " [30 秒预算敏感性](long30/REPORT_LONG30_ZH.md)",
        ])
    (out/"REPORT_FRESNEL_ZH.md").write_text("\n".join(sections)+"\n")
    json_write(out/"FRESNEL_SUMMARY.json", dict(
        geometry=geometry, primary_results=all_methods, picked_examples=examples,
        archives=dict(eligible_conditions=len(cases), scoring_receipt=actual, hardware=selected_host),
        raw_best=raw_best, raw_worst=raw_worst, light_direction_reversals=reversed_scores,
        budget_sensitivity=budget))


def main():
    cli = ArgumentParser()
    cli.add_argument("--out",type=type(HERE),default=HERE)
    cli.add_argument("--text-only",action="store_true")
    args=cli.parse_args()
    out=args.out
    cases={r["case"]:r for r in json.loads((out/"CASES_AND_MASKS.json").read_text())}
    stats=read_csv(out/"PAIRED_STATISTICS.csv")
    frequency=read_csv(out/"PAIRED_FREQUENCY_SCORES.csv")
    family=read_csv(out/"PAIRED_FAMILY_SENSITIVITY.csv")
    pairs=read_csv(out/"PAIRED_SWEEP_SCORES.csv")
    geometry=geom_summary(read_csv(out/"GEOMETRY.csv"))
    if args.text_only:
        examples=json.loads((out/"FRESNEL_SUMMARY.json").read_text())["picked_examples"]
    else:
        examples=bands_and_examples(pairs)
        (out/"figures").mkdir(exist_ok=True)
        material_figures(out,examples,cases,pairs)
        for example in examples:
            held_curve(out,example)
        ewald_figure(out,examples,cases)
        frequency_figure(out,frequency)
    report(out,cases,stats,family,pairs,geometry,examples)
    print("report built", len(examples), "matched example sets", flush=True)


if __name__=="__main__":
    main()
