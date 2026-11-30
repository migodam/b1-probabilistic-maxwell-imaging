"""Build the requested tables from sealed scores and labelled historical controls."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean,median

from campaign_inputs import (AUSTRIA_IDS,FRESNEL_2001_IDS,FRESNEL_2005_BALANCED_IDS,
                             FRESNEL_2005_IDS,HERE,PAIRED_APERTURE_IDS,PREPARED_NOISE_IDS,
                             R13_IDS,R14_IDS,SRAP_FULL,SRAP_HALF,SUPPLEMENT_IDS)
from eval_all_benchmarks import ARCHIVE,write_csv
from make_paper_figures import ARM_NAMES,AUSTRIA_LABELS,FRESNEL_LABELS

CLASSICAL=("bp","nie","hard_cie","soft_cie")
LEARNED=("bp_unet","soft_postunet","avl_cie_net")
REPAIRED=("avl_repaired","avl_repaired_warm")
CONTROLS=("hard_cie","soft_cie","vl_03","vl_10","fixed_guard","adaptive_open","avl_cie")
NATIVE=R13_IDS+R14_IDS+SRAP_FULL+SRAP_HALF


def read_csv(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path,default):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else default


def val(row,key,default=None):
    value=row.get(key) if row else None
    return default if value in (None,"","NaN","nan") else float(value)


def fmt(value,digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def cell(row,keys):
    return "/".join(fmt(val(row,key)) for key in keys) if row else "—"


def title(arm):
    return ARM_NAMES.get(arm,arm)


def md(headers,values):
    rows=["| "+" | ".join(map(str,headers))+" |",
          "| "+" | ".join(["---"]*len(headers))+" |"]
    rows.extend("| "+" | ".join(map(str,row))+" |" for row in values)
    return "\n".join(rows)+"\n\n"


def lookup(rows):
    return {(r["obs_key"],r["arm"]):r for r in rows}


def summarize(table,keys,arm,*,material_average=False):
    rows=[table[k,arm] for k in keys if (k,arm) in table and val(table[k,arm],"rel_l2") is not None]
    if not rows:
        return [f"0/{len(keys)}"]+["—"]*8
    def stat(key,fn=median):
        grouped=defaultdict(list)
        for row in rows:
            value=val(row,key)
            if value is not None:
                obs=row["obs_key"]
                grouped[obs.split("__",1)[0] if material_average else obs].append(value)
        numbers=[mean(group) for group in grouped.values()]
        return fmt(fn(numbers)) if numbers else "—"
    hq=sum(val(r,"rel_l2")<=.5 and val(r,"iou",0.)>=.7 for r in rows)
    fail=sum(val(r,"rel_l2")>1.5 for r in rows)
    provenance="".join(sorted(set("A" if "archive" in r["evidence_origin"] else "G" for r in rows)))
    return [f"{len(rows)}/{len(keys)} {provenance}",stat("rel_l2"),stat("rel_l2",mean),
            stat("int_l2"),stat("bg_l2"),stat("iou"),f"{hq}/{fail}",stat("wall_s"),
            stat("device_interval_s")]


def material_events(table,keys,arm):
    groups=defaultdict(list)
    for key in keys:
        if (row:=table.get((key,arm))) and val(row,"rel_l2") is not None:
            groups[key.split("__",1)[0]].append((val(row,"rel_l2"),val(row,"iou")))
    l2_iou=[(mean(l2 for l2,_ in rows),mean(iou for _,iou in rows)) for rows in groups.values()]
    return f"{sum(l2<=.5 and iou>=.7 for l2,iou in l2_iou)}/{sum(l2>1.5 for l2,iou in l2_iou)}"


def gather(args):
    archived=read_csv(args.archive)
    for row in archived:
        row.update(evidence_origin="archive",backend="historical_cpu")
        if row.get("heldout_res"):
            row["held_source_res"]=row["heldout_res"]
    fresh=[]
    for path in args.scored:
        for row in read_csv(path):
            row.update(evidence_origin="new",scored_file=path.name)
            fresh.append(row)
    live=lookup(archived+fresh)
    aliases=[]
    for alias,parent in read_json(args.supplement_plan,{}).get("aliases",{}).items():
        for arm in dict.fromkeys(CONTROLS+CLASSICAL+LEARNED+REPAIRED+("d2_cont",)):
            if (parent,arm) not in live:
                continue
            row=live[parent,arm]
            aliases.append(dict(row,obs_key=alias,reused_observation=parent,
                                evidence_origin="alias_"+row["evidence_origin"],suite="paired_aperture"))
    return archived,fresh,aliases


def verify_final_coverage(fresh,aliases,method,pressure):
    new=lookup(fresh)
    expanded=lookup(fresh+aliases)
    main_arms=CLASSICAL+(method,)+LEARNED
    pressure_arms=CLASSICAL+(method,"bp_unet","avl_cie_net")
    if len(new)!=len(fresh):
        raise ValueError("The final scored CSVs repeat an observation and arm")
    for member,ids,arms in ((expanded,SUPPLEMENT_IDS,main_arms),(new,pressure['ids'],pressure_arms)):
        missing=[(key,arm) for key in ids for arm in arms if (key,arm) not in member]
        if missing:
            raise ValueError(f"Final table is missing {len(missing)} scores. First five: {missing[:5]}")
    return len(SUPPLEMENT_IDS)*len(main_arms),len(pressure['ids'])*len(pressure_arms)


def assemble(args,archive,fresh,aliases):
    gate=read_json(args.gate,{})
    initial=read_json(args.initial_gate,{})
    weights=read_json(args.weights,{})
    method=gate.get("method","avl_cie")
    primary=CLASSICAL+(method,)+LEARNED
    timing=read_json(args.timing,[])
    vector=read_json(args.vector,[])
    pressure=read_json(args.pressure,{})
    krylov=read_json(args.krylov,{}).get("rows",[])+read_json(
        HERE/"results/pressure_robust_krylov.json",{}).get("rows",[])
    old,new,all_rows=lookup(archive),lookup(fresh),lookup(archive+fresh+aliases)
    out=["# 电尺寸自适应虚拟吸收 CIE 验收\n\n"]
    decision=args.decision.read_text(encoding="utf-8").partition("\n\n")[2].strip() if args.decision.is_file() else ""
    if decision:
        out.append(decision.partition("\n\n")[0]+"\n\n")
    if args.verify_final:
        core_rows,pressure_rows=verify_final_coverage(fresh,aliases,method,pressure)
        plan=read_json(args.supplement_plan,{})
        out.append(f"正式零微调主表覆盖 {len(SUPPLEMENT_IDS)} 个观测 ID、"
                   f"{len(SUPPLEMENT_IDS)-len(plan['aliases'])} 份不同的观测文件及八方法，共 {core_rows} 个方法评分。"
                   f"另外封存 {pressure_rows} 个大电尺寸评分。"
                   "同一材料、同一实物和复用观测按原关系计入配对统计。\n\n")
    if gate:
        n=sum(r["passed"] for r in gate["austria"])
        r=gate["r13_r14"][method]
        verdict="过关" if gate["physics_gate_passed"] else "未过关"
        out.append(f"**阶段 1 {verdict}。** Austria 达标 {n}/6。"
                   f"R13/R14 高质量 {r['hq']}/72，失控 {r['runaway']}/72。"
                   f"Fresnel 六组未见源中位误差 {gate['fresnel_median']:.3f}，"
                   f"Twin 6 发误差 {gate['fresnel_twin6']:.3f}。\n\n")
    if initial and initial.get("method")!=method:
        old_risk=initial["r13_r14"][initial["method"]]
        old_austria=sum(r["passed"] for r in initial["austria"])
        out.append(f"初版过 {old_austria}/6 个 Austria 条件，72 件材料中高质量 {old_risk['hq']} 件、"
                   f"失控 {old_risk['runaway']} 件。Fresnel 的中位误差和 Twin 6 发误差分别为 "
                   f"{initial['fresnel_median']:.4f}、{initial['fresnel_twin6']:.4f}。"
                   "修订版是已曝光队列的有限合同复跑。"
                   "[初版结果](results/stage1_gate.json) · [修复理论](ASTRA_REPAIR_THEORY_ZH.md)\n\n")
    if weights:
        previous=read_json(HERE/"results/phys_repair06/tap_train_cache_handoff.txt",{})
        dense_handoff=read_json(HERE/"results/phys_repair06/tap_train_dense_handoff.txt",{})
        timeline=read_json(HERE/"results/training_timeline.json",{})
        resumed=weights["features_and_training_wall_s"]
        before=previous.get("wall_s",0.)+dense_handoff.get("wall_s",0.)
        out.append(f"三个网络用 {weights['train_materials']} 件独立训练材料拟合，"
                   f"从 {weights['validation_materials']} 件独立材料选权重。"
                   f"特征准备与训练的已付过程共计 {resumed+before:.1f} 秒，"
                   f"其中优化器的各段实测合计 {weights.get('network_optimizer_wall_s',0.):.1f} 秒。"
                   f"训练进程分配的显存峰值 {weights['gpu_peak_bytes']/1e9:.3f} GB。"
                   "[训练与权重账本](weights/WEIGHTS_FROZEN.json)\n\n")
        if timeline:
            feature_peak=max((r.get('worker_peak_bytes',0) for r in weights.get('physics_feature_ledger',[])),default=0)
            out.append(f"从生成训练观测到三组权重封存的自然墙钟为 "
                       f"{timeline['full_offline_elapsed_s']:.1f} 秒，包含特征预处理、并行交接、权重优化及写盘。"
                       f"单个特征进程的最大显存分配量为 {feature_peak/1e9:.3f} GB。"
                       "显存分配量分别按进程记录。"
                       "[离线墙钟](results/training_timeline.json)\n\n")
    low=read_json(HERE/"results/repair05_selection.json",{})
    if low:
        out.append("## 物理修复与额外计算\n\n"
                   "设 $L$ 为成像域边长，$k_0$ 为真实波数。纯吸收路线的起始剂量为 "
                   r"$\alpha_0L=\min\{1,(17/(k_0L))^{10},[\max(1,\Vert\widehat G_0\Vert_\infty q_{90})]^{-2}\}$。"
                   "$q_{90}$ 由可见电流的实材料投影得到。默认三阶段仅内部传播使用虚部波数 "
                   "$(\\alpha_0,\\alpha_0/4,0)$，外部入射、接收和最终审计沿用原频率。"
                   "低电尺寸投影与 Fresnel 遮挡约束各有独立的物理来源。"
                   "前者的两臂均使用原频并由公开端口估计噪声半径，后者直接用无损 Hard 可见约束。"
                   "虚拟吸收的独立贡献由 Austria 的同合同剂量干预和其他相同 β 路线给出。"
                   "[物理推导](MATHEMATICS_ZH.md) · [低电尺寸配对](results/repair05_low.csv)\n\n")
        names={"soft_cie":"同后端 Soft","avl_cie":"初版 AVL","repair_dr_tail":"300 步 DR",
               "repair_dr_warm":"150 步 CIE + 300 步 DR"}
        out.append(md(("R13/R14 原 72 件","高质量","失控","L2 中位","墙钟中位 s","2D FFT 总数","LU 总数"),
          [(label,low[arm]["hq"],low[arm]["runaway"],fmt(low[arm]["median_l2"]),
            fmt(low[arm]["median_wall"]),low[arm]["FFT_2D"],low[arm]["LU"])
           for arm,label in names.items()]))
        out.append("直接 DR 保留初版的 8 件高质量，救回 18 件，并使 2 件退出高质量。"
                   "有 14 件按原目标选回均匀背景初值，IoU 为 0，均未计入高质量。"
                   "72 件的直接 DR 平均约 5.31 秒，"
                   "因子分解和稠密投影成本高于同组的 CUDA Soft。"
                   "原历史长预算 DR 在相同质量定义下为 46 件高质量、0 件失控。"
                   "[修复对照完整记账](results/repair05_selection.json) · [历史重评分](ASTRA_REPAIR_THEORY_ZH.md)\n\n")
        if method in REPAIRED:
            out.append("修订版相对同后端 Soft 的全图 L2 在 44 件改善、28 件退步，平均改善 .1207。"
                       "R14 独立子组的平均改善为 −.0126。"
                       "六个 Fresnel 观测均走无损分支，相对历史 Hard 仅有三件实物的配对证据。"
                       "[物理门槛独立复核](ASTRA_GATE1_REVIEW_ZH.md) · [材料级配对](results/paired_repair06.md)\n\n")
    if not any(r["arm"]=="avl_cie_net" for r in fresh):
        out.append("级联 U-Net、BP+U-Net 与 Soft-CIE 后处理 U-Net 目前无新分数。\n\n")
    out.append("高质量为材料相对 L2≤0.5 且 IoU≥0.7，失控为 L2>1.5。"
               "内部误差使用目标像素自己的范数，背景误差沿用全图参考范数。"
               "A 为历史归档，G 为本轮 GPU 运行。A/G 时钟按不同来源解释。"
               "[物理和运行冻结](FROZEN_ZH.md) · [数据合同](INPUTS_ZH.md)\n\n")
    if any(int(r.get("dispatcher_workers") or 1)>1 for r in fresh):
        out.append("全量评测中每条记录的 dispatcher_workers 保存同机队列并发数，"
                   "这些墙钟包含共享设备的实际等待。CPU/CUDA 加速比取隔离配对时钟。\n\n")
    out.append("## 表 I　96 个独立材料的原观测\n\n"
               "R13 48 件、R14 24 件、SRAP 24 件。SRAP 各有满环和半环，共 120 个观测。"
               "每件先平均其可用观测，再统计材料误差、IoU 和时间。"
               "高质量与失控同时给出逐观测计数和按材料平均后的计数。\n\n")
    out.append(md(("方法","观测/120","L2 中位","L2 均值","内部","背景","IoU","观测高质量/失控",
                   "墙钟中位 s","GPU 流中位 s","材料高质量/失控"),
                  [(title(arm),*summarize(all_rows,NATIVE,arm,material_average=True),material_events(all_rows,NATIVE,arm))
                   for arm in primary]))
    out.append("## 表 II　满半环同物配对与原 72 观测\n\n"
               "R13/R14 补配使用同材料、同发射及原共有复通道。原 72 个观测仍用于阶段 1。\n\n")
    full=tuple(k for k in PAIRED_APERTURE_IDS if "paired_full" in k or "__pw360" in k)
    half=tuple(k for k in PAIRED_APERTURE_IDS if "paired_half" in k or "__pw180" in k)
    strata=[]
    for label,keys in (("满环",full),("半环",half),("原 R13/R14",R13_IDS+R14_IDS)):
        for arm in dict.fromkeys(primary+CONTROLS):
            strata.append((label,title(arm),*summarize(all_rows,keys,arm)))
    out.append(md(("群","方法","覆盖","L2 中位","L2 均值","内部","背景","IoU","高质量/失控",
                   "墙钟中位 s","GPU 流中位 s"),strata))
    out.append("## 表 III　Austria 六条件\n\n格内为总 L2/内部 L2/IoU。\n\n")
    austria_arms=((old,"soft_cie"),(old,"vl_10"),(new,"avl_cie"))+tuple(
        (all_rows,arm) for arm in primary if arm!="avl_cie")
    austria_labels=("Soft A","VL 1 A","初版 AVL G")+tuple(title(arm) for arm in primary if arm!="avl_cie")
    passed={q["obs_key"]:q["passed"] for q in gate.get("austria",[])}
    out.append(md(("配置",*austria_labels,"阶段 1"),
        [(label,*(cell(table.get((key,arm)),("rel_l2","int_l2","iou")) for table,arm in austria_arms),
          ("过关" if passed[key] else "未过关") if key in passed else "—")
         for key,label in zip(AUSTRIA_IDS,AUSTRIA_LABELS)]))
    out.append("## 表 IV　5%、10%、20%、30% 复噪声\n\n"
               "每格为总 L2/IoU。R13 0044 旧噪声未封存种子。所有新臂共享本轮固定的新实现。\n\n")
    arms=primary
    out.append(md(("观测",*(title(a) for a in arms)),
                [(key,*(cell(all_rows.get((key,arm)),("rel_l2","iou")) for arm in arms))
                 for key in PREPARED_NOISE_IDS]))
    out.append("## 表 V　六种阵列拓扑\n\n每格为同一组六件 SRAP 的总 L2/内部 L2/IoU 中位数。\n\n")
    topologies=("pw360","pw180","pw120","ls_arc","ls_line_opposite","ls_line_same")
    pool=[]
    for top in topologies:
        pick=tuple(f"s2d_{i:03d}__{top}_10x20" for i in (1,2,3,4,7,10))
        entries=[]
        for arm in arms:
            n,l2,_,inside,_,iou,*other=summarize(all_rows,pick,arm)
            entries.append(f"{l2}/{inside}/{iou} ({n})" if l2!="—" else "—")
        pool.append((top,*entries))
    out.append(md(("拓扑",*(title(a) for a in arms)),pool))
    out.append("## 表 VI　6λ–8λ 与 GPU 墙钟\n\n")
    if pressure:
        out.append(f"256² 正演合格后封存 {len(pressure.get('ids',[]))} 个粗网格视图，"
                   f"最终仍失格的条件数为 {len(pressure.get('generation_failures',[]))}。\n\n")
    forward=read_json(HERE/"results/pressure_forward_gate.json",{})
    if forward:
        out.append(f"8 件材料的 {forward['unique_states']} 个独立细网格状态全部复核，"
                   f"最大原相对状态残差 {forward['max_original_state_res']:.3e}。"
                   "首次落入慢速迭代路径的六条孔径运行保留原回执。"
                   "[正演资格](results/pressure_forward_gate.json) · [首轮失格](results/pressure_final/forward_attempt01.json)\n\n")
    grouped=defaultdict(list)
    for row in fresh:
        if row["suite"]=="pressure":
            n=int(row["obs_key"].split("__")[1].split("_")[0])
            key=("6λ" if n<2 else "8λ",row["side"],"满环" if n%2==0 else "半环",row["arm"])
            grouped[key].append(row)
    if grouped:
        values=[]
        for (wave,side,top,arm),group in sorted(grouped.items()):
            m=lambda k:fmt(median(v)) if (v:=[val(r,k) for r in group if val(r,k) is not None]) else "—"
            hq=sum(val(r,"rel_l2",2.)<=.5 and val(r,"iou",0.)>=.7 for r in group)
            end=sum(r.get("terminal_audit_qualified")=="True" for r in group)
            values.append((wave,side,top,title(arm),f"{len(group)}/8",m("rel_l2"),m("int_l2"),m("bg_l2"),
                           m("iou"),hq,end,m("wall_s"),m("device_interval_s")))
        out.append(md(("电尺寸","网格","孔径","方法","覆盖","L2","内部","背景","IoU","高质量",
                       "终点物理合格","墙钟 s","GPU 流 s"),values))
        aperture=read_json(HERE/"results/pressure_aperture_diagnostics.json",{})
        if aperture:
            values=[]
            for row in aperture["rows"]:
                if row["geometry_index"]!=0:
                    continue
                values.append((int(row["lambda_span"]),row["array"],row["tx"],row["rx"],
                               fmt(row["source_span_fraction"]),fmt(row["receiver_span_fraction"])))
            out.append("用原采集旋转角计算观测域的角向覆盖。下列两列是相对 144 个满环参考方向"
                       "在 ROI 网格上的平方投影能量占比。48/72 是几何对照。"
                       "[角向观测计算](results/pressure_aperture_diagnostics.json)\n\n")
            out.append(md(("L/λ","接收孔径","发射","接收","照明占比","接收占比"),values))
    else:
        out.append("暂无合格二维压力反演评分。\n\n")
    long_probe=HERE/"results/pressure_long_probe.csv"
    if long_probe.is_file():
        extra=read_csv(long_probe)
        out.append("四个已曝光压力视图按相同 900 步预算做后续诊断。"
                   "固定吸收、无损、修订方案各保留原目标选择结果。"
                   "[900 步复跑](results/pressure_long_probe.csv)\n\n")
        out.append(md(("观测","方法","L2","内部","IoU","墙钟 s"),
            [(row["obs_key"],title(row["arm"]),fmt(val(row,"rel_l2")),fmt(val(row,"int_l2")),
              fmt(val(row,"iou")),fmt(val(row,"wall_s"))) for row in extra]))
    if krylov:
        out.append(f"同材料、同照明执行 {len(krylov)} 条原频和虚拟吸收算子测试。"
                   "[原迭代和合格率](results/pressure_final_krylov.json) · [固定物理预条件对照](results/pressure_robust_krylov.json)\n\n")
        paired_krylov=defaultdict(dict)
        for row in krylov:
            key=row["obs_key"]
            label=("6λ" if key.split("__")[1].startswith("00") else "8λ",row["side"],row["method"])
            paired_krylov[label][key,row["depth_label"]]=row
        krylov_table=[]
        for label,pool in sorted(paired_krylov.items()):
            keys=sorted({k for k,_ in pool})
            raw=[pool[k,"real"] for k in keys if (k,"real") in pool]
            for variant in ("adaptive","fixed_1"):
                alternate=[pool[k,variant] for k in keys if (k,variant) in pool]
                joint=[(x,pool[x["obs_key"],variant]) for x in raw
                       if x["qualified"] and (x["obs_key"],variant) in pool and
                       pool[x["obs_key"],variant]["qualified"]]
                def ratio(name):
                    numbers=[x[name]/y[name] for x,y in joint if y[name]>0]
                    return fmt(median(numbers),2) if numbers else "—"
                def ffts(row):
                    return sum(v for k,v in row["counts"].items() if k.endswith("_2D_transforms"))
                compute=[ffts(x)/ffts(y) for x,y in joint if ffts(y)>0]
                krylov_table.append((*label,variant,f"{sum(x['qualified'] for x in raw)}/{len(raw)}",
                    f"{sum(x['qualified'] for x in alternate)}/{len(alternate)}",len(joint),
                    ratio("iterations"),ratio("wall_s"),fmt(median(compute),2) if compute else "—"))
        out.append(md(("电尺寸","网格","方法","虚拟吸收","原频合格","虚损耗合格","共同合格",
                       "原频/吸收迭代比","原频/吸收墙钟比","原频/吸收 FFT 比"),krylov_table))
    if timing:
        out.append("同一 XINAN 交替执行旧 SciPy 参考与 CUDA Soft-CIE。"
                   "热时钟含数据读取、预计算、传输、迭代和无损审计。"
                   "冷时钟还包括进程启动和写盘。GPU 事件为含间隙的流历时。\n\n")
        out.append(md(("观测","CPU 路径","每段步数","CPU s","GPU s","热比","冷 CPU/GPU s",
                       "两端材料差","CPU/GPU FFT","CPU/GPU LU"),
            [(r["label"],r.get("cpu_backend","legacy_cpu"),r["per_stage"],fmt(r["cpu_wall_s"]),fmt(r["gpu_wall_s"]),
              fmt(r["cpu_wall_s"]/r["gpu_wall_s"],2),fmt(r["cpu_cold_s"])+"/"+fmt(r["gpu_cold_s"]),
              fmt(r["material_rel_difference"],4),f"{r['CPU_FFT']}/{r['GPU_FFT']}",f"{r['CPU_LU']}/{r['GPU_LU']}")
             for r in timing]))
    if vector:
        out.append("三维为既有 dyadic DDA 的 GPU 前向压力，三分量和 16 个发射极化。\n\n")
        out.append(md(("网格","阵列","真状态残差","3D FFT","峰值 GB","墙钟 s"),
            [(f"{r['side']}³",r["array"],fmt(r.get("relative_state_residual"),6),r["FFT_3D"],
              fmt((r.get("gpu_peak_bytes") or 0)/1e9),fmt(r["wall_s"])) for r in vector]))
    out.append("## 表 VII　Fresnel 2005 与 2001\n\n"
               "实测用原 Maxwell 重解评分，按各分割的合法通道归一。原六组保留历史有向留出，并附去掉训练互易边的指标。\n\n")
    out.append(md(("原配置","Hard A",*(title(arm) for arm in arms),"纯物理去重","网络去重","去重后通道"),
        [(label,fmt(val(old.get((key,"hard_cie")),"held_source_res")),
          *(fmt(val(all_rows.get((key,arm)),"held_source_res")) for arm in arms),
          fmt(val(new.get((key,method)),"held_source_reciprocal_res")),
          fmt(val(new.get((key,"avl_cie_net")),"held_source_reciprocal_res")),
          fmt(val(new.get((key,method)),"held_source_reciprocal_channels"),0))
         for key,label in zip(FRESNEL_2005_IDS,FRESNEL_LABELS)]))
    measured_diagnosis=read_json(HERE/"results/fresnel_field_diagnostics.json",{})
    if measured_diagnosis:
        row=measured_diagnosis["cases"]["FoamDielIntTM_8GHz_6tx"]
        fields=row["source"]
        out.append(f"Int 8 GHz 的原物理训练端口误差仍为 {row['training_error']:.3f}。"
                   f"未见源的预测场范数是真场的 {fields['energy_amplitude_ratio']:.3f} 倍，"
                   f"复场方向相关为 {fields['complex_direction_similarity']:.3f}。"
                   f"在封存后离线拟合最有利的共同复增益，未见源误差仍有 {fields['best_scalar_error']:.3f}。"
                   "正文采用真实未校正误差。"
                   "[六组复场诊断](results/fresnel_field_diagnostics.json)\n\n")
    out.append("配平格内为未见源/未见接收复场误差。两种布局具有同一独立留出。\n\n")
    out.append(md(("布局",*(title(a) for a in arms)),
        [(key.removeprefix("fresnel_"),*(cell(new.get((key,arm)),("held_source_res","held_receiver_res")) for arm in arms))
         for key in FRESNEL_2001_IDS+FRESNEL_2005_BALANCED_IDS]))
    network_rows=[r for r in fresh if r["arm"]=="avl_cie_net"]
    if network_rows:
        out.append("### 网络原候选与原物理守门\n\n"
                   "实测格内为有向未见源误差。合成列为原网络、末次校正、短纯物理和最终选点的总材料 L2。"
                   "原物理门只读参与反演的通道。BP+U-Net 与 Soft-CIE+Post U-Net 主表使用各自网络原输出，"
                   "同一候选经守门选择的得分另存于逐例 CSV。\n\n")
        out.append(md(("实测","原输出","校正","短物理","交付","接受网络"),
            [(label,*(fmt(val(r,k)) for k in ("raw_held_source_res","candidate_held_source_res",
                                             "short_held_source_res","held_source_res")),r["nn_accepted"])
             for key,label in zip(FRESNEL_2005_IDS,FRESNEL_LABELS)
             if (r:=new.get((key,"avl_cie_net")))]))
        middle=[]
        for key,label in zip(FRESNEL_2005_IDS,FRESNEL_LABELS):
            row=new.get((key,"avl_cie_net"))
            if row is not None:
                middle.append((label,fmt(val(row,"first_network_held_source_res")),
                               fmt(val(row,"middle_physics_held_source_res"))))
        if middle:
            out.append(md(("实测","第一网络输出","中段无损校正后"),middle))
        groups=(("96 件原观测",NATIVE),("Austria",AUSTRIA_IDS),("二维压力",pressure.get("ids",[])))
        numeric=[]
        for label,ids in groups:
            batch=[new[k,"avl_cie_net"] for k in ids if (k,"avl_cie_net") in new]
            if batch:
                numeric.append((label,*(fmt(median(float(r[k]) for r in batch)) for k in
                    ("first_network_rel_l2","middle_physics_rel_l2","raw_rel_l2",
                     "terminal_rel_l2","short_rel_l2","rel_l2")),
                    f"{sum(r.get('nn_accepted')=='True' for r in batch)}/{len(batch)}"))
        out.append(md(("材料组","第一网络","中段校正","第二网络","末段校正","短物理","交付","接受网络"),numeric))
        same_output=[]
        for label,ids,metric in (("96 件原观测",NATIVE,"rel_l2"),
                                 ("Fresnel 2005 原六组",FRESNEL_2005_IDS,"held_source_res"),
                                 ("Fresnel 2001 配平",FRESNEL_2001_IDS,"held_source_res"),
                                 ("Fresnel 2005 配平",FRESNEL_2005_BALANCED_IDS,"held_source_res")):
            for arm in LEARNED:
                items=[new[key,arm] for key in ids if (key,arm) in new]
                guarded=metric if arm=="avl_cie_net" else "guarded_"+metric
                def score(field):
                    values=[value for item in items if (value:=val(item,field)) is not None]
                    return fmt(median(values)) if values else "—"
                if items:
                    same_output.append((label,title(arm),len(items),score("raw_"+metric),score(guarded)))
        out.append("三种网络分别按原候选及各自公开守门后的结果比较，格内按观测取中位。"
                   "级联的原候选已完成中段物理，尚未经过末段抛光。\n\n")
        out.append(md(("组","方法","观测数","原候选","守门交付"),same_output))
        out.append("原物理守门检验训练端口。互易双像素构造可让训练端口误差从 .760% 降为 0，"
                   "同时将未见源预测误差从 .862% 提升到 200%。"
                   "实际受益与代价按各自观测列出。"
                   "[解析反例](ASTRA_GATE1_REVIEW_ZH.md) · [逐例守门收益和损失](results/network_diagnostics.json)\n\n")
        diagnostic=read_json(HERE/"results/network_diagnostics.json",{})
        retrospective=diagnostic.get("long_guard_counterfactual",{}).get("observations",{})
        if retrospective:
            checks=[]
            for label,ids,key in (("R13/R14",R13_IDS+R14_IDS,"rel_l2"),
                ("Austria",AUSTRIA_IDS,"rel_l2"),("Fresnel 2005",FRESNEL_2005_IDS,"held_source_res")):
                group=[retrospective[k] for k in ids if k in retrospective and key in retrospective[k]["metrics"]]
                if group:
                    checks.append((label,f"{sum(r['accepted'] for r in group)}/{len(group)}",
                                   fmt(median(r["metrics"][key]["long"] for r in group)),
                                   fmt(median(r["metrics"][key]["selected"] for r in group)),
                                   fmt(median(r["charged_wall_s"] for r in group))))
            out.append("把守门参考改成已经付费的长纯物理，可从两份封存预测按原目标复算。"
                       "所报墙钟包含两条完整路径。\n\n")
            out.append(md(("材料组","接受网络","长物理误差中位","重选误差中位","两路墙钟中位 s"),checks))
        gain=read_json(HERE/"results/residual_gain_probe/scores.json",{})
        if gain:
            out.append(f"第一网络残差的减幅小试使用 8 个独立开发材料拟合单一增益 {gain['gain']:.3f}，"
                       "另用 8 个新材料的 96²→32² 观测封存验证。三条链各付 84 步物理预算。"
                       "固定权重的原级联和减幅链均以未经最终守门的候选评分。"
                       "[独立增益与逐件结果](results/residual_gain_probe/scores.json)\n\n")
            batch_names={"native":"原级联","gain":"单一增益","physics_84":"84 步纯物理"}
            batches=[]
            for arm,label in batch_names.items():
                batch=[r for r in gain["rows"] if r["arm"]==arm]
                batches.append((label,fmt(mean(r["rel_l2"] for r in batch)),fmt(mean(r["int_l2"] for r in batch)),
                                fmt(mean(r["iou"] for r in batch)),
                                sum(r["rel_l2"]<=.5 and r["iou"]>=.7 for r in batch)))
            out.append(md(("方法","全图 L2 均值","内部 L2 均值","IoU 均值","高质量"),batches))
    out.append("## 投稿裁决\n\n")
    if decision:
        detail=decision.partition("\n\n")[2]
        out.append(detail+"\n\n[单独裁决](DECISION_ZH.md)\n\n")
    else:
        out.append("判定等待完整证据。\n\n")
    figure_names={
        "austria_six":"Austria 六条件同色标材料图",
        "r13_high_contrast":"R13 强对比材料及反例",
        "r13_r14_basin_risk":"R13/R14 高质量与失控",
        "noise_response":"跨噪声曲线",
        "six_topologies":"六阵列 IoU",
        "six_topologies_materials":"同一材料六阵列成像",
        "pressure_6_to_8_lambda":"6λ/8λ 重建",
        "fresnel_2005_blind":"Fresnel 2005 同色标盲图",
        "fresnel_network_stages":"Fresnel 网络原图、校正与原物理守门",
        "fresnel_2001_blind":"Fresnel 2001 同色标盲图",
        "fresnel_balanced_split":"实测配平误差",
        "fresnel_balanced_materials":"Fresnel 2005 连续与交错配平盲图",
        "speed_pareto":"GPU 端到端加速",
        "electric_size_law":"电尺寸剂量",
        "network_training_curves":"同容量网络的独立验证与冻结轮次",
    }
    if args.figures.is_dir():
        out.append("## 论文图集\n\n")
        from os.path import relpath
        for name,label in figure_names.items():
            source=args.figures/(name+".png")
            if source.is_file():
                link=Path(relpath(source,args.out.parent)).as_posix()
                out.append(f"### {label}\n\n![{label}]({link})\n\n"
                           f"[PDF]({link.removesuffix('.png')}.pdf)\n\n")
    out.append("## 可复算材料\n\n"
               f"总表录入 {len(fresh)} 个新评分、{len(archive)} 行历史引用及 {len(aliases)} 行等观测别名。"
               "[全表 CSV](all_results.csv) · [派生证据与权重 ZIP](campaign_evidence.zip) · "
               "[材料级配对](results/paired_final.md) · [完整费用](results/cost_campaign.json) · "
               "[复现](REPRODUCE_ZH.md) · [训练几何和实测分割](LEAKAGE_AUDIT.json)\n\n"
               "NIE 与 Hard-CIE 在共同实盒、先验和可见截断下比较。"
               "魏–陈的 BP 与诱导电流学习提供了原始对照语境。"
               "[NIE 原论文](https://doi.org/10.1109/TAP.2016.2535492) · "
               "[CIE 原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8320915/) · "
               "[Wei–Chen BP/DCS](https://doi.org/10.1109/TGRS.2018.2869221) · "
               "[Wei–Chen ICLM](https://doi.org/10.1109/TAP.2019.2922779) · "
               "[Fresnel 原测量](https://doi.org/10.1088/0266-5611/21/6/S09)\n")
    return "".join(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ARCHIVE)
    p.add_argument("--scored",type=Path,action="append",default=[])
    p.add_argument("--gate",type=Path,default=HERE/"results/repair06_stage1_gate.json")
    p.add_argument("--initial-gate",type=Path,default=HERE/"results/stage1_gate.json")
    p.add_argument("--weights",type=Path,default=HERE/"weights/WEIGHTS_FROZEN.json")
    p.add_argument("--supplement-plan",type=Path,default=HERE/"results/tap_frozen_cuda/supplement_plan.json")
    p.add_argument("--timing",type=Path,default=HERE/"results/timing_pairs.json")
    p.add_argument("--vector",type=Path,default=HERE/"results/vector/vector_stress.json")
    p.add_argument("--pressure",type=Path,default=HERE/"results/pressure_final/manifest.json")
    p.add_argument("--krylov",type=Path,default=HERE/"results/pressure_final_krylov.json")
    p.add_argument("--decision",type=Path,default=HERE/"DECISION_ZH.md")
    p.add_argument("--out",type=Path,default=HERE/"TAP_BENCHMARK_REPORT_ZH.md")
    p.add_argument("--all-csv",type=Path,default=HERE/"all_results.csv")
    p.add_argument("--figures",type=Path,default=HERE/"figures/final")
    p.add_argument("--verify-final",action="store_true",help="Check coverage of all requested primary comparisons")
    args=p.parse_args()
    a,b,c=gather(args)
    report=assemble(args,a,b,c)
    write_csv(args.all_csv,a+b+c)
    args.out.write_text(report,encoding="utf-8")
    print(f"Archived {len(a)} / executed {len(b)} / alias {len(c)}",flush=True)


if __name__=="__main__":
    main()
