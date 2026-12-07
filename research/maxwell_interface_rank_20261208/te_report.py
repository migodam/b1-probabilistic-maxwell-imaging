"""Generate the TE results section from sealed score receipts."""
import json

from te_invert import ARMS
from te_setup import BASE, HERE, RESULT

TITLES=("胞均+等扫","共享迹+等扫","胞均+OED","共享迹+OED","DBIM–TV+OED","DBIM–TV 旧观测")
RESULTS=("hold_port","hold_freq")


def pair(item,arm):
    return [next(row for row in item["rows"] if row["arm"]==arm and row["view"]==view) for view in RESULTS]


def short(id):
    return id.split("_")[-2].upper()


def passage(item,arm,key):
    return all(row[key] for row in pair(item,arm))


def compile_report(primary, extra, continuation, design, endpoint, finer):
    s=["# 四件全新 TE 盲体的独立留出", "",
       "32² 固定母网，2×2 同后端几何，另加两条经典像素 DBIM–TV。训练时仅传独立 "
       "拟合数据；完成全部候选封存后，统一打开十个未见源收复通道和第三频两组清洁及带噪复波。"
       "实验采用已知接收波图表的自由空间 TE 平面发射，未模拟未知设备漂移与物理负载。", "",
       "四件原始数据独立于前轮利好标本。所有源与接收依同一母体配对。"
       "波形由 151 基频点每波长保守有限体积生成，并用 107 点版本核查；"
       "采集 proper 复高斯噪声 σ=0.010。旧通道 6 发 10 收测第二次，与新块 6 发 10 收匹配快照数。"
       "第三频 1.44 倍基频只进入评分。几何臂采用公共双矩形分区图，在线未知各件的中心、转角和拓扑。", "",
       "## 逐件结果", "",
       "每格依次是 256² 连续重采样材料相对 L₂、原频未见带噪误差／σ、第三频带噪误差／σ。"
       "预测用对应的反演传播算子，独立 FVM 重解另列。", "",
       "| 母体 | "+" | ".join(TITLES)+" |",
       "| --- | "+" | ".join(["---:"]*len(TITLES))+" |"]
    for item in primary["objects"]:
        cells=[]
        for a in ARMS:
            p,q=pair(item,a)
            cells.append(f"{p['material_rel_l2']:.3f} · {p['raw_sigma']:.2f} · {q['raw_sigma']:.2f}")
        s.append("| "+short(item["id"])+" | "+" | ".join(cells)+" |")
    s.extend(["","### 同一封存材料的独立 FVM 重解","",
              "| 母体 | "+" | ".join(TITLES)+" |",
              "| --- | "+" | ".join(["---:"]*len(TITLES))+" |"])
    for item in primary["objects"]:
        cells=[]
        for a in ARMS:
            p,q=pair(item,a)
            cells.append(f"{p['external_rescore_raw_sigma']:.2f} / {q['external_rescore_raw_sigma']:.2f}")
        s.append("| "+short(item["id"])+" | "+" | ".join(cells)+" |")
    s.extend(["","| 共同双留出门 | "+" | ".join(TITLES)+" |",
              "| --- | "+" | ".join(["---:"]*len(TITLES))+" |"])
    for label,key in (("生产正演 ≤1.253σ","native_gate_1p253"),("FVM 重解 ≤1.253σ","external_gate_1p253"),
                      ("生产正演 ≤3σ","native_gate_3"),("FVM 重解 ≤3σ","external_gate_3")):
        s.append("| "+label+" | "+" | ".join(f"{sum(passage(q,a,key) for q in primary['objects'])}/4" for a in ARMS)+" |")
    s.extend(["","![四件独立材料与共享色标](te_blind_materials.png)","",
              "![双留出原波与 FVM 重解](te_blind_waves.png)","",
              "## 真连续材料的前向误差", "",
              "先固定真连续材料再换传播离散。每格依次为未见角度／新频误差除以同一 σ。", "",
              "| 母体 | 107 与 151 FVM 参考差 | 旧胞均 | 新共享切向迹 |",
              "| --- | ---: | ---: | ---: |"])
    for item in primary["objects"]:
        o=item["oracle"]
        vals=[" / ".join(f"{o[k][v]:.3f}" for v in RESULTS)
              for k in ("truth_retained_reference_gap","old_true_material","new_true_material")]
        s.append("| "+short(item["id"])+" | "+" | ".join(vals)+" |")
    s.extend(["","## 合法训练触发的初值干预",""])
    if extra:
        s.extend(["只按两条共享迹主臂有没有训练残差高于 8σ 决定。"
                  "原四臂保留。新共同初值从公开居中矩形字典的远场平移近似中选出八个候选，"
                  "再用真实 Base 波、同一 P2 外场和两种传递做原方程复查。"
                  "端点仍以各臂合法训练代价选定。字典没有调用私有母体。","",
                  "| 母体 | 臂 | 拟合原 → 重启 | 材料 L₂ 原 → 重启 | 独立带噪原频／第三频 原 → 重启 |",
                  "| --- | --- | ---: | ---: | ---: |"])
        for item in extra["objects"]:
            init=next(q for q in primary["objects"] if q["id"]==item["id"])
            for a in ARMS[:4]:
                w0,w1=pair(init,a),pair(item,a)
                s.append(f"| {short(item['id'])} | {TITLES[ARMS.index(a)]} | "
                         f"{w0[0]['fit_sigma']:.2f} → {w1[0]['fit_sigma']:.2f} | "
                         f"{w0[0]['material_rel_l2']:.3f} → {w1[0]['material_rel_l2']:.3f} | "
                         f"{w0[0]['raw_sigma']:.2f}/{w0[1]['raw_sigma']:.2f} → "
                         f"{w1[0]['raw_sigma']:.2f}/{w1[1]['raw_sigma']:.2f} |")
    else:
        s.append("初值干预尚无已封存评分。")
    if continuation:
        s.extend(["","## 仅用原频的暖启动","",
                  "由合法拟合触发。总 27 次评估分给原频 14 次、原频与 OED 新频 13 次。"
                  "未使用同孔径重复扫描的额外波。",
                  "","| 母体 | 拟合 同时开频 → 延拓 | 独立带噪原频／第三频 同时开频 → 延拓 |",
                  "| --- | ---: | ---: |"])
        for item in continuation["objects"]:
            init=next(q for q in primary["objects"] if q["id"]==item["id"])
            w0,w1=pair(init,"fitted_oed"),pair(item,"fitted_oed")
            s.append(f"| {short(item['id'])} | {w0[0]['fit_sigma']:.3f} → {w1[0]['fit_sigma']:.3f} | "
                     f"{w0[0]['raw_sigma']:.2f}/{w0[1]['raw_sigma']:.2f} → "
                     f"{w1[0]['raw_sigma']:.2f}/{w1[1]['raw_sigma']:.2f} |")
    s.extend(["","## 条件信息和误差账本","",
              f"两个公开 6 维平滑锚的设计最坏增益，等扫重复 {design['worst']['repeat']:.4f}，"
              f"新增 1.28 f₀ 为 {design['worst']['high_freq']:.4f}。"
              "观测阵列与新频通过公共开发切线冻结。固定图表下没有额外标定干扰参数。"
              "该数值不能自动控制新双矩形 12 维空间。"])
    if endpoint:
        s.extend(["","使用已由合法波选出的每件共享迹+OED 端点，重算完整 12 维几何切线。"
                  "每格为等扫／OED，对同一切线取总向量单位。","",
                  "| 母体 | 未见角度 | 第三频 |","| --- | ---: | ---: |"])
        for ident,p in endpoint.items():
            def pretty(g):
                x=p[g]
                return " / ".join(f"{d['gain']:.3f}" if d["gain"] is not None else "∞" for d in x.values())
            s.append(f"| {short(ident)} | {pretty('independent_angle')} | {pretty('independent_freq')} |")
    s.extend(["","以同一封存材料的独立 151 点 FVM 输出拆分清洁误差。"
              "记 $b_{\\rm field}=y_{32}(\\hat x)-y_{151}(\\hat x)$、"
              "$b_{\\rm mat}=y_{151}(\\hat x)-y_{151}(x_*)$。"
              "两者的复波向量精确相加，二次误差保留交叉项。参考网格差单列，不充当连续极限误差上界。"
              "给定合法选出的预测，观测噪声独立，因此非中心 χ² 通过率对 151 点生成口径成立。"
              "达到 90% 单组过线所需清洁总偏差 ≤0.327σ。","",
              "| 母体，共享迹+OED | 组 | 传播分量 | 重建材料分量 | 二次交互 | 清洁总偏差 | 151 点条件过线率 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for item in primary["objects"]:
        for row in pair(item,"fitted_oed"):
            s.append(f"| {short(item['id'])} | {row['view']} | {row['discrete_sigma']:.3f} | "
                     f"{row['recovered_material_sigma']:.3f} | {row['clean_sigma_squared_interaction']:+.3f} | "
                     f"{row['clean_sigma']:.3f} | {row['pass_probability_1p253_conditional_on_fine_mean']:.4f} |")
    if finer:
        ref=finer["views"]
        k0,k2=ref["hold_port"],ref["hold_freq"]
        s.extend(["",f"首件近 90% 线的 {short(finer['id'])} 保持原预测，单独用 191 点真材料参考重算。"
                  f"151→191 的两组清洁参考差分别为 {k0['truth_151_to_191_sigma']:.4f} 和 "
                  f"{k2['truth_151_to_191_sigma']:.4f}σ；固定预测的清洁偏差为 "
                  f"{k0['production_clean_bias_to_191_sigma']:.4f} 和 {k2['production_clean_bias_to_191_sigma']:.4f}σ。"
                  f"按 191 点中心的反事实通过率为 {k0['counterfactual_probability']:.2%} 和 "
                  f"{k2['counterfactual_probability']:.2%}。原冻结带噪通过数沿用 151 点观测及同一随机实现。"])
    s.extend(["","## 复现","",
              "在线求解只读 te_legal 下的测量。评分脚本要求四件原候选全部封存。"
              "重复观测用逐通道均值及 √2 权重，删掉对候选相同的常数。"
              "两种求解的原停机分别为 27 次全波 GN 评估和 13 次像素 DBIM 再线性化；"
              "固定拓扑上联合平移、宽度、转角及介电对比度的中心差分，旧胞均与共享迹分别达 1.81×10⁻⁹ 和 4.60×10⁻⁹。"
              "穿过切拓扑事件时重新分片。完整 RHS 与实际墙钟保留在逐物体账本。频率增加需要新状态因子，故算力也随之增加。"
              "并行同机墙钟受其他任务争用，不将小差异解释成端到端加速。","",
              "T04 的独立 FVM 评分保留同一 151 点离散方程，改用对称最小度重排序并验证原方程残差。"
              "公开测试的 308,025 自由度同矩阵因子和回代从 26.97 s 降到 14.62 s，"
              "LU 非零元从 39,905,249 降到 20,227,296，复波相对差 5.83×10⁻¹⁴。"
              "前三件已用普通 COLAMD 完成，保留其费用；T04 可用任一重排序复现。",
              "",
              "    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1"])
    for script in ("generate","derivative","invert","restart","continuation","score","score --restarts",
                   "score --continuation","post_design","reference_profile","reference_continuum","figures","report"):
        a,_,b=script.partition(" ")
        s.append(f"    python research/maxwell_interface_rank_20261208/te_{a}.py"+(" "+b if b else ""))
    s.extend(["","[冻结协议](te_FREEZE_ZH.md) · [分组分项数表](te_blind_results.json)"])
    return "\n".join(s)+"\n"


def main():
    primary=json.loads((RESULT/"results.json").read_text())
    rest=(RESULT/"restarts"/"results.json")
    extra=json.loads(rest.read_text()) if rest.exists() else None
    early=(RESULT/"continuation"/"results.json")
    continuation=json.loads(early.read_text()) if early.exists() else None
    design=json.loads((BASE/"te_design.json").read_text())
    end=(RESULT/"endpoint_design.json")
    endpoint=json.loads(end.read_text()) if end.exists() else None
    check=(RESULT/"finer_191_reference.json")
    finer=json.loads(check.read_text()) if check.exists() else None
    document=compile_report(primary,extra,continuation,design,endpoint,finer)
    (HERE/"te_REPORT_ZH.md").write_text(document)
    output=dict(primary=primary,restarts=extra,continuation=continuation,design=design,
                endpoint_design=endpoint,finer_reference=finer)
    (HERE/"te_blind_results.json").write_text(json.dumps(output,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
