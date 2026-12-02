"""Build the numerical Chinese report from sealed, independently scored arrays."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from contract import ARMS, VIEW_NAMES

ROOT = Path(__file__).resolve().parents[1]
LABEL = dict(zip(ARMS, ('逐频 DBIM','无色散跳频 DBIM','无色散全频 DBIM',
                        '单极全频','双极全频','低频→双极全频'),strict=True))
VIEW = dict(zip(VIEW_NAMES, ('满环 5%','半环 5%','满环 10%','半环 10%'),strict=True))
RELEASE='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/dir2-multifreq-debye-20261202'


def json_at(name):
    return json.loads((ROOT/name).read_text())


def point_interval(item, ci='ci_95'):
    return f'{item["mean"]:.3f} [{item[ci][0]:.3f}, {item[ci][1]:.3f}]'


def effect(item):
    return f'{item["delta"]:+.3f} [{item["ci_95"][0]:+.3f}, {item["ci_95"][1]:+.3f}]'


def picture(filename, alt, cap):
    return f'<figure><img src="figures/{filename}" loading="lazy" alt="{alt}"><figcaption>{cap}</figcaption></figure>\n'


def mean(rows, label):
    return float(np.mean([float(r[label]) for r in rows]))


def section_technical(dev, offline):
    lines = ['## 固定工作点和独立网格','',
             '前序闭壳的反馈为核直接辐射的 1.83 倍，复方向余弦 −0.846。随后固定估计状态出现 Debye 弱方向翻正，但六频盲解仍漏核。Neon 在隔离 CLI 对已公开数组重放，截秩的 +4.29 方向量在保留全秩时仍为正（+1.64），量级却明显降低。该历史量只指固定状态的已知弱方向。 '
             '[早期病理标本](../tm_scattering_pathology_20261202/) · [宿主条件实验](../host_decoupled_weak_target_20261202/)','',
             '本轮在三个公开开发宿主的同一原频状态计算几何、壳材频谱和全空间液体导数。核位置与形状在这一步离线已知。带内五频物理谱以实化白化后的同一核空间比较，共用几何 nuisance，这是对局部方向的数值检验。','',
             '| 开发宿主 | 自由逐频投影最小角 → 双极约束 | 净删核白化距离 | 自由逐频投影后 → 双极投影后 | 32²／64² 综合逆模型误差占噪声范数 | 独立细网净删核端口占噪声范数 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for i,h in zip((1,2,4),dev,strict=True):
        d=h['view']['full05']
        t=d['whole_band_and_individual']
        free,dual=t['frequency_free'],t['dual']
        lines.append(f'| DEV-{i} | {free["min_angle_deg"]:.2f}° → {dual["min_angle_deg"]:.2f}° '
                     f'| {d["known_core_fine_d"]:.2f} | {free["fine_exact_core_projected_d"]:.2f} → '
                     f'{dual["fine_exact_core_projected_d"]:.2f} | {d["grid"]["32"]["coarse_fraction_noise"]:.3f}／'
                     f'{d["grid"]["64"]["coarse_fraction_noise"]:.3f} | '
                     f'{d["grid"]["32"]["fine_core_delta_over_noise"]:.3f} |')
    lines += ['', picture('development_weak_subspace.png','同一开发真态的干扰与核条件角及投影净信号',
             '预设一条已知核方向的白化基准为 d=2.486。未知坐标搜索另由开发阴性阈值控制。'),
             f'所有确认采集的线性方程相对残差最大为 {offline["max_generating_equation_residual"]:.2e}。'
             '开发表另保留跨网格对净核差的扰动、绝对每频噪声、条件奇异谱、幅度和干扰近似系数。'
             '已知两材料能区分时，仍可能在未知真实壳的盲读出中产生误报或漏报。','',
             '[开发方向与网格原表](development/DEV_PHYSICS.json) · [求解器复用](NINE_POINT_OPERATOR_ZH.md)','']
    wide=json_at('development/DEV_WIDE_PHYSICS.json')[0]['view']
    bath=json_at('development/DEV_BATH_CONTROL.json')
    qualification=json_at('development/reference/acquisition_receipt.json')['qualification_128']
    shift=max(v for h in qualification for v in h['relative_by_band'])
    lines += ['### 空间宿主、匹配液与尺度对照','',
              f'加入 {wide["full05"]["center_count"]} 个实际 16² 壳基中心，各方法共用同一空间基、几何与液体梯度。'
              '这一步由离线开发几何选定壳支持。前向盲解使用共同宽域。','',
              '| 压力开发件 | 自由逐频 d | 双极 d | 平坦 d | 自由逐频最小角 | 双极最小角 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,k in wide.items():
        modes=k['methods']; a,b,c=(modes[x] for x in ('frequency_free','dual','flat'))
        lines.append(f'| {VIEW[name]} | {a["known_core_finite_projected_d"]:.3f} '
                     f'| {b["known_core_finite_projected_d"]:.3f} | {c["known_core_finite_projected_d"]:.3f} '
                     f'| {a["min_angle_deg"]:.3f}° | {b["min_angle_deg"]:.3f}° |')
    lines += ['', '这些是允许任意有符号局部补偿的线性投影。双极比自由逐频保留更多核方向，'
              '在半环压力下仍低于 2.486 的已知模板基准。平坦干扰空间更小，保留更高的 d，'
              '同时其真实有效频谱拟合误差须另计。', '',
              f'同介质与同浴的四个 DEV 96²→128² 全端口差最大为 {100*shift:.3f}%。'
              f'压力 DEV 固定几何重解无漂与真漂移浴，半环 10% 下含漂移两假设 d 为 {bath["drift_field_d"]:.2f}，'
              f'全端口浴扰动 d 为 {bath["drift_total_effect_d"]:.2f}，核净差本身的变化 d 为 '
              f'{bath["drift_core_difference_effect_d"]:.2f}。'
              '几何与宿主都是公开开发配置。确认组始终隐藏实际液体参数，而非零漂移的配对反演。','',
              '[宽壳物理比较](development/DEV_WIDE_PHYSICS.json) · [单物体配对浴干预](development/DEV_BATH_CONTROL.json)','']
    bound_path = ROOT/'development/DEV_WIDE_PHYSICAL_SPHERE.json'
    if bound_path.exists():
        bounded=json_at('development/DEV_WIDE_PHYSICAL_SPHERE.json')[0]['view']['half10']['methods']
        ab = ('frequency_free','dual','flat')
        values = [bounded[a]['bounded_physical_sphere'] for a in ab]
        txt = '、'.join(f'[{u["dual_residual_lower_d"]:.3f}, {u["feasible_residual_upper_d"]:.3f}]'
                       for u in values)
        peak=bounded['dual']['bounded_local_compensation']['peak_center_required_spectral_rms_unbounded']
        lines += [f'把每个壳中心的五频谱扰动 RMS 限在 0.25，形变与两个浴方向也限幅。'
                   f'半环 10% 的自由、双极、平坦剩余 d 的凸对偶下界与可行上界依次为 {txt}。'
                   f'无限制双极最小范数补偿的最大单中心谱改动为 {peak:.1f}。'
                   '小幅局部线性补偿与完全自由投影的可行范围差别很大。'
                   '该证书只适用于固定状态、给定 55 中心和线性模型。'
                   ' [共同 RMS 球与数值对偶](development/DEV_WIDE_PHYSICAL_SPHERE.json)','']
    pure_tau=json_at('development/DEV_TAU_CONTROL.json')['rows']
    lines += ['### 固定材料其余物理量，仅改变弛豫时间','',
              '| 壁 τ / 核 τ（ps） | 精确删核 d | 删核复方向变化 d | 全复场变化 d | 单极／双极核谱误差 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for r in pure_tau:
        lines.append(f'| {r["wall_tau_ps"]:.1f} / {r["core_tau_ps"]:.1f} | {r["removal_signed_d"]:.3f}'
                     f' | {r["removal_signature_change_vs_original_d"]:.3f} | {r["full_field_difference_vs_original_d"]:.3f}'
                     f' | {r["core_spectral_relerror"]["single"]:.3f}／{r["core_spectral_relerror"]["dual"]:.3f} |')
    lines += ['', '四组都使用同一个真浴、几何、ε∞、Δε、电导、端口和绝对噪声。'
              '壁的弛豫时间改变足以改变全场，但这件标本的核 τ 对删核复方向的改变更大。'
              '单极精确落在 125 ps 时可恢复该纯核谱。双固定基更能拟合此例的 40.5 ps 核，仍有残余。'
              '这是已知开发工作点的物理反事实。 [纯 τ 对照](development/DEV_TAU_CONTROL.json)','']
    return lines


def result_tables(stats):
    g=stats['four_view_equal_weight']
    rows=['## 四视图联合读数','',
          '| 方法 | AUC（95% CI） | 任一视图误报（六阴性，精确 95% CI） | 核内复材料 RMS | 相对复对比误差 | 门控 IoU | 新源×新收 NRMSE |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for a in ARMS:
        r=g[a]
        fpr=r['any_view_fpr']; lo,hi=fpr['exact_95']
        rows.append(f'| {LABEL[a]} | {point_interval(r["roc_auc"])} | {fpr["hits"]}/6 '
                    f'[{lo:.3f}, {hi:.3f}] | {point_interval(r["weak_complex_rms"])} '
                    f'| {point_interval(r["physical_contrast_relative_error"])} '
                    f'| {point_interval(r["iou_gated"])} | {point_interval(r["field_held_clean"])} |')
    rows += ['',picture('independent_host_intervals.png','六个方法的 AUC、对比、门控 IoU 及双留出 95% 区间',
                '正例连续量先对每个宿主的四个视图等权。AUC 以四个原始分数的材料内均值排序。'),
             '## 层别 ROC 与固定阈值','',
             '| 视图 | 方法 | AUC（95% CI） | 检出 | 误报（精确 95% CI） | 新源×已见收 | 已见源×新收 | 新源×新收 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name in VIEW_NAMES:
        for a in ARMS:
            r=stats['by_view'][name][a]
            lo,hi=r['fpr_95_exact']
            x1,x2=r['roc_auc_95']
            rows.append(f'| {VIEW[name]} | {LABEL[a]} | {r["roc_auc"]:.3f} [{x1:.3f}, {x2:.3f}] '
                        f'| {r["true_pos"]}/16 | {r["false_pos"]}/6 [{lo:.3f}, {hi:.3f}] '
                        f'| {r["field_held_source_only_clean"]["mean"]:.3f} '
                        f'| {r["field_held_receiver_only_clean"]["mean"]:.3f} '
                        f'| {r["field_held_clean"]["mean"]:.3f} |')
    rows += ['',picture('roc_by_view.png','四个采集条件的 ROC 及预冻结阈值落点',
                '点为七个开发材料中的三个无核对照校准出的阈值。在确认集上保持固定。'),
             '## 同宿主配对差','',
             '| A 减 B | Δ AUC | Δ 相对复对比误差 | Δ 门控 IoU | Δ 新源 | Δ 新收 | Δ 双留出 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for ab, values in stats['four_view_equal_weight_contrasts'].items():
        a,b=ab.split('_minus_')
        cells=[effect(values[k]) for k in ('roc_auc','physical_contrast_relative_error','iou_gated',
                'field_held_source_only_clean','field_held_receiver_only_clean','field_held_clean')]
        rows.append('| '+LABEL[a]+' − '+LABEL[b]+' | '+' | '.join(cells)+' |')
    rows += ['', '这些区间由 4,000 次同宿主重采样得出。六个阴性与各自阳性始终同抽。'
                 '新源、新收以及双留出以跨频复场 NRMSE 计入，比较时同一臂材料代回同一名义浴全波。']
    return rows


def regional(rows, exhibits, oracle):
    lines=['## 材料图、真实异弛豫和已见失配','',
           '| 视图 | 共同色标图集 |','| --- | --- |']
    for name in VIEW_NAMES:
        lines.append(f'| {VIEW[name]} | [第 1 页](figures/atlas_{name}_1.png) · [第 2 页](figures/atlas_{name}_2.png) |')
    lines += ['', '每页的白线为真壳，青线为真核，黄线为公共核分数过阈的恢复位置。'
                   '全部 22 个材料在每一孔径、噪声下都有独立面板。以下三张三通道图按封存预测中的最大有效重叠、压力反例、'
                   '同壳阴性最大阈值超额离线标出。整包与逐对象表同时保留未选样本。','']
    o={r['id']:r for r in oracle}
    for exemplar,key in [('最大门控重叠样本','best_observed_overlap'),
                         ('真实谱失配压力反例','hard_spectral_case'),('同壳阴性代表','paired_negative')]:
        r=exhibits[key]; ident=r['id']
        s=next(p for p in rows if p['id']==ident and p['view']==r['view'] and p['arm']=='dual')
        tau_wall=o[ident]['true_wall_parameters'][2]; tau_core=o[ident]['true_weak_parameters'][2]
        ex=f'H{r["cluster"]+1:02d} {VIEW[r["view"]]}'
        lines += [f'### {exemplar} · {ex}', '',
                  f'双极解的核分数 {float(s["score"]):.3f}，冻结阈值 {float(s["threshold"]):.3f}。'
                  f'门控 IoU {float(s["iou_gated"]):.3f}，双留出 NRMSE {float(s["field_held_clean"]):.3f}。']
        if int(s['positive']):
            flat=o[ident]['phys_spectral']['flat']['weak']['relative_spectral']
            single=o[ident]['phys_spectral']['single']['weak']['relative_spectral']
            dual=o[ident]['phys_spectral']['dual']['weak']['relative_spectral']
            lines.append(f'真壳 τ={tau_wall:.1f} ps，真核 τ={tau_core:.1f} ps，'
                         f'σ={o[ident]["true_wall_parameters"][3]:.3f} S/m 的真壁。'
                         f'纯核谱的最佳离线拟合相对误差为无极 {flat:.3f}、单极 {single:.3f}、双极 {dual:.3f}。'
                         f'盲图局部复对比误差为 {float(s["physical_contrast_relative_error"]):.3f}。')
        lines.extend(['',picture(f'channels_{key}.png',f'{exemplar} ε∞、色散和电导图',
                     '三组色标分别固定为 ε∞ 3–9、幅之和 0–6、σ 0–0.70 S/m。'),''])
    lines+=['| 双极全频分层 | 独立宿主 | 相对复对比误差均值 | 门控 IoU | 双留出 NRMSE |',
             '| --- | ---: | ---: | ---: | ---: |']
    q=[r for r in rows if int(r['positive']) and r['arm']=='dual']
    for category, condition in [('常规异弛豫',lambda r:not int(r['hard'])),
                                ('高损耗且极点外推',lambda r:int(r['hard'])),
                                ('有角向缺口',lambda r:int(r['gap_degrees'])>0),
                                ('完整闭合壁',lambda r:int(r['gap_degrees'])==0)]:
        v=[r for r in q if condition(r)]
        n=len({r['cluster'] for r in v})
        lines.append(f'| {category} | {n} | {mean(v,"physical_contrast_relative_error"):.3f} '
                     f'| {mean(v,"iou_gated"):.3f} | {mean(v,"field_held_clean"):.3f} |')
    positives=[r for r in oracle if r['positive']]
    scalar_iou=np.median([r['spatial_iou_using_detector'] for r in positives])
    scalar_rms=np.median([r['spatial_weak_rms'] for r in positives])
    lines += ['', f'使用离线真值把五频复谱直接投影到 16² 共同空间，给真实目标几何及同一公共读出一个宽松对照。'
              f'有核件中位读出 IoU {scalar_iou:.3f}，核内复 RMS {scalar_rms:.3f}。'
              '这种计算允许按频复值自由拟合且读真值，只用于表示误差的参照。','']
    lines += ['', '高损耗组同时改变 τ 与 σ，所以观测差不能归给其中一个因素。'
              '高损耗/缺口的样本共同发生时也留在同一个配对表里。前向已使用背景漂移，反演固定名义浴。'
              '没有独立的零漂移盲干预，背景的影响不能从样本间关系推出因果。',
              '', '[逐对象及分区原表](blind_scores/signed_scores.csv) · [离线材料基与谱失配](blind_scores/spatial_and_material_model_oracles.json)','']
    return lines


def compute_cost(stats,rows,receipt):
    g=stats['four_view_equal_weight']
    lines=['## 等墙钟和全波重解成本','',
           '| 方法 | 在线全成本秒（含读写） | 过程 CPU 秒 | 实际精确分解数 | 候选完成秒 | 独立端口外部评分秒 |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for a in ARMS:
        r=g[a]
        vals=[point_interval(r[k]) for k in ('all_required_wall_s','cpu_s','factors','candidate_s','held_predictions_wall_s')]
        lines.append('| '+LABEL[a]+' | '+' | '.join(vals)+' |')
    lines+=['',f'名义预算每臂 9 秒。所有 {receipt["n_records"]} 个确认预测均通过预算截止判定。'
             f'同一任务内入射、端口、启动初始化、尾步超时、读写的实际成本按日志保留，'
             f'正演采集墙钟为 {receipt["private_acquisition_wall_s"]:.1f} 秒。'
             '计时合同约束候选完成时间。计入磁盘写入和初始化摊销后，一些运行超过名义上限。'
             '共同求解多留 0.16 秒做输出，逐频最后一格可到第 9 秒，实耗见表。','',
             f'两阶段臂平均接受 {g["dual_staged"]["staged_accepted_low"]["mean"]:.2f} 次低频更新、'
             f'{g["dual_staged"]["staged_accepted_joint"]["mean"]:.2f} 次全带更新。'
             f'初次全带 ε∞ 缩步涉及 {g["dual_staged"]["staged_shell_soft_pixels"]["mean"]:.1f} 个恢复壳像素，'
             '该区域由低频预测确定。','',
             f'跳频在 {sum(int(r["hop_latest_band_audited"]) for r in rows if r["arm"]=="hop")}/88 条条件记录中'
             '完成最新频端点的五频回代。其余保留最接近的已验收前缀或空浴。'
             f'作为诊断的全带共同目标另在 {sum(int(r["hop_alternate_global_is_homogeneous"]) for r in rows if r["arm"]=="hop")}/88 条选择了空浴。',
             '',
             '继承的轴向 4 阶九点与本轮紧致 3×3 是两个边界合同。前者在共有前向与普通转置同一矩阵时，'
             '单分解复用相对人为再分解的五频中位墙钟加速为 64² 1.54×、128² 1.35×。'
             '独立出站解析圆柱的复端口差为 64² 2.97%–9.04%、128² 1.40%–4.60%。'
             '紧致九点 64²／128² 材料网相对重复分解的中位内核加速为 1.69×／1.54×，'
             '完整五频端口与 Jacobian 的实测墙钟为 36.16／121.25 s，过程 CPU 为 2.754／14.000 s。'
             '这组钟不含整段优化。计时期间共享 Mac 负载较高。XINAN 已登记自动等待，有受保护作业，当前表只有 Mac CPU 数据。','',
             '[算子、分母与原始收据](NINE_POINT_OPERATOR_ZH.md) · [离线评分收据](blind_scores/OFFLINE_RECEIPT.json)','']
    return lines


def build():
    stats=json_at('blind_scores/summary.json')
    receipt=json_at('blind_scores/OFFLINE_RECEIPT.json')
    oracle=json_at('blind_scores/spatial_and_material_model_oracles.json')
    ex=json_at('figures/exhibits.json')
    dev=json_at('development/DEV_PHYSICS.json')
    with (ROOT/'blind_scores/signed_scores.csv').open() as handle:
        rows=list(csv.DictReader(handle))
    g=stats['four_view_equal_weight']
    dual = g['dual']
    alpha=stats['by_view']['full05']['dual']['true_pos']
    omega=stats['by_view']['half10']['dual']['true_pos']
    detection=(dual['roc_auc']['mean']>=.80 and dual['roc_auc']['ci_95'][0]>.5
               and alpha>=12 and omega>=12 and dual['any_view_fpr']['hits']==0)
    quantification=(dual['physical_contrast_relative_error']['median_host_mean']<=.5
                    and dual['location_in_core_radii']['median_host_mean']<=1
                    and dual['iou_gated']['median_host_mean']>=.25)
    physical=stats['four_view_equal_weight_contrasts']['dual_minus_flat']
    prediction=all(physical[k]['ci_95'][1]<=.01 for k in
                   ('field_held_source_only_clean','field_held_receiver_only_clean'))
    verdict='GO' if detection and quantification and prediction else 'NO-GO'
    lines=['# 多频 Debye 能否穿透有损闭壳盲检弱核？','',
           f'**TAP/TMTT 主张裁决 {verdict}。** 在 16 个独立有核宿主及六个同壳阴性中，'
           f'双极五频原频反演的四视图综合 AUC 为 {point_interval(dual["roc_auc"])}。'
           f'满环 5% 检出 {alpha}/16，半环 10% 检出 {omega}/16，同壳阴性任一视图报警 '
           f'{dual["any_view_fpr"]["hits"]}/6。单个宿主四视图平均后，16 件的相对复对比误差中位数为 '
           f'{dual["physical_contrast_relative_error"]["median_host_mean"]:.3f}，门控 IoU 中位数为 '
           f'{dual["iou_gated"]["median_host_mean"]:.3f}。','',
           f'[原始数组与复现包]({RELEASE}) · [冻结方案](FROZEN_PROTOCOL_ZH.md) · '
           '[预冻结裁决条件](ASTRA_GATES_ZH.md) · [理论](THEORY_DEBYE_WEAK_CORE_ZH.md) · [复现](REPRODUCE_ZH.md)','',
           '22 个材料各四个视图，六臂各一份封存预测。初值只有名义浴、宽盒和源收几何。'
           '确认数据与阈值开发所用的七个材料完全分开。物理采集使用 96² 出站体积分算子，32² 九点求解器只读带噪训练复场。'
           '评分在封存后读取私有真图和三块独立端口。在线由操作系统拒绝私有目录读取和公开数据写入。','']
    delta=stats['four_view_equal_weight_contrasts']
    trial=delta['dual_minus_flat']['physical_contrast_relative_error']
    versus_pole=delta['dual_minus_single']['physical_contrast_relative_error']
    schedule=delta['dual_staged_minus_dual']['physical_contrast_relative_error']
    lines += [f'双极相对平坦联立的复对比误差差值为 {effect(trial)}，对单极为 {effect(versus_pole)}。'
              f'两阶段相对直接双极为 {effect(schedule)}。'
              '这些是同宿主、相同条件和墙钟范围内的效应。','',
              '[开发跳频勘误](DEV_ERRATA_ZH.md) · [Neon 隔离回读](NEON_REVIEW_SUMMARY_ZH.md) · [XINAN 自动等待](GPU_QUEUE_ZH.md)','']
    lines+=section_technical(dev,receipt)
    lines+=result_tables(stats)
    lines+=regional(rows,ex,oracle)
    lines+=compute_cost(stats,rows,receipt)
    lines+=['## 裁决依据','',
             f'- 冻结盲检门 **{"通过" if detection else "未通过"}**。主 AUC、压力条件检出和同壳阴性须同时达到。',
             f'- 绝对定量门 **{"通过" if quantification else "未通过"}**。核中心误差中位数为 '
             f'{dual["location_in_core_radii"]["median_host_mean"]:.3f} 个等效核半径。局部复对比误差与门控 IoU 见首页。',
             f'- 独立端口非劣门 **{"通过" if prediction else "未通过"}**。两个单侧留出的相对联合无色散区间上界须各不超过 0.01。','',
             '[Astra 科研裁决](ASTRA_VERDICT_ZH.md) · [独立 Sol 核验](INDEPENDENT_SOL_RECEIPT_ZH.md) · [交接](CHAT_HANDOFF.md)']
    (ROOT/'REPORT_DIR2_ZH.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    build()
