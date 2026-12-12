"""Deterministic decimal rendering of the offline score sheet."""
from pathlib import Path
import numpy as np
import csv,json

here=Path(__file__).resolve().parent
def read(name):
    with (here/name).open() as f:return list(csv.DictReader(f))

rows=read('scores.csv')
summary=json.loads((here/'summary.json').read_text())
ver=json.loads((here/'verification.json').read_text())
means=summary['medians']
trace=read('trajectory.csv')
net=read('inr.csv')
quads=read('quadratics.csv')
dec=read('decomposition.csv')
all_arms=tuple(summary['arms'])
assert all_arms==('C','D','B')
def vals(row,keys,precision='.4f'):
    return '|'.join(format(float(row[k]),precision) for k in keys)
def tab(header):
    names=header.split('|')
    lines.extend(['','|'+header+'|','|---|'+'---:|'*(len(names)-1)])
def text(x):
    lines.extend(['',x])
lines=['# 闭腔逐件结果、耗时与可核验记录','',
       '每行对应一个留出的介质，三臂共用同一份复数观测。中位数以六件为单位。H1、H2 均以带噪复波的 RMS 除以额定热噪声 RMS。按 210 秒的各臂上限执行，提前结束时保留原因。']
tab('方法|6³ Rel-L2|IoU|内部 Rel-L2|背景 RMS|H1/σ|H2/σ|拟合秒')
for arm,name in [('C','C 等权差分'),('D','D 候选边界'),('B','B 神经场边界'),('P5_C','P5 六步物理'),('P5_B','P5 六步双边'),('pm_one_stage','历史原波直接法'),('vvna_passive_cov','历史无源 Fisher')]:
    m=means[arm]
    lines.append(f'|{name}|'+vals(m,['rel_l2','iou','inside_rel_l2','bg_rms','h1_noisy_rms_over_sigma','h2_noisy_rms_over_sigma','fit_s' if arm in all_arms else 'seconds'])+'|')
text('历史四行沿用各自装配口径、求解流程和执行环境，见[历史原始记录](historical.csv)。')
text('## 所有材料与独立复波')
text('对比度阈值 .35。6³ 按粗格材料算内部与背景，12³ 复制每个预测体素至八个小单元。体积比为 6³ 预测与参考的阈值体积比。')
tab('编号及臂|6³ Rel-L2|6³ IoU|内部 Rel-L2|背景 RMS|体积比|12³ Rel-L2|12³ IoU|H1/σ|H2/σ')
ordered=sorted(rows,key=lambda r:(r['object_id'],all_arms.index(r['arm'])))
for r in ordered:
    lines.append(f"|{r['object_id'][-2:]} {r['arm']}|"+vals(r,['rel_l2','iou','inside_rel_l2','bg_rms','volume_ratio','fine_rel_l2','fine_iou','h1_noisy_rms_over_sigma','h2_noisy_rms_over_sigma'])+'|')
text('## 同机单线程实际成本')
text('拟合扣足一次完整装配费用。读出列单列两组留出重解。全额总计再加读出装配。分摊总计将两次装配分别平摊给 18 个端点。以下每列独立取中位。')
tab('臂|拟合墙钟 s|拟合 CPU s|不含装配 s|全波 s|二次步 s|坐标场拟合 s|留出重解 s|全额总计 s|分摊总计 s')
for arm in all_arms:
    lines.append(f'|{arm}|'+vals(means[arm],['fit_s','fit_cpu_s','online_ex_setup_s','physical_s','qp_s','inr_s','readout_s','pair_cost_s','cost_with_allocated_setup_s'])+'|')
text(f"母轮采集按每件 12 s 单列。拟合装配 {summary['fit_setup_s']:.3f} s，留出装配 {summary['readout_setup_s']:.3f} s。神经场逐次拟合均计入 B 的在线费用，配对训练与另行精修均为零。整批拟合与留出（含装配与存档）实际分别用时 {summary['fit_batch_s']:.3f} 与 {summary['readout_batch_s']:.3f} s，进程 CPU 分别为 {summary['fit_batch_cpu_s']:.3f} 与 {summary['readout_batch_cpu_s']:.3f} s。前处理与坐标场构造、每件起止负载、CPU 和超时详见[各件记录](scores.csv)。")
text('## 受理、拒绝与停机')
text('拟合全波数包含初值及被拒试步。末次受理为入选材料通过原波复算时的实际墙钟，已计装配。每件预算 210 秒。')
tab('编号及臂|拟合 s|末次受理 s|全波数|神经场数|受理|拒绝|迟到|最大相对 KKT|停机')
status={'no_descent_eight_dampings':'八档无双下降','relative_step':'相对步长','two_small_sse_drops':'两次微降','wall_limit':'限时'}
for r in ordered:
    p='|'.join(str(r[k]) for k in ('physics_evals','inr_calls','accepted','rejected','late'))
    lines.append(f"|{r['object_id'][-2:]} {r['arm']}|{float(r['fit_s']):.3f}|{float(r['last_accept_s']):.3f}|{p}|{float(r['max_kkt_rel']):.2e}|{status[r['stop']]}|")
text(f"本批共计 {len(trace)} 个拟合全波状态、{len(rows)*2} 个留出状态、{len(net)} 次坐标拟合、{len(quads)} 个带盒约束的二次子问题。最大相对原方程残差 {summary['max_state']:.3g}，最大散射奇异值 {summary['max_sv']:.8f}。H1、H2 单组 99.5% 白噪声参考分别为 {summary['h1_limit']:.4f}σ 和 {summary['h2_limit']:.4f}σ。")
text('## 预测封存后的独立复算')
text('下表固定标签和预测。粗格项取 6³ 参考材料正演减去 12³ 造波真值，估计项取粗格预测减去粗格参考。两项均为无噪复数误差，以 σ 计。方向余弦使用复内积实部。')
tab('编号及臂|H1 粗格|H1 估计|H1 余弦|H1 合成|H2 粗格|H2 估计|H2 余弦|H2 合成')
for r in ordered:
    cells=[next(p for p in dec if p['object_id']==r['object_id'] and p['arm']==r['arm'] and p['group']==group) for group in ('h1','h2')]
    lines.append(f"|{r['object_id'][-2:]} {r['arm']}|"+"|".join(vals(cell,['mesh_rms','estimate_rms','cosine','clean_rms'],'.3f') for cell in cells)+'|')
text('[逐物体原分](scores.csv) · [配对差值](deltas.csv) · [原波轨迹](trajectory.csv) · [二次步记录](quadratics.csv) · [神经场记录](inr.csv) · [计时与封存摘要](summary.json) · [反向核验](verification.json) · [误差分解](decomposition.csv)')
(here/'TABLES_ZH.md').write_text('\n'.join(lines)+'\n')
