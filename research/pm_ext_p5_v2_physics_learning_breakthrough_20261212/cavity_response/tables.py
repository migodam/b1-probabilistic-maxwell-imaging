"""Render the complete offline scorecard from archived CSV without rerunning inversion."""
from pathlib import Path
import csv
from collections import Counter
here=Path(__file__).resolve().parent
def records(name):
    with (here/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
arms=('C0','F','Z','D','B','W')
scores={(r['object_id'],r['arm']):r for r in records('scores')}
stages={(r['object_id'],r['arm']):r for r in records('stages')}
ordered=sorted(scores,key=lambda x:(x[0],arms.index(x[1])))
assert len(scores)==36 and scores.keys()==stages.keys()
output=['# 高 Q 闭腔逐件记录','','[结论](REPORT_ZH.md) · [推导](THEORY_ZH.md) · [复算](HANDOFF_ZH.md) · [36 行原表](scores.csv) · [18 条观测](inputs.csv)','',
    '编号为 pmpc09_3d_01 至 06 的后两位。C0 为均值直接法，F 为历史同结构神经细化，Z 取零引导，D 为三线性，B 为过滤后的神经引导，W 允许均值移动。每个端点用自身的 12³ 材料读出两组复波。','']
def table(columns):
    xs=columns.split(' ')
    output.extend(['|'+'|'.join(xs)+'|','|---|'+'---:|'*(len(xs)-1)])
def add(*values):
    output.append('|'+'|'.join(map(str,values))+'|')
def fields(r,string,form='.5f'):
    return tuple(format(float(r[k]),form) for k in string.split())
output.extend(['## 实际细格、体积和复波','','内误差以真目标内部的材料二范数归一。背景为真目标之外的材料 RMS。体积比为重建与真值的 χ≥0.35 体素数之比，交、误、漏分别为命中、误报和漏报的体素数。H1 与 H2 是每个复数的均方根误差除以 0.0002。',''])
table('件 臂 Rel-L2 IoU 内误差 背景 体积比 交 误 漏 H1 H2')
for k in ordered:
    obj,a=k;r=scores[k]
    add(obj[-2:],a,*fields(r,'fine_rel_l2 fine_iou fine_inside_rel_l2 fine_bg_rms fine_volume_ratio'),r['tp'],r['fp'],r['fn'],*fields(r,'h1 h2'))
output.extend(['','## 粗格读出','','F、Z、D、B 均值数组与 C0 一致。W 在同一阈值分割内允许均值移动。粗格评分用母数据独立给出的 6³ 标签，细格真值的块均值另计。',''])
table('件 臂 Rel-L2 IoU 内误差 背景 体积比')
for k in ordered:
    obj,a=k;r=scores[k]
    if a in ('C0','W'):
        add(obj[-2:],a,*fields(r,'rel_l2 iou inside_rel_l2 bg_rms volume_ratio'))
    else:
        assert fields(r,'rel_l2 iou inside_rel_l2 bg_rms volume_ratio','.16g')==fields(scores[obj,'C0'],'rel_l2 iou inside_rel_l2 bg_rms volume_ratio','.16g')
output.extend(['','## 双波与形态联合判定','','左臂减右臂。双波须各自严格下降，两格 Rel-L2 须各自不增，IoU 须各自不降。分数在显示前按全精度判定。仅当不同的材料端点均在预算内时有效。完整差值见 [66 组配对](deltas.csv)。',''])
table('件 比较 ΔH1 ΔH2 细格ΔL2 细格ΔIoU 粗格ΔL2 粗格ΔIoU 联合')
for r in records('deltas'):
    add(r['object_id'][-2:],r['contrast'],*fields(r,'h1 h2 fine_rel_l2 fine_iou rel_l2 iou','+.5f'),'通过' if r['all_six']=='True' else '未过')
output.extend(['','## 受理和停止记录','','6³、12³ 均值段和细化段均给受理次数除以实际试探次数。均值试探不包括每格的初始读出。原波 SSE 用拟合复波实、虚部各自噪声尺度归一后求平方和。止因“均值”或“细化”表示达到该段预定步数，“非降”表示下一次线性化不再给原波下降方向。完整记录见 [阶段](stages.csv)、[每次物理读出](trajectory.csv) 和 [子问题](quadratics.csv)。',''])
table('件 臂 6³均值 12³均值 细化 回溯 终态SSE 最大VIE 均值KKT 细化KKT 止因')
reasons=dict(mean_schedule='均值',detail_schedule='细化',non_descent_linearized='非降')
for k in ordered:
    obj,a=k;r=scores[k];z=stages[k]
    steps=[z[p+'_ok']+'/'+z[p+'_probes'] if int(z[p+'_probes']) else '—' for p in ('mean6','mean12','detail')]
    add(obj[-2:],a,*steps,z['backtracks'],*fields(r,'original_sse','.2f'),*fields(r,'max_vie kkt_mean kkt_detail','.2e'),reasons[r['stop']])
output.extend(['','## 各端点实测秒数','','均值、网络、过滤与细化均为在线净耗时。拟合包含冷装配、均值和相应细化，读出包含 H1、H2 装配与计算。全额还含总装配计时器在两个分段之外测得的间隔。分摊仅将固定装配和名义码计算按 36 个端点分摊。全额≤210 秒为预算门槛。所有端点的跨件训练与读出后精修均为 0 秒。',''])
table('件 臂 均值 网络 过滤 细化 拟合 读出 全额 分摊')
for k in ordered:
    obj,a=k;r=scores[k]
    gap=float(r['charged_s'])-float(r['fit_s'])-float(r['readout_s'])
    assert gap>=-1.e-9
    add(obj[-2:],a,*fields(r,'anchor_s neural_s filter_s detail_s fit_s readout_s charged_s amortized_s','.4f'))
output.extend(['',f'装配总时钟与分段之和相差 {gap*1e6:.3f} 微秒，已计入全额。'])
(here/'TABLES_ZH.md').write_text('\n'.join(output)+'\n')
print('Table rows',len(scores),'stop counts',Counter(r['stop'] for r in scores.values()))
