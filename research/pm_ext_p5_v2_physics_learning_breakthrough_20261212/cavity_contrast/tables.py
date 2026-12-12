"""Rebuild all human-readable tables from frozen prediction scores."""
from pathlib import Path
import csv,json,statistics
from collections import Counter
here=Path(__file__).resolve().parent
def rows(name):
    with (here/(name+'.csv')).open() as f:return list(csv.DictReader(f))
arms=('C0','P','N','Z','D','B')
meta=json.loads((here/'summary.json').read_text())
assert list(arms)==meta['arms']
scores={(r['object_id'],r['arm']):r for r in rows('scores')}
stages={(r['object_id'],r['arm']):r for r in rows('stages')}
ordered=[(o,a) for o in meta['ids'] for a in arms]
assert len(scores)==72 and set(ordered)==scores.keys()==stages.keys()
out=['# 闭腔器件公差实验逐件表','',
     '[研究结论](REPORT_ZH.md) · [推导](THEORY_ZH.md) · [复算](HANDOFF_ZH.md) · [端点表](scores.csv) · [观测登记](observations.csv)','',
     'R01 至 R06 为 pmpc09_3d_01 至 06，T01 至 T06 为 p5cc_3d_01 至 06。C0 为强直接法，P 为上次过滤方案，N 为本轮去白化方案，也等于前次 F。Z、D、B 分别为白化后的零引导、三线性和神经引导。','']
def table(columns):
    xs=columns.split(' ')
    out.extend(['|'+'|'.join(xs)+'|','|---|'+'---:|'*(len(xs)-1)])
def add(*values):
    out.append('|'+'|'.join(map(str,values))+'|')
def fields(r,string,form='.5f'):
    return tuple(format(float(r[k]),form) for k in string.split())
def name(o):
    return ('R' if o.startswith('pmpc') else 'T')+o[-2:]
def pair_pass(r):
    if r['distinct_eligible']!='True':return '无动或不合格'
    if r['all_six']=='True':return '通过'
    deficit=[]
    for k,label in [('h1','H1'),('h2','H2'),('fine_rel_l2','细格误差'),('fine_iou','细格分割'),('rel_l2','粗格误差'),('iou','粗格分割')]:
        x=float(r[k])
        if (x>=0. if k.startswith('h') else x<0. if 'iou' in k else x>0.):deficit.append(label)
    assert deficit
    return '、'.join(deficit)
out.extend(['## 两组独立计数','','表中先后为 12³ 连续材料误差、IoU、中位 H1 和 H2、相对 C0 双波同降数及全部条件件数、两组绝对噪声门槛通过件数、每臂全额秒数中位数。波误差以复噪声 RMS 为单位。',''])
table('组 臂 Rel-L2 IoU H1 H2 双降 联合 H1绝对 H2绝对 全额秒')
for group,prefix in [('replay','R'),('new','T')]:
    counts=meta['counts'][group];med=meta['medians'][group]
    for a in arms:
        r=med[a];pair=counts.get(a+'-C0',{})
        add(prefix,a,*fields(r,'fine_rel_l2 fine_iou h1 h2'),pair.get('dual','—'),pair.get('all_six','—'),counts[a]['h1_pass'],counts[a]['h2_pass'],*fields(r,'charged_s','.3f'))
out.extend(['','## 12³ 细格与实际留出复波','','内误差是真目标内相对二范数误差，背景为目标外重建材料的 RMS。体积比为阈值 χ≥0.35 的重建和真值体素数之比，交、误、漏分别是两者重叠、误报和漏报的体素数。H1、H2 按每组独立复观测的 RMS 除以 0.0002 计。',''])
table('件 臂 Rel-L2 IoU 内误差 背景 体积比 交 误 漏 H1 H2')
for k in ordered:
    o,a=k;r=scores[k]
    add(name(o),a,*fields(r,'fine_rel_l2 fine_iou fine_inside_rel_l2 fine_bg_rms fine_volume_ratio'),r['tp'],r['fp'],r['fn'],*fields(r,'h1 h2'))
out.extend(['','## 6³ 粗格材料','','六种方法保存相同的粗格均值。R 组使用母库的 6³ 标签，T 组使用 12³ 真值的块均值。标签差表示 12³ 真值的块均值相对 6³ 标签的二范数差。',''])
table('件 Rel-L2 IoU 内误差 背景 体积比 标签差')
for o,a in ordered:
    r=scores[o,a]
    keys='rel_l2 iou inside_rel_l2 bg_rms volume_ratio mean_label_gap'
    if a=='C0':add(name(o),*fields(r,keys))
    else:assert fields(r,keys,'.16g')==fields(scores[o,'C0'],keys,'.16g')
out.extend(['','## 同件配对与失效端点','','各行用左臂减右臂，只有双波严格下降、两格形态均不退、实际移动且均在预算内才算通过。判据使用全精度。ΔL2 和 ΔIoU 是细格差，粗格持平。末列列出本行所有不满足条件的指标。[全部差值](deltas.csv)。',''])
table('件 对照 ΔH1 ΔH2 ΔL2 ΔIoU 材料距离 联合或失效项')
for row in rows('deltas'):
    add(name(row['object_id']),row['contrast'],*fields(row,'h1 h2 fine_rel_l2 fine_iou','+.5f'),*fields(row,'material_distance'),pair_pass(row))
out.extend(['','## 物理受理与残差','','6³、12³ 均值步和细化步分别列受理次数与试探次数之比，不含网格初始读出。回溯列为尝试四分之一步长的次数。原波平方和以热噪声实分量归一，数据项为各臂的终态目标去掉正则。白化时两者有别。VIE 为拟合试探中最大的相对状态残差。',''])
table('件 臂 6³均值 12³均值 细化 回溯 原波平方和 数据项 最大VIE 均值KKT 细化KKT 止因')
reasons=dict(mean_schedule='完成均值',detail_schedule='三步满',non_descent_linearized='非下降',no_measured_descent='双拒',small_step='小步',quadratic_kkt='精度',readout_reserve='留时读出')
for k in ordered:
    o,a=k;r=scores[k];s=stages[k]
    steps=[s[p+'_ok']+'/'+s[p+'_probes'] if int(s[p+'_probes']) else '—' for p in ('mean6','mean12','detail')]
    add(name(o),a,*steps,s['backtracks'],*fields(r,'original_sse weighted_sse','.2f'),*fields(r,'max_vie kkt_mean kkt_detail','.2e'),reasons[r['stop']])
out.extend(['','## 单件计时','','单位为墙钟秒。白化列为构建传播和 Cholesky 的时间，重复施加该矩阵计入细化。引导含网络或插值、投影及 P 的过滤。网络列已包含于引导。拟合含冷装配、均值及所有在线更新。读出含留出冷装配、两次裸阵、名义码。全额包含装配总计时器微小间隙，分摊按全批 72 个端点共同分配装配。跨件训练及读出后精修均为零。',''])
table('件 臂 均值 白化 引导 网络 细化 拟合 读出 全额 分摊')
for k in ordered:
    o,a=k;r=scores[k]
    gap=float(r['charged_s'])-float(r['fit_s'])-float(r['readout_s'])
    assert gap>=-1.e-9
    add(name(o),a,*fields(r,'anchor_s whitening_s guide_s neural_s detail_s fit_s readout_s charged_s amortized_s','.4f'))
out.extend(['',f'装配总计时器与分段之和的间隙为 {gap*1.e6:.3f} 微秒。','',
    '另见[物理试探](trajectory.csv)、[子问题](quadratics.csv)、[开关传播](hardware.csv)、[配对残差](fit_split.csv)、[留出噪声分解](signed.csv)及[数值复算](precision.csv)。'])
(here/'TABLES_ZH.md').write_text('\n'.join(out)+'\n')
print('Rows',len(ordered),'stops',Counter(r['stop'] for r in scores.values()))
