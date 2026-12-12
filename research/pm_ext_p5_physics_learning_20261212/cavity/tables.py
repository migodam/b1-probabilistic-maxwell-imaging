"""Build compact post-seal tables without re-running either solver."""
import csv,json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
rows=list(csv.DictReader((here/'scores.csv').open()))
summary=json.loads((here/'summary.json').read_text())
means=summary['medians']
hist=list(csv.DictReader((here/'historical.csv').open()))
trace=list(csv.DictReader((here/'trajectory.csv').open()))
def median(a,k):
    return np.median([float(r[k]) for r in rows if r['arm']==a])
def pair(obj,k,fmt='.3f'):
    return ' / '.join(format(float(next(r for r in rows if r['object_id']==obj and r['arm']==arm)[k]),fmt) for arm in ('C','B'))
def vals(r,keys):
    return '|'.join(f'{r[k]:.4f}' for k in keys)
lines=['# 闭腔四项结果与计时','',
       '中位数按六件独立材料计算。H1、H2 是带噪独立复波的 RMS 与额定热噪声之比。下表历史结果读自[原始强对照计分表](historical.csv)，物理格和材料盒相同，历史两行沿用原求解流程和预算。','',
       '|方法|6³ Rel-L2|IoU|内部 Rel-L2|背景 RMS|H1/σ|H2/σ|拟合秒|',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
for arm,name in [('C','C 六步'),('B','B 六步'),('pm_one_stage','历史原波直接法'),('vvna_passive_cov','历史无源 Fisher')]:
    m=means[arm]
    lines.append(f'|{name}|'+vals(m,['rel_l2','iou','inside_rel_l2','bg_rms','h1_noisy_rms_over_sigma','h2_noisy_rms_over_sigma','fit_s' if arm in ('C','B') else 'seconds'])+'|')
lines.extend(['','每格先 C 后 B。第二列材料分数以 6³ 标签为准，第三列以参与造波的 12³ 材料为准。','',
              '|对象|6³ Rel-L2|12³ Rel-L2|IoU .35|体积比|H1/σ|H2/σ|',
              '|---|---:|---:|---:|---:|---:|---:|'])
for i,obj in enumerate(summary['ids']):
    lines.append(f'|{i+1:02}|'+ '|'.join(pair(obj,k,fmt) for k,fmt in [('rel_l2','.3f'),('fine_rel_l2','.3f'),('iou','.3f'),('volume_ratio','.2f'),('h1_noisy_rms_over_sigma','.2f'),('h2_noisy_rms_over_sigma','.2f')])+'|')
lines.extend(['','## 单线程 CPU 计时','',
              '|方法|拟合墙钟 s|拟合 CPU s|去噪 ms|留出重解墙钟 s|留出重解 CPU s|含分摊装配的总墙钟 s|',
              '|---|---:|---:|---:|---:|---:|---:|'])
for arm in ('C','B'):
    m=dict(means[arm],denoise_ms=1000*means[arm]['denoise_s'])
    lines.append(f'|{arm}|'+vals(m,['fit_s','fit_cpu_s','denoise_ms','readout_s','readout_cpu_s','cost_with_allocated_setup_s'])+'|')
lines.extend(['',f"母采集单次 12 s，表内不加采集。装配墙钟为拟合 {summary['fit_setup_s']:.3f} s、留出 {summary['readout_setup_s']:.3f} s，按 12 份预测平摊。去噪已含在拟合中，训练和后续精修时间都为零。整批拟合与留出（含装配）分别用时 {summary['fit_batch_s']:.3f} 和 {summary['readout_batch_s']:.3f} s，CPU 分别为 {summary['fit_batch_cpu_s']:.3f} 和 {summary['readout_batch_cpu_s']:.3f} s。主机负载影响墙钟。历史臂秒数来自既有记录。",
              '',f"每臂各 6 步更新，含初值共 7 个真实拟合状态，另有 2 个留出重解。总计 {len(trace)} 个拟合状态和 {len(rows)*2} 个留出状态。{sum(r['inner_iterations']=='60' for r in trace)}/72 个阻尼子问题触及 60 次内迭代上限。最大相对原状态残差 {summary['max_state']:.3g}。H1、H2 单组 99.5% 白噪声参考分别为 {summary['h1_limit']:.4f}σ 和 {summary['h2_limit']:.4f}σ。",
              '','[逐物体原分](scores.csv) · [B 减 C](deltas.csv) · [全轨迹审计](trajectory.csv) · [计时与封存摘要](summary.json)'])
(here/'TABLES_ZH.md').write_text('\n'.join(lines)+'\n')
