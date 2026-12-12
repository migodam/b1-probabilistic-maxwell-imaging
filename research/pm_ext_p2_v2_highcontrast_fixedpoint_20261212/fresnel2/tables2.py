"""Create one detailed, Chinese, human-readable appendix from public tables."""
from pathlib import Path
import csv
from selection import ARMS,CORE
E=Path(__file__).resolve().parent/'evidence'

def csvrows(name):
    with (E/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def make():
    text=['# 第二次 Fresnel 实测的逐件附表','',
          '[回到实测报告](../REPORT_ZH.md) · [终点总表](summary.csv) · [逐频](spectrum.csv) · [每步复核](training.csv) · [全部过程 TP](trace.csv)','',
          '误差越小越好，IoU 越大越好。表内百分数为复波或实对比度相对二范数误差。步骤按正式阶段受理的更新计数，另计粗格和稀疏暖启动校准。','']
    def title(head):
        text.extend(['| '+' | '.join(head)+' |','|:--|'+'--:|'*(len(head)-1)])
    def add(vals):text.append('| '+' | '.join(map(str,vals))+' |')
    def pct(rec,key):return f"{100*float(rec[key]):.3f}%"
    def amount(rec,key,d=4):return f"{float(rec[key]):.{d}f}"
    for name in ('TwoCubes','CubeSpheres'):
        summary={r['arm']:r for r in csvrows('summary') if r['target']==name}
        fine={r['arm']:r for r in csvrows('fine48') if r['target']==name}
        old=[r for r in csvrows('history') if r['target']==name]
        text.extend(['## '+name,'','### 线上 PP 与隔离波','',
              '同频 TP 取 13 个拟合频率的另一发射极化。带内独立频率为 5.25 GHz。带外为 7.50、7.75、8.00 GHz 三频合并。',''])
        title(['材料法','拟合 PP','同频 TP','5.25 PP','5.25 TP','带外 PP','带外 TP'])
        for arm in ARMS:
            r=summary[arm]
            add([arm]+[pct(r,k) for k in ('fit','cross_only_rel','in_pp_rel','in_tp_rel','out_pp_rel','out_tp_rel')])
        text.extend(['','### TP 标定与单频','',
             '仅共轭列只转换相量约定。增益列再乘外部标定的 TP 增益。完整列再使用 PP 串漏预测。后三列为完整校正后单频。',''])
        title(['材料法','仅共轭','增益','完整','7.50 GHz','7.75 GHz','8.00 GHz'])
        for arm in ARMS:
            r=summary[arm]
            tones=[p for p in csvrows('spectrum') if p['target']==name and p['arm']==arm and p['group']=='out_tp']
            tones.sort(key=lambda p:int(p['f_MHz']))
            add([arm]+[pct(r,k) for k in ('phasor_only_out_tp_rel','gain_only_out_tp_rel','out_tp_rel')]+
                [pct(q,'rel') for q in tones])
        text.extend(['','### 连续材料与体积分数','',
             '内、外为纯内部和纯背景相对介电常数的绝对均方根误差。内均值为相对介电常数。体积使用 χ ≥ 0.5 的硬阈值。',''])
        title(['材料法','χ 误差','内 RMSE','外 RMSE','内均值','峰值 χ','IoU','体积 cm³'])
        for arm in ARMS:
            r=summary[arm]
            add([arm,pct(r,'real_contrast_relative_l2')]+[amount(r,key) for key in
                  ('inside_pure_real_permittivity_rmse','outside_pure_real_permittivity_rms_over_air',
                   'mean_real_permittivity_inside_pure','peak','iou_in_box')]+[f"{float(r['estimated_measure'])/1000:.3f}"])
        text.extend(['','### 完整计时与停止','',
            '所选步为终点材料通过合法复核的时刻。总时长包含后续失败尝试和不可抢占算子开销。归档列另计入结果写盘。复核列为计时内所有已完成的粗、细格原方程复核。',''])
        title(['材料法','更新','细格复核','所选步 s','总时长 s','归档止 s','复核 s','非零体素','停止'])
        for arm in ARMS:
            r=summary[arm]
            add([arm,r['accepted'],r['completed_24']]+[amount(r,k,2) for k in
                ('best_s','wall','incl_write','all_audit_s')]+[r['nonzero'],r['stop']])
        text.extend(['','### 24³ 与 48³ 的同材料带外 TP','',
            '波变化量为两种预测之差的二范数除以 24³ 预测的二范数。48³ 增量为原格端点上三频重新预测的额外计算时间。',''])
        title(['材料法','24³','48³','波变化量','48³ 增量 s','最大方程残差'])
        for arm in CORE:
            r=fine[arm]
            add([arm]+[pct(r,k) for k in ('rel24','rel48','shift_over24')]+[amount(r,'wall48',2),f"{float(r['residual48']):.3g}"])
        text.extend(['','### 历史结果','',
             '历史值复用首轮公开评分。V8 与此前同机 T4 两批均独立于本次运行。',''])
        title(['历史批次','材料法','拟合 PP','带外 TP','χ 误差','IoU','求解 s'])
        for r in old:
            add([r['origin']+' '+r['phase'],r['arm']]+[pct(r,k) for k in ('fit','out_tp_rel','real_contrast_relative_l2')]+[amount(r,'iou_in_box'),amount(r,'wall',2)])
        text.append('')
    (E/'tables_zh.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':make()

