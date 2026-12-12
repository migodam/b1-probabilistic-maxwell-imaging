"""Make reader tables from full precision post-seal rows. Counts are always object counts."""
from seal_predictions import verify,E4,here5 as xdir
import sys
sys.path.insert(0,str(xdir))
from offline import getcsv
from gallery import GROUPS
LABELS=dict(old='原组六件复演',new='前次确认六件复演',offset='跨块组六件复演',shift='本轮新造六件首次确认')
def line(*cells):return '|'+ '|'.join(str(s) for s in cells)+'|'
def show(rows,*keys):
    return [format(float(rows[k]),'.3f') for k in keys]
def main():
    verify()
    out=['# 材料、隐藏端口与 4.60 GHz 的逐件检验','',
      '[主报告](REPORT_ZH.md) · [全部切面与逐码读数](gallery.html) · [速度与双盲波](frontier.html) · [逐次原波验收](evidence/native_steps.csv) · [504 行常规分数](evidence/scores.csv) · [15 行压力记录](evidence/pressure.csv)','',
      'A 是固定主方法。12³ 连续量用块平均，分割以块均值 ≥ .30 后重复至 24³。24³ 两项都直接使用发出预测波的实际材料。H1 和 H2 分别用 768 和 240 个复读数，单位为复噪声的均方根。主列和细列分别判两套材料量，均要求相对误差 ≤ .30、IoU ≥ .70、H1 ≤ 9σ、H2 ≤ 12σ。显示值四舍五入，判定在原值进行。计时从输入及权重至主预测，沿途诊断、三个条件分支与两种锚点的直接读出各自另计。','',
      '原组另列加严判定，在母合同四项上增加 80 秒上限、时间比至少三倍及适用的核或腔指标不劣于历史长预算。其他组没有对应的历史长预算，不补造时间比。每个表内方法均从同一件同一档的拟合数据出发。分档不重复计样本。']
    scores=getcsv(E4/'scores.csv');sums=getcsv(E4/'summary.csv')
    lookup={(t['target'],t['snr'],t['arm'],t['stage']):t for t in scores}
    ceiling={r['target']:float(r['maximum']) for r in getcsv(E4/'ceilings.csv')}
    label=lambda a:'✓' if int(a) else '×'
    for g in ('old','new','offset','shift'):
        out+=['','## '+LABELS[g],'',
              '点选名称查看同一件的 A 与冻结起点，点选复波分数查看全部通道。母 IoU 上限用真实前景逐块计数、枚举前景块数得到，在线不可用。','',
              line('材料','dB','12³ L2','12³ IoU','母 IoU 上限','24³ L2','24³ IoU','H1 / H2','秒','母','细','加严'),
              line('---',*['---:']*11)]
        for n,title in GROUPS[g]:
            for db in ('70','80'):
                q=lookup[n,db,'A','U']
                stem=f'gallery.html?group={g}&target={n}&snr={db}&left=A&right=base'
                wave='%.2f / %.2f'%(float(q['h1_sigma']),float(q['h2_sigma']))
                out.append(line(f'[{title}]({stem}#materials)',db,*show(q,'rel_l2','iou_30'),f'{ceiling[n]:.3f}',*show(q,'native_l2','native_iou'),
                    f'[{wave}]({stem}#waves)',format(float(q['charged_s']),'.2f'),label(q['joint4']),label(q['fine4']),label(q['joint']) if g=='old' else '—'))
        out+=['','### 对照与共同起点','','各列单独取六件中位数，末三列为实际通过件数。I、L、G 仅更改 A 末段的引导。C 起点与末段都不加载学习参数。','',
            line('方法','dB','12³ L2','12³ IoU','24³ L2','24³ IoU','H1','H2','秒','双波','母','细'),line('---',*['---:']*11)]
        for db in ('70','80'):
            for a,k,txt in [('A','coarse','粗格 A'),('C','base','守恒 C'),('C','U','全域 C'),('A','base','守恒 A'),('A','I','I 恒等'),
                             ('A','L','L 八相位'),('A','G','G 几何退化'),('A','U','**全域 A**'),('CAL','U','5+1'),('RAW','U','裸接')]:
                if g!='old' and a in ('CAL','RAW'):continue
                r=next(t for t in sums if (t['group'],t['snr'],t['arm'],t['stage'])==(g,db,a,k))
                out.append(line(txt,db,*show(r,'rel_l2','iou_30','native_l2','native_iou','h1_sigma','h2_sigma','charged_s'),r['waves'],r['joint4'],r['fine4']))
        out+=['','### 结构与体积','',
              '以下列出实际预测体。内部相对误差针对对比度大于零的细体素，背景为准确空气中的材料均方根。体积比取 χ≥.30 的预测数除以真值数。核列顺序为真均值、估计均值及全域核 IoU。空气列为指定区域的误填分数和材料均值。原组使用原有诊断口径，两种壳的指定区域可含部分真实前景。空心立方体另附[严格空气口径](evidence/air.csv)。','',
              line('材料','dB','内部','背景','体积比','核真值 / 估计 / IoU','空气占用 / 均值','拟合 σ','告警'),line('---',*['---:']*8)]
        for n,title in GROUPS[g]:
            for db in ('70','80'):
                r=lookup[n,db,'A','U']
                loc=lambda fields:' / '.join(show(r,*fields)) if r.get(fields[0]) else '—'
                out.append(line(title,db,*show(r,'fine_rel_inside','fine_rmse_empty','native_volume'),
                     loc(('core_truth','core_mean','core_iou')),loc(('void_fill','void_mean')),*show(r,'fit_sigma'),'是' if int(r['alert']) else '否'))
    out+=['','## 超范围压力测试','','各件都按 70 dB 单档运行。告警使用拟合误差大于 2.5σ 或 12³ 峰值至少 5.49。细格触顶单列，不改变策略。真峰、体平均峰与细格峰均为对比度 χ。','',
        line('材料','真峰','均值峰','细格峰','12³ L2','24³ L2','24³ IoU','拟合 σ','H1','H2','告警','细格触顶'),line('---',*['---:']*11)]
    for r in getcsv(E4/'pressure.csv'):
        if r['stage']=='U':
            out.append(line(r['family'],*show(r,'peak_gt','peak_x','peak_fine','l2','fine','iou','fit_sigma','h1','h2'),
              '是' if int(r['alert']) else '否','是' if int(r['fine_saturation']) else '否'))
    out+=['','## 可逐件下载的明细','','[配对差 A 减对照](evidence/paired.csv) · [两档按材料合并](evidence/paired_material.csv) · [逐件剔除的六次复算](evidence/omit_one.csv) · [能量分解](evidence/modes.csv) · [锚点读出](evidence/anchors.csv) · [严格空气格](evidence/air.csv) · [诊断计时](evidence/budget.csv) · [历史时间比与摊销](evidence/amortized.csv) · [封存单](evidence/seal.json)']
    (xdir/'TABLES_ZH.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':main()
