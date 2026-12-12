"""Rebuild the complete readable tables from the observation-level scores."""
from compare import H1,H2,EV,HERE,read,panels,grouped
import numpy as np
label={'random':'随机','empty':'空场 D','cl':'闭环 D','oracle':'先知 D','archive':'母本 24','empty_pad':'同驻留静态','roi':'边缘 A'}
names={'open':'开域，四频阶段上限 16 次','long':'开域，四频阶段上限 40 次','cavity':'闭腔，上限 45 次','extended':'闭腔，解封后上限 90 次'}
def table(out,cols,rows):
    out.extend(['','|'+'|'.join(cols.split())+'|','|'+''.join('---|' if i==0 else '---:|' for i in range(len(cols.split())))])
    for row in rows:
        assert len(row)==len(cols.split()),(row,cols)
        out.append('|'+'|'.join(map(str,row))+'|')
    out.append('')
def main():
    text=['# 分条件的材料、盲波与时间','',
        '[主报告](REPORT_ZH.md) · [三维查看器](viewer.html) · [配对汇总](evidence/paired.csv) · [逐件配对](evidence/paired_individual.csv) · [删一件](evidence/leave_one_out.csv) · [逐码开关状态](evidence/codebooks.csv)','',
        '各组独立物体数均为六件。先给出配对效应，随后按噪声和条件列出六件的中位数。每个数对应固定终点。开域 40 次中仅 24 码随机、空场 D、闭环 D 在开评分前冻结，其余 60 个端点属[解封后敏感性分析](EXTENSION_ZH.md)。先知仅供离线诊断。每次空场 D 和先知 D 均按本档驻留独立设计。原带噪母本 24 码单列。','',
        '## 相同码数与采时下的闭环 D','',
        '材料与盲波列为闭环相对所列基线的误差几何平均比，越小越好。胜数按件，IoU 差为闭环减基线。删一件列给出六轮留一材料敏感性分析的材料比范围。单侧 p 是六件符号翻转的枚举值。除主合同的 24 码比较外均为探索性描述。']
    paired=read(EV/'paired.csv')
    for panel in ('open','long','cavity'):
        text.append('### '+names[panel])
        rows=[]
        for x in paired:
            if not (x['panel']==panel and x['arm']=='cl' and x['k']==x['ref_k'] and x['budget_s']==x['ref_s']):continue
            rows.append([int(x['k']),int(x['budget_s']),label[x['ref_arm']],f"{x['rel_l2_ratio']:.4f}",int(x['wins6']),
              f"{x['exact_p']:.6f}",f"{x[H1+'_ratio']:.4f}",f"{x[H2+'_ratio']:.4f}",f"{-x['iou_loss']:+.4f}",f"{x['loo_min']:.4f}–{x['loo_max']:.4f}"])
        table(text,'码 秒 对照 L2 胜数 p H1 H2 IoU差 删一件',rows)
    text.extend(['## 相对 24 码的逐件追平','',
        '每件同时考察两个 SNR。0%、5%、10% 三列为四项同时合格的件数。随后六列固定 5% 误差容差和 .02 的 IoU 允许损失，分别按单 SNR 或单项统计。完整判据见[冻结合同](FREEZE_ZH.md)。'])
    for p in ('open','long','cavity'):
        text.append('### '+names[p])
        sel=[x for x in paired if x['panel']==p and x['arm']=='cl' and x['ref_k']==24 and x['ref_arm'] in ('empty','random','archive')]
        table(text,'码 秒 24码参照 0% 5% 10% 70dB 80dB 材料 H1 H2 IoU',
            [[int(x['k']),int(x['budget_s']),label[x['ref_arm']],*[int(x['pass'+tag]) for tag in ('0','5','10','5_70','5_80','5_material','5_h1','5_h2','5_iou')]] for x in sel])
    text.extend(['## 各档原值','',
        'L2 相对反演格上的材料，细格 L2 相对独立细格真值。内部采用细格全部占据的反演体素，背景 RMS 采用细格完全未占据的反演体素。闭腔延长对照的内部与背景单独按 6³ 的 0.30 支撑阈值计算，用星号标出。IoU 与体积比在开域用 24³，在闭腔用 6³，阈值均为 0.30。H1/H2 各给带噪与清洁对比波的相对误差，按比例表示。决策、拟合以及从开采到预测的时间单位是秒，各列分别取中位数。','',
        '[开域每件](evidence/objects.csv) · [开域预设延长](evidence/long.csv) · [解封后补充](evidence/additional.csv) · [闭腔每件](cavity/objects.csv) · [闭腔同驻留](cavity/empty_pad.csv) · [闭腔延长](cavity/extended.csv) · [主表及开域延长汇总](evidence/summary.csv)',''])
    for panel,items in [*panels(),('extended',read(HERE/'cavity/extended.csv'))]:
        ext=panel=='extended'
        g=grouped(items)
        for snr in (70,80):
            text.append(f'### {names[panel]} · {snr} dB')
            rows=[]
            for k,t,a,s in sorted(g,key=lambda z:(-z[0],-z[1],list(label).index(z[2]))):
                if s!=snr:continue
                m=['rel_l2','fine_rel_l2','inside_rel_l2_30' if ext else 'target_interior_rel_l2',
                   'bg_error_rms_30' if ext else 'background_rms','iou_30','volume_ratio_30',H1,H2,
                   'h1_clean_contrast_relative','h2_clean_contrast_relative','at45_decision_s' if ext else 'decision_s','fit_s','end_to_end_s']
                vals=[np.median([r[c] for r in g[k,t,a,s]]) for c in m]
                assert np.all(np.isfinite(vals))
                rows.append([label[a],k,t,*[f'{v:.4f}' if i<10 else f'{v:.2f}' for i,v in enumerate(vals)]])
            table(text,'方案 码 秒 L2 细格L2 '+('内部＊ 背景＊' if ext else '内部 背景')+' IoU 体积比 H1 H2 H1清洁 H2清洁 决策 拟合 全程',rows)
    text.extend(['## 开域同色标切面与体积','',
        '各图每列显示同一重建的三个正交面和体绘制。12 码与 16 码用短时合同。其余条件可在[三维查看器](viewer.html)切换。'])
    table(text,'材料 70dB 80dB',[[n.replace('_',' ').title(),*[f'[{s} dB](figures/slices_{n}_{s}.png)' for s in (70,80)]] for n in ('four_cubes','eccentric_core_shell','hollow_cube','two_cubes','crossed_bars','graded_shell')])
    (HERE/'TABLES_ZH.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
