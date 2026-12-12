"""Detailed edge results from the public rows."""
from public_edge import rows,one,E,CASES
def make():
    out=['# 保边探索的逐项读出','','[返回报告](../REPORT_ZH.md) · [终点总表](summary.csv) · [实际检查点](trace.csv) · [逐频](spectrum.csv)','']
    methods=('Port-Cayley','Cayley','LM','NoUniform')
    def pct(v):return f'{100*float(v):.3f}%'
    def add(vals):out.append('| '+' | '.join(str(z) for z in vals)+' |')
    def header(items):add(items);out.append('|:--|'+'--:|'*(len(items)-1))
    for target in CASES:
        lookup={a:one(rows('summary'),target=target,arm=a) for a in methods}
        out.extend(['## '+target,'','### 训练与实测留出','','同频 TP 按拟合用的 13 频计。5.25 GHz 整频排除，带外 PP 和 TP 分别合并 7.50、7.75、8.00 GHz。',''])
        header(['方法','训练 PP','同频 TP','5.25 PP','5.25 TP','带外 PP','带外 TP'])
        for a,r in lookup.items():add([a]+[pct(r[k]) for k in ('fit','cross_only_rel','in_pp_rel','in_tp_rel','out_pp_rel','out_tp_rel')])
        out.extend(['','### TP 标定与带外三频','','仅共轭列只统一相量方向。增益列乘外部 TP 标定。完整列另含 PP 串漏预测。',''])
        header(['方法','仅共轭','增益','完整','7.50 GHz','7.75 GHz','8.00 GHz'])
        for a,r in lookup.items():
            wave=[v for v in rows('spectrum') if v['target']==target and v['arm']==a and v['group']=='out_tp']
            wave.sort(key=lambda v:int(v['f_MHz']))
            add([a]+[pct(r[k]) for k in ('phasor_only_out_tp_rel','gain_only_out_tp_rel','out_tp_rel')]+[pct(v['rel']) for v in wave])
        out.extend(['','### 体积分数、内外误差与材料峰值','','内外分列相对介电常数 RMSE，体积由对比度达到 0.5 的体素计。',''])
        header(['方法','χ 误差','内 RMSE','外 RMSE','峰值 χ','IoU','体积 cm³'])
        for a,r in lookup.items():
            add([a,pct(r['real_contrast_relative_l2'])]+[f'{float(r[k]):.4f}' for k in (
              'inside_pure_real_permittivity_rmse','outside_pure_real_permittivity_rms_over_air',
              'peak','iou_in_box')]+[f"{float(r['estimated_measure'])/1000:.3f}"])
        out.extend(['','### 求解时间','','各列均计到相应 GPU 同步后。终点时间包含粗格准备与三步校准。复核时间包括所有已完成的原方程复核。',''])
        header(['方法','受理更新','终点 s','结束 s','复核 s','停止'])
        for a,r in lookup.items():add([a,r['index']]+[f'{float(r[k]):.2f}' for k in ('wall','elapsed','audit_seconds')]+[r['stop']])
        out.append('')
    (E/'tables_zh.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':make()

