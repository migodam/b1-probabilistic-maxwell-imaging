"""Post-score matched-factor tables. Read-only with respect to all predictions."""
from pathlib import Path
import csv,json
folder=Path(__file__).resolve().parent
def rows(key):
    with (folder/(key+'.csv')).open() as stream:return list(csv.DictReader(stream))
def name(row):return ('R' if row['panel']=='replay' else 'T')+row['object_id'][-2:]
def metric(row,keys,spec='.6f'):
    return [format(float(row[k]),spec) for k in keys.split()]
def table(title,headers,records):
    out.extend(['## '+title,'','|'+'|'.join(headers.split())+'|','|---|'+'---:|'*(len(headers.split())-1)])
    for line in records:
        assert len(line)==len(headers.split())
        out.append('|'+'|'.join(map(str,line))+'|')
    out.append('')
if __name__=='__main__':
    s=rows('scores')
    c=rows('contrasts')
    i=rows('interaction')
    stats=json.loads((folder/'summary.json').read_text())
    out=['# 三线性补充对照的逐件结果','','[补充结论](REPORT_ZH.md) · [原 72 份结果](../TABLES_ZH.md) · [端点](scores.csv) · [对照差值](contrasts.csv) · [交互](interaction.csv) · [数值复核](separation.csv)','',
         'R、T 分别为原组与首次确认组，在本补充中均已曝光。第一张表中前四项严格胜出数与双降、联合数均以六件为分母。各差值先在同一件上计算再取中位数。H1、H2 除以复噪声 RMS，IoU 为交并比。','']
    fields='h1 h2 fine_rel_l2 fine_iou'
    head='ΔH1 ΔH2 ΔL2 ΔIoU'
    tab=[]
    for p,g in [('replay','R'),('new','T')]:
        for tag in ('L-C0','N-C0','D-C0','B-C0','N-L','B-D','D-L','B-N','interaction'):
            d=stats[p][tag]
            tab.append([g,'I' if tag=='interaction' else tag,
                        *[d.get(k,'—') for k in ('h1_wins','h2_wins','fine_rel_l2_wins','fine_iou_wins','dual','all_six')],
                        *metric(d['medians'],fields,'+.6f')])
    table('同件配对','组 差 H1 H2 细L2 细IoU 双降 联合 '+head,tab)
    table('L 的复波','件 H1 H1无噪 H2 H2无噪 过H1 过H2',
          [[name(r),*metric(r,'h1 h1_clean h2 h2_clean'),*['是' if r[k+'_pass']=='True' else '否' for k in ('h1','h2')]] for r in s])
    out+=['内部取真对比度 ≥0.35 上的相对误差，背景为其余体素的预测 RMS。体积单位为 10⁻³ λ₀³，λ₀ 为 3 GHz 自由空间波长。','']
    for prefix,grid in [('fine_','12³'),('','6³')]:
        table('L 的 '+grid+' 材料','件 Rel-L2 IoU 内部 背景 体积 真体积 比值',
              [[name(r),*metric(r,' '.join(prefix+k for k in ('rel_l2','iou','inside_rel_l2','bg_rms'))),
                *[f"{1000.*float(r[prefix+k+'_volume']):.3f}" for k in ('pred','truth')],
                *metric(r,prefix+'volume_ratio')] for r in s])
    out+=['各列时间均以秒计。均值、引导、细化是从头拟合的分项，读出含冷装配。全额用于判定，摊销仅供参考。','']
    table('L 的时间和数值误差','件 均值 引导 细化 拟合 读出 全额 摊销 试探 收步 VIE最大 细节KKT',
          [[name(r),*metric(r,'anchor_s guide_s detail_s fit_s readout_s charged_s amortized_s','.4f'),r['probes'],r['accepted_detail'],
           format(max(float(r[k]) for k in ('max_vie','h1_state','h2_state')),'.2e'),*metric(r,'kkt_detail','.2e')] for r in s])
    out+=['Δ 为前项减后项，L2、IoU 为 12³ 指标。6³ 的全部材料差值严格为零。I 是同一件的 (B−D)−(N−L)。','']
    for tag in ('L-C0','N-C0','N-L','B-D','D-L','B-N','I'):
        records=i if tag=='I' else [r for r in c if r['contrast']==tag]
        table(tag.replace('-','−'),'件 '+head+' Δ内部 Δ背景 ΔH1无噪 ΔH2无噪 联合',
               [[name(r),*metric(r,fields+' fine_inside_rel_l2 fine_bg_rms h1_clean h2_clean','+.6f'),
                  '—' if tag=='I' else '是' if r['all_six']=='True' else '否'] for r in records])
    (folder/'TABLES_ZH.md').write_text('\n'.join(out))
