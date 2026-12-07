"""Publish the exact per-specimen holdouts and aggregate them by independent body."""

import argparse
import json
from pathlib import Path

import numpy as np

from design import OUT


HERE=Path(__file__).resolve().parent
KEYS=['repeat_full','high_full','oblique_full','design_tied','high_enriched','oblique_enriched']
SHELL_KEYS=['design_tied','oblique_full','oblique_enriched','high_enriched']


def row(r):
    return ' | '.join(map(str,r))


def table(w,head,rows):
    w.write('| '+row(head)+' |\n| '+row(['---']*len(head))+' |\n')
    for values in rows:
        w.write('| '+row(values)+' |\n')
    w.write('\n')


def generate(source,output):
    groups=json.loads(source.read_text())
    eligible=[r for r in groups if r['qualified']]
    shells=[r for r in eligible if len(r['truth']['surfaces'])==2]
    with output.open('w') as w:
        w.write('# 逐母体结果与求解成本\n\n')
        w.write('单元格为独立角／第三频的含噪 RMS/σ。`†` 表示参考未通过 0.1σ，两档参考之间已有显著差；保留原数，覆盖统计使用其余母体。所有臂均为同一个母体和同一参考面，按独立母体计数。\n\n')
        names=['同孔径重复','换高频','斜高频','斜高频同形壁','换高频扩展','斜高频扩展']
        def held(v):
            return f"{v['hold_port_sigma']:.3f} / {v['hold_freq_sigma']:.3f}"

        table(w,['母体',*names],[[r['id'][-3:]+('' if r['qualified'] else '†'),*[held(r['arms'][k]) for k in KEYS]] for r in groups])
        head=['方案','≤1.253σ／母体','≤3σ／母体','材料中位误差','独立角中位 σ','第三频中位 σ','中位墙钟 s','中位因子分解']
        stats=[]
        for k in KEYS:
            v=[r['arms'][k] for r in eligible]
            stats.append([names[KEYS.index(k)],f"{sum(o['both_1253'] for o in v)}/{len(v)}",f"{sum(o['both_3'] for o in v)}/{len(v)}",
                          f"{100*np.median([o['material_rel'] for o in v]):.1f}%",f"{np.median([o['hold_port_sigma'] for o in v]):.3f}",
                          f"{np.median([o['hold_freq_sigma'] for o in v]):.3f}",f"{np.median([o['wall_total_seconds'] for o in v]):.1f}",
                          f"{np.median([o['trace_factorizations'] for o in v]):.0f}"])
        table(w,head,stats)
        w.write('## 独立内壁与形状阶数\n\n')
        head=['母体','方案','连续材料误差','强介质体积 λ³','外壁/内壁误差 %λ','剖后 10% 厚度信息','独立角/第三频 γ','实际单臂墙钟 s']
        show=[]
        for r in shells:
            for k in SHELL_KEYS:
                z=r['arms'][k]
                sig=.0 if z['profiled_thickness_snr'] is None else z['profiled_thickness_snr']
                errors=f"{100*z['outer_radial_rms_lambda']:.3f} / {100*z['inner_radial_rms_lambda']:.3f}"
                gt=f"{z['true_strong_volume_lambda3']:.5f}"
                pred=f"{z['recovered_strong_volume_lambda3']:.5f}"
                gamma=['∞' if z[name+'_linear_gamma'] is None else f"{z[name+'_linear_gamma']:.2f}" for name in ('hold_port','hold_freq')]
                show.append([r['id'][-3:],names[KEYS.index(k)],f"{100*z['material_rel']:.2f}%",f"{pred} / {gt}",errors,
                             f'{sig:.3f}', ' / '.join(gamma),f"{z['wall_total_seconds']:.2f}"])
        table(w,head,show)
        w.write('壁面位置用两中心对称的径向残差统计，非最近点 Hausdorff 距离。材料相对误差以整域介电对比的 L² 范数归一。体积由同一组 Sobol 点抽样。γ 在解处用冻结拟合切线和事后留出切线计算，只用于诊断。墙钟含双方共用的拓扑和初值，复用正场、因子分解和正／切线 RHS 在 CSV 分别记账。\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=OUT/'score/results.json')
    p.add_argument('--out',type=Path,default=HERE/'TABLES_ZH.md')
    v=p.parse_args();generate(v.source,v.out)
