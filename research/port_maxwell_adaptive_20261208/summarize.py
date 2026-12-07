"""Summarize the sealed comparison and draw continuous three-plane material slices."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from acquire import packet_id
from geometry import INVERSION, NAMES, ROI
from network import CONDITIONS, METHODS, scan_schedule
from reference import RUN


HERE=Path(__file__).resolve().parent
TITLES={'uncompensated':'Series only','fixed':'Fixed shunt','adaptive':'Adaptive shunt',
        'background_gls':'Fixed calibration'}
CHINESE={'nominal':'名义','shared':'共享漂移','unshared':'未共享漂移与寄生'}
SHORT={'uncompensated':'无补偿','fixed':'固定补偿','adaptive':'两步自适应','background_gls':'旧标定 GLS'}


def get(record,path):
    for field in path.split('.'):
        record=record[field]
    return record


def median(records,key):
    return float(np.median([get(x,key) for x in records]))


def clean_row(rec):
    result={k:rec[k] for k in ('id','dimension','index','condition','grid','method','elapsed_wall_seconds',
                              'optimization_wall_seconds','calibration_seconds','elapsed_cpu_seconds',
                              'trial_calls','field_blocks','held_field_residual','stop')}
    result.update(rec['material'])
    for k,v in rec['wave'].items():
        for name,value in v.items():
            result[f'{k}_{name}']=value
    return result


def csv_rows(path,rows):
    with path.open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def collect_groups(records):
    groups=defaultdict(list)
    for item in records:
        groups[(item['dimension'],item['grid'],item['condition'],item['method'])].append(item)
    return groups


def paired_stats(groups,d,n,c,key):
    match=[sorted(groups[(d,n,c,m)],key=lambda x:x['index']) for m in METHODS]
    values=np.array([[get(x,key) for x in r] for r in match])
    winners={}
    for ref,name in ((0,'series'),(1,'fixed'),(3,'background')):
        dpair=values[2]-values[ref]
        rng=np.random.default_rng(20261208+d+n)
        indices=rng.integers(0,len(dpair),size=(4000,len(dpair)))
        interval=np.percentile(np.median(dpair[indices],axis=1),[2.5,97.5])
        winners[name]={'wins':int(np.sum(dpair<0)), 'count':len(dpair),'median_difference':float(np.median(dpair)),
                       'bootstrap_percentile_interval':list(map(float,interval))}
    return winners


def figures(run,destination,groups):
    names=list(METHODS)
    for d in (2,3):
        n=INVERSION[d][-1]
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,c in zip(axes,CONDITIONS):
            items=[sorted(groups[(d,n,c,m)],key=lambda x:x['index']) for m in names]
            data=np.array([[x['wave']['held_ports']['sigma_rms'] for x in row] for row in items])
            for line in data.T:
                ax.plot(np.arange(4),line,color='#8897a4',alpha=.33,lw=.8)
            ax.scatter(np.arange(4),np.median(data,axis=1),s=42,c=['#ad4e3d','#8f7941','#177286','#526071'],
                       edgecolor='white',linewidth=.6,zorder=4)
            ax.set_title(c.capitalize())
            ax.set_xticks(np.arange(4),[TITLES[m] for m in names],rotation=25,ha='right')
            ax.set_yscale('log')
            ax.grid(axis='y',alpha=.25)
            ax.set_ylabel("Independent port complex RMS / σ")
        fig.tight_layout()
        fig.savefig(destination/f'held_d{d}.png',dpi=210,bbox_inches='tight')
        plt.close(fig)
    for d in (2,3):
        n=INVERSION[d][-1]
        for i,name in enumerate(NAMES[d]):
            case=packet_id(d,i,'unshared')
            candidates=[run/'scores'/f'n{n}_{method}'/f'{case}.npz' for method in names]
            images=[]
            for fn in candidates:
                with np.load(fn,allow_pickle=False) as item:
                    if not images:
                        images.append(item['truth_slices'])
                    images.append(item['estimated_slices'])
            nrow=3 if d==3 else 1
            fig,axes=plt.subplots(nrow,5,squeeze=False,figsize=(12.6, 6.8 if d==3 else 2.8),layout='constrained')
            for row in range(nrow):
                for col,im in enumerate(images):
                    ax=axes[row,col]
                    plot=ax.imshow(im[row].T,origin='lower',vmin=0,vmax=7,cmap='magma',
                                   extent=(-ROI[d],ROI[d],-ROI[d],ROI[d]),interpolation='none')
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if col==0:
                        ax.set_ylabel(('XY','XZ','YZ')[row])
                    if row==0:
                        ax.set_title('Material' if col==0 else TITLES[names[col-1]],fontsize=10)
            fig.colorbar(plot,ax=axes[:,4],shrink=.66,label='Dielectric contrast',ticks=(0,2,4,6))
            fig.savefig(destination/f'material_d{d}_{i+1:02d}.png',dpi=170,bbox_inches='tight')
            plt.close(fig)


def results_markdown(summary,groups):
    lines=['# 独立全波成像结果','','独立母材料计数为二维六件、三维五件。工况、逆网格、方法和频率都是配对测量。主表给每个母体组的中位数。单次留出接收复 RMS 为 0.0003。完整逐例记录包含复波误差与真实墙钟。 [逐例数据](cases.csv) · [汇总机器记录](metrics.json)','','## 留出与材料','','每格依次为独立端口 RMS／σ、第三频率 RMS／σ、连续对比度 α 的相对 L2、IoU。背景不进入对比度分母。输出固定三切面及同图色标，目标内部相对误差与背景绝对 RMS 随逐例表提供。','','|维度／逆网格|工况|无补偿|固定补偿|两步自适应|旧标定 GLS|','|---|---|---:|---:|---:|---:|']
    keys=('wave.held_ports.sigma_rms','wave.held_frequency.sigma_rms','material.relative_l2','material.iou_at_point8')
    stats={}
    for d,grids in INVERSION.items():
        for n in grids:
            for c in CONDITIONS:
                sections=[]
                for m in METHODS:
                    current=groups[(d,n,c,m)]
                    p,f,x,iou=[median(current,k) for k in keys]
                    sections.append(f'{p:.2f} / {f:.2f} / {x:.3f} / {iou:.3f}')
                lines.append(f'|{d}D {n}^{d}|{CHINESE[c]}|'+ '|'.join(sections)+'|')
                stats[f'{d}D_n{n}_{c}']={k:paired_stats(groups,d,n,c,k) for k in keys[:3]}
    lines.extend(['','## 原波标定噪声','','单表以两档串联为同一决策模块。报告每个母材料和工况下两个训练频率的实际电路参数。原波最坏因子的参照为同接线、同精扫接收时长且已知图表。第三混合态单独列在可下载数据。','','|维度|方法|原波 RMS 因子中位|原波最坏方向中位／最大|裸阻抗最坏方向中位|原波最坏方向 ≤1.5|','|---|---|---:|---:|---:|---:|'])
    for d in (2,3):
        for m in METHODS[:3]:
            rows=[q for q in summary['noise_design'] if q['dimension']==d and q['method']==m]
            factors=[x['series']['wave_max_factor'] for x in rows]
            lines.append(f"|{d}D|{SHORT[m]}|{median(rows,'series.wave_rms_factor'):.3f}|"
                         f"{np.median(factors):.3f} / {max(factors):.3f}|{median(rows,'series.z_max_factor'):.3f}|"
                         f"{sum(x<=1.5 for x in factors)}/{len(factors)}|")
    lines.extend(['','## 实际计算时钟','','下面的拟合墙钟含小矩阵校准、材料状态、互易切线与优化。首件实际导数复核单列，其他并行任务与源列成本保存在逐例数据。采集积分预算为每拟合频率 16 s，属于合成读出规格。','','|维度／逆网格|无补偿中位 s|固定补偿中位 s|自适应中位 s|旧标定中位 s|','|---|---:|---:|---:|---:|'])
    for d,grids in INVERSION.items():
        for n in grids:
            values=[]
            for m in METHODS:
                pooled=[x for c in CONDITIONS for x in groups[(d,n,c,m)]]
                values.append(f'{median(pooled,"elapsed_wall_seconds"):.2f}')
            lines.append(f'|{d}D {n}^{d}|'+'|'.join(values)+'|')
    lines.extend(['','## 参考场独立细化','','共同标定空场时，只重新嵌入材料增量。另报两个参考网格的原生空场阻抗差。两类差值有各自的物理含义。','','|维度|独立细化条数|材料复阻抗差中位／最大|原生空场差最大|共空场后复波差中位／最大|','|---|---:|---:|---:|---:|'])
    for d in (2,3):
        rows = [x for x in summary['reference_refinement'] if x['dimension']==d]
        vals=[x['dz_relative_change'] for x in rows]
        w=[x['matched_background_clean_wave_rms'] for x in rows]
        lines.append(f"|{d}D|{len(rows)}|{100*np.median(vals):.3f}% / {100*max(vals):.3f}%|"
                     f"{100*max(x['native_empty_relative_change'] for x in rows):.3f}%|"
                     f"{np.median(w):.3g} / {max(w):.3g}|")
    lines.extend(['','## 同色标全图与三切面','','主图为未共享漂移、细逆网格。下面依母材料分别展示真实连续材料、无补偿、固定补偿、两步自适应和旧标定 GLS。','','![二维独立端口配对](held_d2.png)','','![三维独立端口配对](held_d3.png)'])
    for d in (2,3):
        for i,name in enumerate(NAMES[d]):
            lines.extend(['',f'### {d}D {i+1:02d} · {name.replace("_"," ")}','',
                          f'![同色标连续材料 {d}D {i+1}](material_d{d}_{i+1:02d}.png)'])
    return '\n'.join(lines)+'\n',stats


def wall_normalization(noise_rows):
    timing = json.loads((HERE/'theory_checks.json').read_text())['pilot_decision_replay']['records']
    decisions = {(x['observation'],x['frequency']):x['replayed_decision_seconds'] for x in timing}
    results = []
    for row in noise_rows:
        if row['method'] != 'adaptive':
            continue
        n={2:6,3:8}[row['dimension']]
        t0 = n*np.sum(scan_schedule(n,False)[0])
        t2 = n*np.sum(scan_schedule(n,True)[0])
        delay = decisions[(row['id'],row['frequency'])]
        scale = np.sqrt(t0/(t2-delay))
        results.append({'id':row['id'],'frequency':row['frequency'],'ports':n,'serial_decision_seconds':delay,
                        'wave_max_same_total_time':float(row['series']['wave_max_factor']*scale),
                        'z_max_same_total_time':float(row['series']['z_max_factor']*scale)})
    return results


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=RUN)
    p.add_argument('--destination',type=Path,default=HERE/'evidence')
    args=p.parse_args()
    out=args.destination
    summary=json.loads((args.run/'summary.json').read_text())
    expected=sum(len(a)*len(CONDITIONS)*len(METHODS)*len(INVERSION[d]) for d,a in NAMES.items())
    assert len(summary['scores'])==expected
    groups=collect_groups(summary['scores'])
    out.mkdir(parents=True,exist_ok=True)
    csv_rows(out/'cases.csv',[clean_row(x) for x in summary['scores']])
    csv_rows(out/'reference_grids.csv',summary['reference_refinement'])
    text,stats=results_markdown(summary,groups)
    (out/'RESULTS_ZH.md').write_text(text)
    metric={'paired':stats,'noise_design':summary['noise_design'],'reference_refinement':summary['reference_refinement'],
            'same_total_wall_normalization':wall_normalization(summary['noise_design'])}
    (out/'metrics.json').write_text(json.dumps(metric,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    for name in ('resonant_results.json','circuit_results.json'):
        f=args.run/name
        if f.exists():
            (out/name).write_bytes(f.read_bytes())
    figures(args.run,out,groups)


if __name__=='__main__':
    main()
