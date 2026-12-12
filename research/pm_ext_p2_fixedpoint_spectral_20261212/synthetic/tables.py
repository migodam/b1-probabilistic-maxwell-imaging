"""Render per-specimen tables and paired diagnostics, no inference across budgets."""
from invert import *
import csv

NAMES = dict(zip(CASES,['四立方体','偏心核壳','空心立方体','双立方体','交叉棒','渐变壳','核壳高对比','空心立方体高对比']))
PANEL = [('scores','12 秒墙钟','wall'),('cpu5','5 秒 CPU','cpu5'),('step4','第 4 个原样提案','step4')]
METRICS=['rel_l2','fine_rel_l2','target_interior_rel_l2','background_rms','iou_30','volume_ratio',
         'h1_contrast_relative','h2_contrast_relative']
def read(folder,name):
    with (folder/f'{name}.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key,v in row.items():
            try:
                row[key]=float(v)
            except (ValueError,TypeError):
                pass
    return rows

def aggregate(items,fields,func=np.median):
    return {f:float(func([r[f] for r in items])) for f in fields}

def fmt(row):
    return ' | '.join(f'{row[k]:.4f}' for k in METRICS)
def brief(row):
    return ' | '.join([f"{row['rel_l2']:.3f}",f"{row['iou_30']:.3f}",
                       f"{row['h1_contrast_relative']:.3f}",f"{row['h2_contrast_relative']:.3f}"])

def report(folder):
    detail=['# 原六体与高对比配对结果','',
            '全部指标用小数。全域 x 的 12³ 相对误差、直接面向 24³ 的细格相对误差、纯内部相对误差、纯背景 RMS、IoU 与体积比，以及 H1/H2 以带噪合成散射量为分母的复相对误差。IoU 与体积比在 24³、χ 实部阈值 0.30 下计算。步骤 0 是公共初值。CPU 表的选择来自 5 秒进程 CPU 时间以内完成原频审核的最低代价。第 4 步保留当次试探，可能越过时间预算或被拒绝。','']
    overview=[]
    compare=read(folder,'comparisons')
    groups={}
    for name,title,key in PANEL:
        rows=read(folder,name)
        groups[name]=rows
        table={(r['target'],r['method']):r for r in rows}
        detail.extend([f'## {title}',f'','| 材料 | 方法 | 步 | 全域 | 细格 | 纯内部 | 背景 | IoU | 体积比 | H1 | H2 |',
                       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        overview.extend([f'## {title}','',
                  '| 材料 | 方法 | 全域 | IoU | H1 | H2 |','|---|---|---:|---:|---:|---:|'])
        for m in METHODS:
            measures=aggregate([table[t,m] for t in TARGETS],METRICS)
            overview.append(f'| 原六件中位数 | {m} | {brief(measures)} |')
        for t in CASES:
            for m in METHODS:
                r=table[t,m]
                k=int(r.get('selected',4))
                detail.append(f'| {NAMES[t]} | {m} | {k} | {fmt(r)} |')
                if t not in TARGETS:
                    overview.append(f'| {NAMES[t]} | {m} | {brief(r)} |')
        detail.append('')
        overview.extend(['','| 加载方法对同算法开路 | 全域降低 | IoU 提高 | H1 降低 | H2 降低 | 全域与 H1、H2 同降 |',
                         '|---|---:|---:|---:|---:|---:|'])
        for b,p in [('CIE-I','PS-CIE'),('Cayley','Port-Cayley')]:
            for body,label in [(TARGETS,'原六件'),(CASES[6:],'高对比')]:
                m=[r for r in compare if r['base']==b and r['port']==p and r['panel']==key and r['target'] in body]
                gains=[sum(sign*r['d_'+k]>0 for r in m) for k,sign in
                       [('rel_l2',-1),('iou_30',1),('h1_contrast_relative',-1),('h2_contrast_relative',-1)]]
                gains.append(int(sum(r['joint_gain'] for r in m)))
                overview.append(f'| {p}，{label} | '+' | '.join(f'{g}/{len(body)}' for g in gains)+' |')
        overview.append('')
    detail.extend(['## 操作与费用','','全部时间以秒计。主用时包括越过 12 s 截止的操作。H1/H2 是额外重解波耗时，预测模型建立时间另列在 CSV。合格数不含公共初值。CPU 复算耗时包括为了诊断补到第 4 个提案的计算，保留事件实际终点。','',
                   '| 材料 | 方法 | 主墙钟 | 主 CPU | 合格数 | 实际选步 | 主 H1/H2 | 复算墙钟 | 复算 CPU | CPU 选步 |',
                   '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r,c in zip(groups['scores'],groups['cpu5']):
        assert r['target']==c['target'] and r['method']==c['method']
        timing=f"{c['seconds']:.2f} | {c['cpu_seconds']:.2f}" if c['trace_origin']=='replayed' else '复用 | 复用'
        detail.append(f"| {NAMES[r['target']]} | {r['method']} | {r['seconds']:.2f} | {r['cpu_seconds']:.2f} | {r['eligible_updates']:.0f} | {r['selected']:.0f} | {r['prediction_seconds']:.2f} | {timing} | {c['selected']:.0f} |")
    detail.extend(['','## 切片与体积分割图','','每幅图从左至右为 24³ 细格真值和五条 12³ 反演。上三行给出 xy、xz、yz 平面与切片位置。位置单位为 3 GHz 波长，色标对应 x=Re χ。末行用 0.30 固定阈值显示体素表面。','',
                   '| 体模 | 墙钟 | CPU |','|---|---|---|'])
    for t in CASES:
        detail.append(f'| {NAMES[t]} | [12 秒墙钟](figures/wall_{t}.png) | [5 秒 CPU](figures/cpu5_{t}.png) |')
    (folder/'TABLES_ZH.md').write_text('\n'.join(detail)+'\n')
    (folder/'SUMMARY_ZH.md').write_text('# 原六件逐指标中位数与配对高对比压力试验\n\n连续材料、H1、H2 均为相对误差，IoU 为体积交并比。严格胜出要求全域、H1 和 H2 三项比同算法开路基线都低，平手不计胜出。两种高对比条件共享母几何，不扩充原六件的独立几何数。\n\n'+'\n'.join(overview))
    info = {}
    for name,all_rows in groups.items():
        stats = {}
        for m in METHODS:
            rows = [r for r in all_rows if r['method']==m]
            stats[m] = dict(median6=aggregate(rows[:6],METRICS),
                            selected=[r.get('selected',4) for r in rows],
                            max_wave_residual=max(r['prediction_max_residual'] for r in rows))
        info[name] = stats
    write_json(folder/'compact.json',info)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=HERE)
    report(p.parse_args().output)
