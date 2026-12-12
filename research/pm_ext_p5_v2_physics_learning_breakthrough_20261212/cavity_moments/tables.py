"""Produce the reader tables directly from sealed scores, without rounded comparisons."""
from pathlib import Path
import json,csv
T=Path(__file__).resolve().parent
raw=lambda n:list(csv.DictReader((T/(n+'.csv')).open()))
stat=json.loads((T/'summary.json').read_text())
rows=raw('scores')
obs=stat['ids']
arms=stat['arms']
name=lambda o:('R' if o.startswith('pmp') else 'T')+o[-2:]
cases={(r['object_id'],r['arm']):r for r in rows}
pairs={(r['object_id'],r['contrast']):r for r in raw('deltas')}
out=['# 闭腔所有端点和失败项','','[主报告](REPORT_ZH.md) · [冻结合同](FREEZE_ZH.md) · [未舍入结果](scores.csv) · [未舍入差](deltas.csv) · [受理](stages.csv) · [一阶矩](moment_steps.csv)','',
     'R 为原有六件曝光重放，T 为六件新确认。每件四条独立运行。C0 为直接均值，N 为七维 χ 神经场，D 为三轴三线性，B 为三轴 χ 神经场，四臂均锁均值。表中 H1、H2 是带噪复波 RMS 除以 0.0002。χ≥.35 判占据。独立计费秒数包含每份完整装置冷装配和两组读出。']
def section(title,note,head):
    out.extend(['','## '+title,'',note,'','|'+head+'|','|'+'|'.join(['---']+['---:']*head.count('|'))+'|'])
def row(*args):
    out.append('|'+'|'.join(map(str,args))+'|')
def real(x,d=4):
    v=float(x)
    return format(v,'.'+str(d)+'f') if abs(v)>=.5*10**(-d) else ('0' if not v else format(v,'.3g'))
section('主张的逐件判定','各栏取 B 减 C0。波误差及相对误差以负数为改善，IoU 以正数为改善。按未舍入值判断。','件|ΔH1|ΔH2|Δ误差12|ΔIoU12|Δ误差6|ΔIoU6|结论')
keys=['h1','h2','fine_rel_l2','fine_iou','rel_l2','iou']
for o in obs:
    v=pairs[o,'B-C0']
    bad=[label for k,label in zip(keys,['H1','H2','误差12','IoU12','误差6','IoU6']) if
          (float(v[k])>=0 if k.startswith('h') else (float(v[k])<0 if 'iou' in k else float(v[k])>0))]
    if v['distinct_eligible']!='True':bad.append('不合格')
    assert bool(bad)==(v['all_six']=='False')
    row(name(o),*[real(v[k],6) for k in keys],'未过 '+'、'.join(bad) if bad else '通过')
section('全部对照通过件数','分母均为该组的六件。双降要求两波同时严格降低；细格、粗格分别要求 Rel-L2 与 IoU 同时不退。','组|方法差|H1降|H2降|双降|细格|粗格|联合')
for panel in ('replay','new'):
    for k in stat['lock']['comparisons']:
        p=stat['counts'][panel][k]
        row('R' if panel=='replay' else 'T',k,*[p[j] for j in ['h1_wins','h2_wins','dual','fine','coarse','all_six']])
for cohort in ('replay','new'):
    section('曝光重放' if cohort=='replay' else '首次确认','内部为真值 χ≥.35 区域的相对误差，背景为其余区域预测对比度 RMS，体积比为占据体元数之比，三者均为 12³。6³ 的对应量与每件原始物理体积在 [scores.csv](scores.csv)。','件|臂|误差12|IoU12|内部|背景|体积比|误差6|IoU6|H1|H2|秒')
    for o in obs:
        for a in arms:
            r=cases[o,a]
            if r['panel']==cohort:
                row(name(o),a,*[real(r[k]) for k in 'fine_rel_l2 fine_iou fine_inside_rel_l2 fine_bg_rms fine_volume_ratio rel_l2 iou h1 h2'.split()],real(r['charged_s'],3))
section('时间与停止','锚点包括读取、共同求解与所有原波试探，网络秒是每件现拟时间。细化包括受限二次求解。读出包括冷读出装配、两套裸阵、码设计和组装。每件还要另付相同的拟合装配费。分摊仅平分共同装置与名义码，不平分网络、试探或裸阵。','件|臂|锚点|网络|细化|读出|总秒|分摊秒|受理/试探|停止')
for o in obs:
    for a in arms:
        r=cases[o,a]
        row(name(o),a,*[real(r[k],3) for k in 'anchor_s neural_s detail_s readout_s charged_s amortized_s'.split()],
            f"{r['accepted_detail']}/{r['detail_attempts']}",dict(mean_schedule='均值终点',detail_schedule='三步完成',no_measured_descent='双降未过').get(r['stop'],r['stop']))
section('B 相对 C0 的复波变化','正数表示变差。三项从同一 C0 点的端口切线和余项计算，严格合为带噪 RMS 的变化。无噪差只用于归因。','件|留出|三轴项|混合项|余项|带噪差|无噪差|重解差|重解扰动和')
for v in raw('components'):
    if v['contrast']=='B-C0' and v['group']!='fit':
        o=v['object_id']
        row(name(o),v['group'].upper(),*[real(v[k],6) for k in ['axial','mixed','remainder','delta']],
            real(pairs[o,'B-C0'][v['group']+'_clean'],6),real(v['double_delta'],6),real(v['bound'],4))
section('可动块的三轴灵敏度与材料下限','前三个比例分别用 C0 的入带、H1 与 H2 切线。真细节为全部真实块内非恒定材料中的三轴能量占比。最后两列用真值离线计算同一估计均值下最优的 12³ Rel-L2 下限。','件|可动块|入带|H1|H2|真细节|七维下限|三维下限')
sens={(r['object_id'],r['band']):r for r in raw('visibility') if r['subset']=='active'}
for r in raw('oracle'):
    o=r['object_id']
    row(name(o),r['active'],*[real(sens[o,k]['main'],6) for k in ['fit','h1','h2']],*[real(r[k],5) for k in ['truth_share','best_full','best_three']])
section('历史参照','只重算既有已曝光六件的旧端点评分。第六轮 J 放开均值、不用轨迹权，D、B 都放开均值且启用轨迹权，两者分别以三线性和神经场引导。差值为本轮 B 减历史方法，非同机运行。','件|旧臂|旧误差12|旧IoU12|旧H1|旧H2|Δ误差12|ΔIoU12|ΔH1|ΔH2')
for r in raw('history'):
    if r['same_algorithm']=='False':
        row(name(r['object_id']),r['reference'],*[real(r[p+k],5) for p in ('','diff_') for k in ('fine_rel_l2','fine_iou','h1','h2')])
(T/'TABLES_ZH.md').write_text('\n'.join(out)+'\n')
print(len(rows),'rows',len(pairs),'pair comparisons')
