"""Produce per-object and cost tables after scoring. No forecast selection."""
from common import *
from contract import TARGETS
from evaluate import write_csv,validate
from infer import resultpath
import json,csv
from collections import Counter
from paired_costs import extra_tables
LABELS=['四立方体','偏心核壳','空心立方体','双立方体','交叉棒','渐变壳']
def read(file):
    with file.open() as stream:return list(csv.DictReader(stream))
def med(g,k):return float(np.nanmedian([float(r[k]) for r in g]))
def rows_by(table,**kw):
    return [r for r in table if all(r[k]==str(v) for k,v in kw.items())]
def one(table,**kw):
    r,=rows_by(table,**kw)
    return r
def out():
    validate()
    scores=read(EVIDENCE/'scores.csv')
    summary=read(EVIDENCE/'summary.csv')
    history=read(EVIDENCE/'historical.csv')
    pairs=read(EVIDENCE/'pairs.csv')
    front=read(EVIDENCE/'frontend_trajectory.csv')
    a=json.loads((EVIDENCE/'training.json').read_text())
    batch=json.loads((EVIDENCE/'inference_clock.json').read_text())
    jobs=read(EVIDENCE/'jobs.csv')
    total=a['train_and_diagnostics_wall_s']+a['acquisition']['wall_s']
    text=['# 六件开域材料的逐件核对','',
          '[报告](REPORT_ZH.md) · [三维交互切面](atlas.html) · [120 条完整评分](evidence/scores.csv) · [历史 48 条](evidence/historical.csv) · [逐件配对差](evidence/pairs.csv) · [失配轨迹](evidence/frontend_trajectory.csv)','',
          '## 三种近端与两种历史解法','',
          '每行是同档六件的中位数。C 仅共同物理步，A 学习材料残差，B 无训练去噪。六步后可另接三次全波试探。PM 是历史直接法，Fisher 是历史无源 Virtual VNA。SNR 行不能合并当作十二件独立物体。拟合列表示用于成像的复波误差，单位和两种留出一样。','',
          '|dB|方法|端点|12³ 误差|24³ 误差|IoU|内部误差|背景 RMS|体积比|拟合/σ|H1/σ|H2/σ|含留出 s|',
          '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def line(*args):
        text.append('|'+'|'.join(str(v) for v in args)+'|')
    for r in summary:
        if r['arm'].startswith('A_'):continue
        label={'pm_one_stage':'PM','vvna_passive_cov':'Fisher'}.get(r['arm'],r['arm'])
        line(r['snr'],label,{'six':'六步','polish':'精修','fast':'历史短','full':'历史长'}[r['budget']],
             *[f'{float(r[k]):.4f}' for k in ('rel_l2','fine_rel_l2','iou_30','target_interior_rel_l2','background_rms','volume_ratio')],
             *[f'{float(r[k]):.2f}' for k in ('fit_sigma','h1_sigma','h2_sigma','charged_s')])
    text+=['','## 逐件对照','',
           'H1 与 H2 均用带噪测量，单位为复热噪声 RMS。空场比为误差范数除以测量减空场的范数，小于 1 才比直接预测空场好。热噪声参考分别为 1.04661 与 1.08355。C、A、B 后加 + 表示同样的精修。末列按热噪声双检验判定。重点体积列为空腔或气泡阈上填充率、偏心高核 IoU，其余显示大于等于一个粗格体积的连通块数。','']
    for nm,name in zip(LABELS,TARGETS):
        text+=['### '+nm,'',f'[70 dB 三切面与体积](figures/{name}_70.png) · [80 dB 三切面与体积](figures/{name}_80.png)','',
               '|dB|臂|12³ 误差|24³ 误差|IoU|内部|背景|H1/σ|H2/σ|H1 空场比|H2 空场比|重点体积|双通过|',
               '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for snr in SNRS:
            for b in ('six','polish'):
                for arm in ('C','A','B'):
                    r=one(scores,target=name,snr=snr,budget=b,arm=arm)
                    feat=('空处填充 %.1f%%'%(float(r['void_fill'])*100) if r['void_fill'] else
                          '核心 %.3f'%float(r['core_iou']) if r['core_iou'] else r['components']+' 块')
                    line(snr,arm+('+' if b=='polish' else ''),*[f'{float(r[k]):.3f}' for k in
                        ('rel_l2','fine_rel_l2','iou_30','target_interior_rel_l2','background_rms','h1_sigma','h2_sigma','h1_contrast_relative','h2_contrast_relative')],
                        feat,'是' if int(r['double_pass']) else '否')
        text+=['']
    text+=['## 一次只换近端','',
           '每行各有六件。Δ 取方法减 C 的逐材料差，再取中位数。误差越低越好，IoU 越高越好。四项同胜要求两项材料和两项波均改善。联合要求按冻结规则另看绝对波门、图像与历史短预算的时间比。','',
           '|dB|臂|端点|Δ误差|ΔIoU|ΔH1/σ|ΔH2/σ|图像同胜|波同胜|四项同胜|双过线|联合|',
           '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for snr in SNRS:
        for b in ('six','polish'):
            for arm in ('A','B'):
                g=rows_by(pairs,snr=snr,budget=b,arm=arm)
                line(snr,arm,b,*[f'{med(g,k):+.4f}' for k in ('rel_l2','iou_30','h1_sigma','h2_sigma')],
                     *[sum(int(r[k]) for r in g) for k in ('both_image','both_waves','four_improve')],
                     one(summary,snr=snr,budget=b,arm=arm)['double_pass'],sum(int(r['joint']) for r in g))
    text+=['','## 逐频逐码的前端传播','',
           '以下分组仍各有六件。A_cal 为同次去嵌，A_raw 为裸接，A_noise 叠加标准和目标独立附加噪声，A_drift 仅在目标端引入位移档。相对材料差以原理想面 A 的相同层为分母。所有分数都按原始浮点运行，不替换为量化诊断。','',
           '|dB|前端|材料误差|IoU|H1/σ|H2/σ|首层相对差|末层相对差|双过线|',
           '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for snr in SNRS:
        for arm in ('A','A_cal','A_raw','A_noise','A_drift'):
            g=rows_by(front,snr=snr,arm=arm)
            r=one(summary,snr=snr,budget='six',arm=arm)
            line(snr,arm,*[f'{float(r[k]):.4f}' for k in ('rel_l2','iou_30','h1_sigma','h2_sigma')],
                 *[f'{med(g,k):.5g}' if g else '0' for k in ['step_1','step_6']],r['double_pass'])
    text+=['','## 端到端计费','',
           f'造波 {a["acquisition"]["wall_s"]:.2f} s，逐层训练与诊断 {a["train_and_diagnostics_wall_s"]:.2f} s，合计 {total:.2f} s。若按 12 份成像请求摊销，每份 {total/12:.2f} s。仅按 6 件各一次，摊销 {total/6:.2f} s。对任意 N 次请求，另加 {total:.2f}/N 秒。三进程总批次墙钟 {batch["wall_s"]:.2f} s，84 条作业进程 CPU 合计 {sum(float(r["cpu_s"]) for r in jobs):.2f} s。并行的各臂墙钟不能直接相加当作总历时。','',
           '各列按对象独立取中位，因此分项之和可能和总列不同。推理已含近端、六层物理更新和终点评估。计费含权重读入、去嵌、推理、本端点精修和本端点留出读出。CPU 分列不含读权重与去嵌。共用装配、输入 I/O、创建重放波和写盘见作业表，采集时间另计。','',
           '|dB|臂|端点|去嵌 s|推理 s|其中近端 ms|精修 s|留出 s|计费 s|CPU s|体域卷积右端|',
           '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['arm'] not in ARMS:continue
        g=rows_by(scores,snr=r['snr'],arm=r['arm'],budget=r['budget'])
        line(r['snr'],r['arm'],r['budget'],f"{float(r['cal_s']):.3f}",f"{float(r['inference_s']):.2f}",
             f"{1000*float(r['prior_s']):.2f}",*[f'{float(r[k]):.2f}' for k in ('refine_s','predict_s','charged_s','charged_cpu_excl_loading')],
             f"{np.median([sum(int(q[k]) for k in ['fit_green_rhs','refine_green_rhs','predict_green_rhs']) for q in g]):.0f}")
    logs=[json.loads(resultpath(r['target'],int(r['snr']),r['arm']).with_suffix('.json').read_text()) for r in jobs]
    stats=dict(jobs=len(jobs),subproblems=sum(len(q['layers']) for q in logs),
        limit_60=sum(k['inner_iterations']==60 for q in logs for k in q['layers']),
        inference_stop=dict(Counter(r['stop'] for r in scores if r['budget']=='six')),
        refinement_stop=dict(Counter(r['stop'] for r in scores if r['budget']=='polish')),
        max_fit=max(float(r['max_fit_state']) for r in scores),max_predict=max(float(r['max_prediction_state']) for r in scores),
        failures=sum(len(q['failures']) for q in logs),setup_s=sum(float(r['setup_s'])+float(r['held_setup_s']) for r in scores if r['budget']=='six'),
        arm_cpu_s=sum(q['job_cpu_s'] for q in logs),generation_train_wall=total,
        online_wall_s=batch['wall_s'],train_main_and_workers_cpu_s=a['worker_cpu_s']+a['main_cpu_s'],
        generation_cpu_s=sum(g['cpu_s'] for g in a['generation']))
    floors=read(PARENT/'evidence/grid_floor.csv')
    grid=[]
    for snr in SNRS:
        for target in TARGETS:
            r=one(scores,snr=snr,arm='C',budget='six',target=target)
            v=dict(target=target,snr=snr)
            for key in ['h1','h2']:
                g=rows_by(floors,target=target,view=key,snr_db=snr)
                v[key+'_noise']=float(r[key+'_noise_realization_sigma'])
                v[key+'_limit']=float(r[key+'_limit'])
                v[key+'_projected_true_sigma']=float(np.sqrt(np.mean([float(u['projected_truth_noise_units'])**2 for u in g])))
            grid.append(v)
    write_csv('references.csv',grid)
    write_json(EVIDENCE/'costs.json',stats)
    text+=['',f"原方程最大相对残差为求解 {stats['max_fit']:.3g}、留出 {stats['max_predict']:.3g}。六步内层 {stats['subproblems']} 次二次子问题中有 {stats['limit_60']} 次到达 60 步。共用装配合计 {stats['setup_s']:.2f} s。实际停因和复核计数见[成本摘要](evidence/costs.json)、[逐作业计时](evidence/jobs.csv)与[封存记录](evidence/prediction_seal.json)。",
        '', '## 噪声与网格','',
        '第一对是细网清洁生成波与带噪读数的差。第二对是体积平均真值用 12³ 正演相对于 24³ 清洁生成波的差，含名义开关与实际开关的区别。H1 按四个等长频块平方平均后开方。此处的真材料重放用[父研究离线正演结果](../port_maxwell_highres_3d_benchmark_20261211/evidence/grid_floor.csv)，只能用于诊断。其他粗格材料可能拟合得更好。','',
        '|dB|对象|H1 纯噪声/σ|H2 纯噪声/σ|H1 投影重放/σ|H2 投影重放/σ|','|---:|---|---:|---:|---:|---:|']
    for v in grid:
        line(v['snr'],LABELS[TARGETS.index(v['target'])],*[f"{v[k]:.3f}" for k in ('h1_noise','h2_noise','h1_projected_true_sigma','h2_projected_true_sigma')])
    text+=extra_tables(scores,history,write_csv)
    (HERE/'TABLES_ZH.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':out()
