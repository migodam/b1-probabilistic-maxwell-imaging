"""Report declared elapsed time separately from process CPU and full-grid work counts."""
from statistics import median
def extra_tables(scores,history,write_csv):
    old={(r['target'],r['snr'],r['arm'],r['budget']):r for r in history}
    controls={(r['target'],r['snr'],r['budget']):r for r in scores if r['arm']=='C'}
    keys=('rel_l2','fine_rel_l2','iou_30','h1_sigma','h2_sigma')
    cost=[];threshold=[]
    for r in scores:
        n,s,a,b=[r[k] for k in ('target','snr','arm','budget')]
        if a not in ('A','B','C'):continue
        c=controls[n,s,b]
        pm=old[n,s,'pm_one_stage','fast']
        # The archived CPU meter excludes readout, unlike the charged wall clock.
        cpu=float(r['inference_cpu'])+float(r['refine_cpu'])
        wall=float(r['charged_s'])
        rhs=sum(int(r[k]) for k in ('fit_green_rhs','refine_green_rhs','predict_green_rhs'))
        q=dict(target=n,snr=int(s),arm=a,budget=b,fit_cpu=cpu,total_rhs=rhs,charged_s=wall,
               fast_pm_wall_ratio=float(pm['charged_s'])/wall,
               fast_pm_fit_cpu_ratio=float(pm['cpu_seconds'])/cpu,
               fast_pm_rhs_ratio=float(pm['total_mvp'])/rhs,
               c_fit_cpu_ratio=(float(c['inference_cpu'])+float(c['refine_cpu']))/cpu,
               c_wall_ratio=float(c['charged_s'])/wall,
               c_rhs_ratio=sum(int(c[k]) for k in ('fit_green_rhs','refine_green_rhs','predict_green_rhs'))/rhs)
        for base,ref in [('pm_fast',pm),('pm_full',old[n,s,'pm_one_stage','full']),
                         ('fisher_fast',old[n,s,'vvna_passive_cov','fast']),('fisher_full',old[n,s,'vvna_passive_cov','full'])]:
            for k in keys:q[base+'_'+k+'_delta']=float(r[k])-float(ref[k])
            q[base+'_image']=int(q[base+'_rel_l2_delta']<0 and q[base+'_iou_30_delta']>0)
            q[base+'_waves']=int(q[base+'_h1_sigma_delta']<0 and q[base+'_h2_sigma_delta']<0)
        cost.append(q)
        if a=='C':continue
        for i in range(20,51,5):
            k=f'iou_{i}'
            threshold.append(dict(target=n,snr=s,arm=a,budget=b,threshold=i/100,
                                  iou=float(r[k]),iou_c=float(c[k]),delta=float(r[k])-float(c[k])))
    assert len(cost)==72 and len(threshold)==336
    write_csv('paired_costs.csv',cost)
    write_csv('iou_sensitivity.csv',threshold)
    text=['','## 把节省计算和学习增益分开','',
          '按单件先算对照量除以本臂用量，再取六件中位数。大于 1 表示本臂更省。PM 取历史短预算。墙钟含独立读出，拟合 CPU 不含读出、标准校准和训练，卷积右端数含读出。CPU 秒取工作进程实际使用的处理器时间。C 是当轮同预算物理对照，精修臂对比精修后的 C。PM 同胜表示材料误差下降和 IoU 上升两项同时满足，波同胜要求 H1、H2 相比 PM 同降。','',
          '|dB|臂|预算|PM/墙钟|PM/拟合 CPU|PM/卷积右端|C/拟合 CPU|墙钟减半件数|PM 图像同胜|PM 波同胜|',
          '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in (70,80):
        for b in ('six','polish'):
            for a in ('C','A','B'):
                g=[r for r in cost if (r['snr'],r['arm'],r['budget'])==(s,a,b)]
                assert len(g)==6
                vals=[s,a,b]+[f'{median(z[k] for z in g):.2f}' for k in
                              ('fast_pm_wall_ratio','fast_pm_fit_cpu_ratio','fast_pm_rhs_ratio','c_fit_cpu_ratio')]
                vals += [sum(z['fast_pm_wall_ratio']>=2 for z in g)]+[sum(z[k] for z in g) for k in ('pm_fast_image','pm_fast_waves')]
                text.append('|'+'|'.join(map(str,vals))+'|')
    text+=['','本次与历史的系统负载不同。正式批次前 50 条作业完成后，在本机将三个工作进程轮转至约一个核的总用量，影响 80 dB 的墙钟。保留原墙钟、停顿及进程 CPU 分项。CPU 频率、缓存和共用设备仍可能影响速度。用旧研究的时钟只能作描述性比较。[全部逐件差与计费](evidence/paired_costs.csv)同时保留对历史长预算和无源 Fisher 的比较。','',
           '## 分割阈值会不会改变结论','',
           '每格为六件中 IoU 严格高于同预算 C 的件数。使用细格三维体积，主要阈值固定为 0.30。[配对分数](evidence/iou_sensitivity.csv)','',
           '|dB|臂|预算|0.20|0.25|0.30|0.35|0.40|0.45|0.50|','|---:|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in ('70','80'):
        for b in ('six','polish'):
            for a in ('A','B'):
                g=[r for r in threshold if (r['snr'],r['arm'],r['budget'])==(s,a,b)]
                row=[s,a,b]+[sum(r['delta']>0 for r in g if r['threshold']==i/100) for i in range(20,51,5)]
                text.append('|'+'|'.join(map(str,row))+'|')
    return text
