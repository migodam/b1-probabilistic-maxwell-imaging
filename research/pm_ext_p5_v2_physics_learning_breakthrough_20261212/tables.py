"""All paired endpoint tables and elapsed-cost ledgers, generated only after forecast closure."""
from offline import *
from collections import Counter
import statistics
LABEL=dict(zip(TARGETS,('四立方','偏心核壳','空心立方','双立方','交叉条','渐变壳')))
STAGES=dict(seed='初值',six='六步',coarse='七步',fine='细网',fast='短程',full='长程')
def num(r,k):
    return float(r[k])
def fmt(r,k,n=3):
    return ('%.*f'%(n,float(r[k]))) if r.get(k,'')!='' else '—'
def med(rows,k):
    return float(np.median([num(r,k) for r in rows]))
def count(rows,k):
    return int(sum(num(r,k) for r in rows))
def flag(val):
    return '✓' if int(val) else '×'
def filterrows(rows,**kw):
    return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
def delta(samples):
    results=[]
    for method in ('C','INIT','PM','Fisher','RAW'):
        for stage in STAGES:
            g=filterrows(samples,baseline=method,stage=stage)
            if not g:continue
            for k in ('rel_l2','iou_30','h1_sigma','h2_sigma','charged_s','native_l2','native_iou','target_interior_rel_l2','background_rms'):
                pairs=[filterrows(g,target=n) for n in TARGETS]
                assert all(len(p)==2 for p in pairs)
                d=np.array([[num(r,k) for r in p] for p in pairs])
                sign=-1 if k in ('iou_30','native_iou') else 1
                m=d.mean(1)
                results.append(dict(baseline=method,stage=stage,metric=k,n=6,median_delta=np.median(m),mean_delta=m.mean(),
                    paired_win=int((sign*m<0).sum()),consistent_win=int((sign*d<0).all(1).sum()),
                    consistent_loss=int((sign*d>0).all(1).sum()),**dict(zip(TARGETS,m))))
    write_csv(E/'object_differences.csv',results)
    return results
def audit(rows):
    jobs=getcsv(E/'jobs.csv')
    trials=getcsv(E/'trajectory.csv')
    q=getcsv(E/'quadratics.csv')
    ledgers=[]
    for j in jobs:
        query={k:j[k] for k in ('target','snr','arm')}
        r,=filterrows(rows,**query,stage='fine')
        g=filterrows(trials,**query)
        steps=[t for t in g if t['kind']!='transport']
        ts=[t for t in g if t['kind']=='transport']
        lift,=ts
        used=filterrows(q,**query)
        accepted=[t for t in steps if t['accept']=='True']
        assert len(accepted)==int(r['accepted'])
        assert all(num(t,'before')>num(t,'loss') for t in accepted)
        first=num(steps[0],'before')
        for t in g:
            assert abs(first-num(t,'before'))<max(1.e-9,first*1.e-8)
            if t['accept']=='True':first=num(t,'loss')
        for k in ('seed','six','coarse','fine'):
            out,=filterrows(rows,**query,stage=k)
            expected=num(out,'online_s')+num(out,'forecast_s')+num(out,'reading_s')+num(out,'load_weights_s')
            assert abs(expected-num(out,'charged_s'))<1.e-6
        first_layer=num(r,'layer_s')
        obs=num(r,'reading_s')+num(r,'load_weights_s')
        timer=obs+num(r,'online_s')+num(r,'forecast_s')
        full=obs+num(j,'job_s')
        ledgers.append(dict(**query,device=j['device'],pde=j['pde'],load=num(j,'operating_load'),
          input_and_load=obs,initial_and_unroll=first_layer,bps_net=r['bps_net_s'],prox=r['prox_s'],
          coarse_tail=r['refine_s'],fine=r['fine_s'],closing_readout=r['forecast_s'],
          other=num(r,'online_s')-first_layer-num(r,'refine_s')-num(r,'fine_s'),
          charged=timer,full_job=full,extra_checkpoints=full-timer,job_cpu=j['job_cpu'],
          physics=r['forward_s'],tangent=r['schur_jac_s'],subproblems=r['qp_s'],
          q_total=len(used),q_at_kkt=sum(t['inner_stop']=='kkt' for t in used),
          q_deferred=sum(t['skipped']=='True' for t in used),
          q_max_kkt=max(num(t,'kkt') for t in used),attempts=len(steps),accepted=len(accepted),
          attempts_rejected=len(steps)-len(accepted),transport_ratio=num(lift,'loss')/max(num(lift,'before'),1e-30),
          state_bands=r['state_calls'],green_rhs=r['green_rhs'],lu_bands=r['lu_bands'],cpu_fallback_columns=r['cpu_fallback_columns'],
          held_rhs=r['forecast_rhs'],fit_sigma=r['fit_sigma'],peak=r['peak'],alert=r['alert']))
    write_csv(E/'ledger.csv',ledgers)
    return ledgers
def audit_alerts(src):
    oo=getcsv(J/'ood/pressure/summary.csv')
    assert len(oo)==20
    write_csv(E/'pressure.csv',oo)
    infos=[]
    for group,arr in [('panel',filterrows(src,arm='A',stage='fine')),('ood',filterrows(oo,arm='A',stage='fine'))]:
        for r in arr:
            name=r['target'] if group=='panel' else r['family']
            bad=(num(r,'h1_sigma')>9 or num(r,'h2_sigma')>12) if group=='panel' else (num(r,'h1')>9 or num(r,'h2')>12)
            fit=num(r,'fit_sigma');peak=num(r,'decision_peak' if group=='panel' else 'peak')
            alert=fit>2.5 or peak>=5.49
            assert alert==(r['alert']=='True')
            infos.append(dict(group=group,target=name,snr=r['snr'],fit_sigma=fit,peak=peak,fit_alert=int(fit>2.5),
                        peak_alert=int(peak>=5.49),alert=int(alert),waves_failed=int(bad),miss=int(bad and not alert),
                        mistrigger=int(alert and not bad)))
    write_csv(E/'alerts.csv',infos)
    return infos
def main():
    check()
    rows=getcsv(E/'scores.csv')
    pairs=getcsv(E/'paired.csv')
    front=getcsv(E/'front.csv')
    full=filterrows(rows,stage='fine',arm='A')
    assert len(full)==12 and len(rows)==288
    obj=delta(pairs)
    ledger=audit(rows)
    alerts=audit_alerts(rows)
    s=[]
    def title(text):s.extend(('',text,''))
    def table(head):
        fields=head.split('|')
        s.extend(('|'+head+'|','|---|'+'---:|'*(len(fields)-1)))
    def line(*items):s.append('|'+'|'.join(str(it) for it in items)+'|')
    title('# 开域盲波、材料和计算量逐件表')
    title('6 个独立材料，每件两个噪声条件。把同一终点的材料和两组预测放在同一行。粗格 IoU 是母合同，原生 IoU 用实际正演的材料。A、CAL 与 RAW 训练权重相同。完整虚部和实部在[数值包](HANDOFF_ZH.md)。')
    title('[逐终点材料与复波](evidence/scores.csv) · [均值与中位数](evidence/summary.csv) · [差值](evidence/paired.csv) · [逐物体合并](evidence/object_differences.csv) · [计时与求解](evidence/ledger.csv) · [冻结条件](FREEZE_ZH.md)')
    title('## 1　主终点与逐项门槛')
    title('四项为 Rel-L2 ≤ 0.30、粗格 IoU ≥ 0.70、H1 ≤ 9σ、H2 ≤ 12σ。再加耗时 ≤ 80 s、相对历史 PM 长程耗时比 ≥ 3 及适用结构不差，得到全项。速度比只描述本次与历史计时。')
    table('物体|dB|Rel-L2|粗格 IoU|原生 IoU|H1 / σ|H2 / σ|秒|PM 秒比|四项|结构|全项|告警')
    for r in full:
        line(LABEL[r['target']],r['snr'],fmt(r,'rel_l2'),fmt(r,'iou_30'),fmt(r,'native_iou'),fmt(r,'h1_sigma',2),fmt(r,'h2_sigma',2),
             fmt(r,'charged_s',2),fmt(r,'speed_ratio',2),flag(r['joint4']),flag(r['structure']) if (r['core_mean'] or r['void_fill']) else '—',flag(r['joint']),'有' if r['alert']=='True' else '无')
    title('## 2　同材料配对的差异')
    title('先在同一材料、同一噪声档取 A 减对照，再在物体内对两档取平均，最后对六个物体汇总。IoU 正差有利，其他列负差有利。双档胜要求单件两次都严格占优。平局不计胜。样本是已有固定基准，表中没有总体显著性的推断。')
    table('对照|指标|差的中位|差的平均|胜 / 6|双档胜 / 6|双档负 / 6')
    for r in filterrows(obj,stage='fine'):
        line(r['baseline'],r['metric'],fmt(r,'median_delta',4),fmt(r,'mean_delta',4),r['paired_win'],r['consistent_win'],r['consistent_loss'])
    title('## 3　结构是否保真')
    title('以细格真值中 χ>3.9 确定偏心强核，以 χ≥2.95 判定估计核。空腔中的 χ≥0.30 记填充。渐变壳的掩膜可能包含部分填充单元，因此比较与真值填充率的绝对差。原生指标在进入正演的材料上计算，重复投影的对照见原始表中 projected 前缀字段。')
    table('物体|dB|方案|真核均值|估计均值|核 IoU|真腔填充|估计填充|腔内均值')
    def select(r):return (r['stage']=='full' or r['stage']=='fine' and r['arm']!='CAL')
    for r in rows:
        if not select(r) or not (r['core_mean'] or r['void_fill']):continue
        line(LABEL[r['target']],r['snr'],r['arm'],*[fmt(r,k) for k in ('core_truth','core_mean','core_iou','void_truth','void_fill','void_mean')])
    title('## 4　按母合同可达到的粗格 IoU')
    table('物体|最佳粗块数|交集格点|并集格点|上限|0.70 可达')
    for r in getcsv(E/'ceilings.csv'):
        line(LABEL[r['target']],r['coarse_blocks'],r['intersection'],r['union'],fmt(r,'maximum',5),flag(r['attainable']))
    title('该上限仅依赖离线真值掩膜和重复操作，不能用于估计材料或选择终点。[交换论证](THEORY_ZH.md)')
    title('## 5　新馈路的两种输入')
    title('误差以理想输入与输出为分母。轨迹是从初值到细网终点逐步材料相对差的最大值。逐位列要求全部时刻材料、实际正演材料和入带与留出波的字节均相同。CAL 时间包含数值合成前端与去嵌，实际测标准所需的采集时间未知。')
    table('物体|dB|输入|未舍入波差|半格余量|最大复数误差|全程最大|H1 差|H2 差|逐位相同')
    for r in filterrows(front,stage='fine'):
        bit=all(int(r[k+'_bit']) for k in ['input','history','x','material','fit','h1','h2'])
        cal=r['arm']=='CAL'
        line(LABEL[r['target']],r['snr'],r['arm'],'%.3g'%num(r,'cal_rel' if cal else 'raw_rel'),
            '%.2g'%num(r,'margin') if cal else '—','%.2g'%num(r,'max_abs') if cal else '—',
            *['%.3g'%num(r,k) for k in ('worst_trajectory','h1_rel','h2_rel')],flag(bit))
    title('## 6　开域同机时钟')
    title('逐臂独立冷载。首列含读量测及实际使用权重的准备。展开包含反投影、神经提案、前端和原波审计，直到第六状态。后续两段为第七状态、换网及三次细步，读出为主终点预测。总计包含少量循环间开销。整作业再计先前三个检查点的预测。右端次数只计四频拟合中的 Green 算子作用，支撑 LU 次数另列。')
    table('物体|dB|臂|设备|输入|展开|粗尾|细步|读出|总计|整作业|CPU|状态频次|Green 列|LU|内层未达标')
    for r in ledger:
        line(LABEL[r['target']],r['snr'],r['arm'],r['device'],*[fmt(r,k,2) for k in ('input_and_load','initial_and_unroll','coarse_tail','fine','closing_readout','charged','full_job','job_cpu')],
             r['state_bands'],r['green_rhs'],r['lu_bands'],r['q_total']-r['q_at_kkt'])
    title('## 7　峰值 εᵣ = 9 的独立压力件')
    title('只读拟合波和重建材料，在入带标准化误差 >2.5 或12³ 材料峰值 ≥5.49 时发出告警。评价时才读取真值和两组未见波。告警针对物理失配或触顶，不能确定原因。')
    table('类型|Rel-L2|粗格 IoU|原生 IoU|峰值 χ|拟合 / σ|H1 / σ|H2 / σ|秒|告警')
    for r in filterrows(getcsv(E/'pressure.csv'),stage='fine'):
        line(r['family'],*[fmt(r,k) for k in ('l2','iou_coarse','iou','peak','fit_sigma','h1','h2','charged_s')],'有' if r['alert']=='True' else '无')
    title('[压力轨迹](evidence/pressure.csv) · [逐件告警和越线](evidence/alerts.csv)')
    for group in ('panel','ood'):
        ar=filterrows(alerts,group=group)
        label='开域两档共' if group=='panel' else '独立压力共'
        title(f"{label} {len(ar)} 次，告警 {count(ar,'alert')} 次，其中单看入带残差会报 {count(ar,'fit_alert')} 次。相对于 H1 或 H2 超门槛的 {count(ar,'waves_failed')} 次，联合警报漏掉 {count(ar,'miss')} 次，另有 {count(ar,'mistrigger')} 次告警时两组波均过线。")
    title('## 8　内部、背景与三维体积')
    title('内部与背景沿用母合同 12³ 掩膜。体积比为估计的前景体积除以真值前景体积，1 为等体积。原生误差按 24³ 连续材料计算。H1 和 H2 原波差采用全部独立复数的残差范数除以实测范数，不减去背景。')
    for n in TARGETS:
        title('### '+LABEL[n])
        table('dB|方法|内部 L2|背景 RMS|粗格体积比|原生体积比|原生 L2|H1 原波差|H2 原波差')
        for r in filterrows(rows,target=n):
            if select(r):line(r['snr'],r['arm'],*[fmt(r,k,4) for k in ('target_interior_rel_l2','background_rms','volume_ratio','native_volume','native_l2','h1_raw_rel','h2_raw_rel')])
        for snr in (70,80):
            title(f'![{LABEL[n]} {snr} dB](figures/{n}_{snr}.png)')
    (U/'TABLES_ZH.md').write_text('\n'.join(s).strip()+'\n')
if __name__=='__main__':main()
