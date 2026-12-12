"""Read sealed arrays to tabulate all endpoints, the mean/detail identity, and numerical separation."""
from score import *
from collections import Counter

def make():
    seal=read_json(OUT/'seal.json')
    assert seal['prediction_seal'] and read_json(HERE/'verification.json')['count']==NPOINTS
    raw=csvrows(HERE/'scores.csv')
    signed=csvrows(HERE/'signed.csv')
    trials=csvrows(HERE/'trajectory.csv')
    perf=csvrows(HERE/'precision.csv')
    old=csvrows(HERE/'historical_C.csv') if NA==4 else []
    order=('C0','C','D','B') if NA==4 else ('C0','D','B')
    scores={(r['object_id'],r['arm']):r for r in raw}
    precision={(r['object_id'],r['arm']):r for r in perf}
    pr=read(OUT/'predictions.npz')
    db=read(OUT/'double.npz')
    with np.load(DATA/'sealed.npz',allow_pickle=False) as source:
        records={k:source[k] for k in 'truth truth_fine h1_raw h2_raw'.split()}
    mean=lambda v:v.reshape(6,2,6,2,6,2).mean((1,3,5))
    full=lambda m:np.kron(m,np.ones((2,)*3))
    l2=lambda x:float(np.linalg.norm(x)**2)
    energy=[];steps=[]
    for i,o in enumerate(IDS):
        true=records['truth_fine'][i]
        mstar=mean(true)
        truth6=records['truth'][i]
        detail=true-full(mstar)
        U=l2(true)
        for a in order:
            j=ARMS.index(a)
            z=pr['u'][i,j]
            m=pr['x'][i,j]
            q=z-full(m)
            total=l2(true-z)
            common=8.*l2(m-mstar)
            mismatch=l2(q-detail)
            assert abs(total-common-mismatch)<1e-8
            assert abs(np.sqrt(total/U)-float(scores[o,a]['fine_rel_l2']))<1e-11
            energy.append(dict(object_id=o,arm=a,true_coarse_mean_max_abs=float(abs(mstar-truth6).max()),
               true_coarse_mean_rel=float(np.linalg.norm(mstar-truth6)/np.linalg.norm(truth6)),
               total_mse=total/U,mean_mse=common/U,detail_mse=mismatch/U,truth_detail=l2(detail)/U,
               detail_share_recovered=1.-mismatch/l2(detail),closure=total-common-mismatch))
            local=[r for r in trials if r['object_id']==o and r['arm']==a]
            count=Counter();before=None
            for r in local:
                n=r['n']
                if r['stage']=='transfer':trans=float(r['fit_rms'])
                if r['stage'] in ('mean','details'):
                    key='detail' if r['stage']=='details' else 'mean'+n
                    count[key+'_tried']+=1
                    if r['accepted']=='True':count[key+'_ok']+=1
                    if float(r['sse'])>=before:count[key+'_failed_raw']+=1
                    if float(r['after'])>=float(r['before']):count[key+'_failed_cost']+=1
                if r['accepted']=='True':
                    before=float(r['sse'])
                    if n=='6':coarse=float(r['fit_rms'])
            row=scores[o,a]
            sec=lambda k:float(row[k])
            steps.append(dict(object_id=o,arm=a,raw6=coarse,transfer=trans,raw12=sec('fit_rms'),
                              refine_s=sec('fit_solver_s')-sec('anchor_s')-sec('inference_s') if a in ('D','B') else 0.,
                              **{s+'_'+k:count[s+'_'+k] for s in ('mean6','mean12','detail')
                              for k in ('ok','tried','failed_raw','failed_cost')}))
    save_csv(HERE/'split.csv',energy)
    save_csv(HERE/'stages.csv',steps)
    rates=[]
    for item in signed:
        first,last=item['contrast'].split('-')
        group=item['group'];o=item['object_id'];i=IDS.index(o)
        clean_key=group+'_clean_rms_over_sigma'
        prec_key='h1_coupled' if group=='h1' else 'h2_all'
        upper0=upper if group=='h2' else np.asarray
        x=lambda arm:upper0(db[group][i,ARMS.index(arm)]-records[group+'_raw'][i])/(np.sqrt(2.)*HOLDOUT_SIGMA)
        bound=sum(float(precision[o,b][prec_key]) for b in (first,last))
        delta=float(item['raw_score_delta'])
        double=float(rms(x(first))-rms(x(last)))
        clean=float(scores[o,first][clean_key])-float(scores[o,last][clean_key])
        rates.append(dict(object_id=o,contrast=item['contrast'],group=group,delta=delta,double_delta=double,
                          bound=bound,ratio=abs(delta)/max(bound,1e-30),same_sign=double*delta>0.,
                          clean_delta=clean,noise_sign_same=delta*clean>0.))
    save_csv(HERE/'separation.csv',rates)
    pieces=[]
    def put(*s):pieces.extend([*s,''])
    def table(head,vals):
        fields=head.split()
        pieces.append('|'+'|'.join(fields)+'|')
        pieces.append('|---|'+'---:|'*(len(fields)-1))
        for v in vals:
            assert len(v)==len(fields),(v,head)
            pieces.append('|'+'|'.join(map(str,v))+'|')
        pieces.append('')
    def num(x):return f'{float(x):.4f}'
    def f3(x):return f'{float(x):.3f}'
    def chosen(row,fields):return [num(row[k]) for k in fields.split()]
    def caption(o):return o[-2:]
    put('# 闭腔逐件数据与费用','[研究裁决](REPORT_ZH.md) · [公式及复算]('+('METHODS_ZH.md' if NA==4 else '../METHODS_ZH.md')+') · [主评分](scores.csv) · [观测 ID]('+('inputs.csv' if NA==4 else '../inputs.csv')+')')
    put('## 真实读出的 12³ 材料与复波',
        '逐件列出各臂。内部以参考值 χ≥.35 定义，体积比为预测阈值体积除以参考值。H1 与 H2 使用未参与求解的带噪复波，单位为额定复热噪声 RMS σ。')
    table('对象 臂 Rel-L2 IoU 内部 背景 体积比 H1 H2 墙钟秒',[
        [caption(o),a,*chosen(scores[o,a],'fine_rel_l2 fine_iou fine_inside_rel_l2 fine_bg_rms fine_volume_ratio h1_noisy_rms_over_sigma h2_noisy_rms_over_sigma'),f3(scores[o,a]['charged_s'])]
        for o in IDS for a in order])
    if NA==4:
        put('## 6³ 均值与旧对照',
            'C、D、B 的 6³ 输出逐项相同。旧 C 采用此前 6³ 全波重建并以 6³ 读出，只作历史参照。这张表后三列独立列出旧 C 的 6³ IoU、新站和新频误差。')
        table('对象 臂 Rel-L2 IoU 内部 背景 体积比 旧C-IoU 旧C-H1 旧C-H2',[
            [caption(o),'C=D=B' if a=='C' else a,*chosen(scores[o,a],'rel_l2 iou inside_rel_l2 bg_rms volume_ratio'),*chosen(next(r for r in old if r['object_id']==o),'iou h1_noisy_rms_over_sigma h2_noisy_rms_over_sigma')]
            for o in IDS for a in order if a in ('C','C0')])
    else:
        put('## 三臂共同 6³ 均值','三臂均值由三次独立求解得到，逐项相同。')
        table('对象 Rel-L2 IoU 内部 背景 体积比',[[caption(o),*chosen(scores[o,'C0'],'rel_l2 iou inside_rel_l2 bg_rms volume_ratio')] for o in IDS])
    put('## 逐级停机与同机实际费用',
        '步数为受理数/试探数。均值步的首列使用 6³，第二列为 12³ 保持块常量。各臂两段均值求解各至多 6 步，细化至多 3 步。后续列是独立计时的秒数，均值求解包括合法数据读取，引导包含网络拟合或三线性插值和投影，细化包含全部物理重算及拒绝，读出含留出模型装配。全额再计入拟合模型装配。')
    def count(r,s):return str(r[s+'_ok'])+'/'+str(r[s+'_tried'])
    stages={(x['object_id'],x['arm']):x for x in steps}
    table('对象 臂 粗均值 细均值 细节 均值秒 引导秒 细化秒 读出秒 全额秒 分摊秒',[
        [caption(o),a,*(count(stages[o,a],s) for s in ('mean6','mean12','detail')),
         *(f3(scores[o,a][k]) for k in ('anchor_s','inference_s')),f3(stages[o,a]['refine_s']),
         *(f3(scores[o,a][k]) for k in ('readout_s','charged_s','amortized_s'))]
        for o in IDS for a in order])
    put('## 单独识别网络引导增量',
        '下表各差都是 B 减 D。净波差与直接双精度重解的差均用 σ 表示。数值倍数取该物体两组波中较小的 |净波差| / (B 读出复核差 + D 读出复核差)。此项只分辨读出算术，不检验优化收敛或重复实验的显著性。')
    dif={r['object_id']:r for r in csvrows(HERE/'deltas.csv') if r['contrast']=='B-D'}
    bd={(r['object_id'],r['group']):r for r in rates if r['contrast']=='B-D'}
    table('对象 ΔRel-L2 ΔIoU ΔH1 双精度ΔH1 ΔH2 双精度ΔH2 数值倍数',[
        [caption(o),*chosen(dif[o],'fine_rel_l2 fine_iou'),*(num(bd[o,h][k]) for h in ('h1','h2') for k in ('delta','double_delta')),
         '%.2e'%min(float(bd[o,h]['ratio']) for h in ('h1','h2'))] for o in IDS])
    put('## 细节对材料误差的贡献',
        '本表各能量用真实 12³ 标签的平方范数归一。均值项为 8‖m−Mt‖²/‖t‖²，未补偿细节为 ‖Πt‖²/‖t‖²。二者相加得相应均值法的相对误差平方。D 或 B 的剩余细节与均值项相加，得到相应臂的相对误差平方。恢复比为相对同均值法消除的块内细节误差比例。')
    e={(r['object_id'],r['arm']):r for r in energy}
    base='C' if NA==4 else 'C0'
    table('对象 均值项 未补偿细节 D剩余 B剩余 D恢复比 B恢复比',[
        [caption(o),num(e[o,base]['mean_mse']),*(num(e[o,a]['detail_mse']) for a in (base,'D','B')),
         *(f"{e[o,a]['detail_share_recovered']:.1%}" for a in ('D','B'))] for o in IDS])
    put('[分解原表](split.csv) · [阶段计数](stages.csv) · [复核差异](separation.csv) · [双精度重解](precision.csv) · [逐步原波](trajectory.csv) · [二次求解](quadratics.csv)')
    (HERE/'TABLES_ZH.md').write_text('\n'.join(pieces)+'\n')
    print('B-D separation',min(r['ratio'] for r in bd.values()),'double sign',sum(r['same_sign'] for r in rates),len(rates))
    print('B-D compare noise',sum(r['noise_sign_same'] for r in bd.values()))
    print('recovered',*(np.median([e[o,a]['detail_share_recovered'] for o in IDS]) for a in ('D','B')))
if __name__=='__main__':make()
