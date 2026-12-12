"""Readable individual records and matched analysis. Offline only."""
from evaluate import *
from gallery import GROUPS
def main():
    verify()
    scores=records('scores')
    probe=records('witness')
    mem=records('runtime')
    out=['# 逐件数值与过线条件','',
      '[主报告](REPORT_ZH.md) · [切面、体积与逐码复波](gallery.html) · [三轴比较](frontier.html) · [完整分数](evidence/scores.csv) · [时间](evidence/runtime.csv) · [补偿](evidence/witness.csv)','',
      '每个材料的 70 与 80 dB 是配对条件。12³ 列为粗格相对误差和复制分割 IoU。24³ 列是实际细格上的同一对量。内与外分别为 χ≥.30 区的细格相对误差和真空气区的绝对 RMS。体积为估计与真实前景体素数的比值。H1 是两个隐藏接收口，H2 是 4.60 GHz。入带、H1 与 H2 用各自实分量噪声标准差归一化，输出为每个实数的 RMS。','',
      '联判要求原材料两项与双盲波分别达到 .30、.70、9、12。严格列再要求主路径不超过 80 秒、母法耗时至少是它的三倍、核腔不退。只对原组核算严格列。M40 是 M 较早的同程读出。R_ 为新组第一次稀疏乘运行。判定使用未舍入数值。','']
    def table(header,rows):
        out.extend(['|'+header+'|','|'+'---|'*(1+header.count('|'))])
        for rec in rows:out.append('|'+'|'.join(map(str,rec))+'|')
        out.append('')
    def num(r,k,f='.3f'):return format(float(r[k]),f) if r.get(k) not in ('',None) else '—'
    def verdict(r,k):
        if r.get(k) in ('',None):return '—'
        return '过' if r[k] in ('1','True') else '未过'
    for g,items in GROUPS.items():
        out+=['## '+('原六件与长预算母法' if g=='old' else '新六件与一次局部替换'),'']
        for i,(n,title) in enumerate(items):
            out+=['### '+title+'　'+n,'']
            if g=='seam' or i in (1,2):
                out+=[' · '.join(f'[{db} dB 三切面与三维体](figures/{n}_{db}.png)' for db in [70,80]),'']
            rows=select(scores,group=g,target=n)
            assert len(rows)==(14 if g=='old' else 12)
            table('dB|方法|秒|12³ 误差|IoU|24³ 误差|IoU|内|外|体积比|入带|H1|H2|联判|严格',
                  [[r['snr'],r['arm'],num(r,'charged_s','.2f')]+[num(r,k) for k in 'rel_l2 iou_30 native_l2 native_iou interior_l2_24 background_rms_24 native_volume'.split()]+
                   [num(r,k,'.2f') for k in 'fit_sigma h1_sigma h2_sigma'.split()]+[verdict(r,'joint4'),verdict(r,'strict')] for r in rows])
            if g=='seam':
                table('dB|方法|局部格数|主态均值|替代态|恢复均值|局部 MAE|ρ|距主态|距替代态|更近主态',
                  [[r['snr'],r['arm'],r['feature_n']]+[num(r,k) for k in 'main_mean alt_mean feature_mean feature_mae coefficient distance_main distance_alt'.split()]+[verdict(r,'closer')] for r in rows])
            elif i==1:
                table('dB|方法|真核均值|预测核均值|核均值绝差|核 IoU|复制后核 IoU',
                  [[r['snr'],r['arm']]+[num(r,k) for k in 'core_truth core_mean core_error core_iou projected_core_iou'.split()] for r in rows])
            elif i in (2,5):
                table('dB|方法|参照占比|预测占比|占比绝差|复制后绝差|纯空气误填格数|纯空气误填率',
                  [[r['snr'],r['arm']]+[num(r,k) for k in 'void_truth void_fill void_excess projected_void_excess'.split()]+[r['air_fill'] or '—',num(r,'air_rate')] for r in rows])
            if g=='old':
                rows=select(mem,group=g,target=n)
                table('dB|M 秒|A 秒|主路径比|冷进程比|摊销 100 件|摊销 1000 件|摊销后三倍最少件数',
                  [[r['snr']]+[num(r,k,'.2f') for k in 'M_s charged_s same_ratio cold_ratio amortized_ratio_100 amortized_ratio_1000'.split()]+[r['count_to_3x'] or '无有限解'] for r in rows])
    out+=['## 不用标签的单格替代体','',
          '位置从 0 起，依次为 x、y、z。删点与补偿由 A 终态和名义装置决定。原值是真值，预测是被删除的数。D 是两候选的带内合并距离。Δℓ 为删点体相对预测体的带噪入带对数似然差。H1、H2 另按两个候选的合并距离给出。两者过波表示预测体和替代体各自都通过双波门槛。','']
    table('目标|dB|位置|原值|预测|删后 D|补偿 D|复核 D|Δℓ|H1 距离|H2 距离|两者过波|决策秒|全费秒',
        [[r['target'],r['snr'],r.get('site') or '—']+[num(r,k) for k in 'actual removed initial_D distance independent_D fit_llr h1_D h2_D'.split()]+
          [verdict(r,'pair_under_wave_limits'),num(r,'charged_s','.2f'),num(r,'total_s','.2f')] for r in probe])
    out+=['## εᵣ = 9 的五件越界压力测试','',
          '沿用粗格峰值 ≥ 5.49 或入带超过 2.5σ 的判据。波通过与越界告警可能同时出现。','']
    table('序号|类型|真峰|粗峰|细峰|粗误差|细误差|细 IoU|入带|H1|H2|波通过|告警',
        [[r['idx'],r['family']]+[num(r,k) for k in 'gt peak peak24 l2 fine iou fit_sigma h1 h2'.split()]+
         [verdict(r,'waves'),'是' if r['alert']=='1' else '否'] for r in records('pressure')])
    (D/'TABLES_ZH.md').write_text('\n'.join(out).rstrip()+'\n')
if __name__=='__main__':main()
