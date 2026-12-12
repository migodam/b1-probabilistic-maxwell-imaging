"""Readable individual records and matched analysis. Offline only."""
from evaluate import *
from gallery import GROUPS
def main():
    verify()
    scores=records('scores')
    mem=records('runtime')
    out=['# 逐件数值与过线条件','',
      '[主报告](REPORT_ZH.md) · [切面、体积与逐码复波](gallery.html) · [三轴比较](frontier.html) · [完整分数](evidence/scores.csv) · [时间](evidence/runtime.csv) · [块内分解](evidence/components.csv)','',
      '每个材料的 70 与 80 dB 是配对条件。12³ 列为粗格相对误差和复制分割 IoU。24³ 列是实际细格上的同一对量。内与外分别为 χ≥.30 区的细格相对误差和真空气区的绝对 RMS。体积为估计与真实前景体素数的比值。H1 是两个隐藏接收口，H2 是 4.60 GHz。入带、H1 与 H2 用各自实分量噪声标准差归一化，输出为每个实数的 RMS。','',
      '联判要求原材料两项与双盲波分别达到 .30、.70、9、12。严格列再要求主路径不超过 80 秒、母法耗时至少是它的三倍、核腔不退。只对原组核算严格列。M40 是 M 较早的同程读出。双钟在严格列之上还要求进程启动到写完都满足时间条件。A 用分阶分辨率，X 只给块平均分辨率，V 重演第六轮主法，C 关闭学习。判定使用未舍入数值。','']
    def table(header,rows):
        out.extend(['|'+header+'|','|'+'---|'*(1+header.count('|'))])
        for rec in rows:out.append('|'+'|'.join(map(str,rec))+'|')
        out.append('')
    def num(r,k,f='.3f'):return format(float(r[k]),f) if r.get(k) not in ('',None) else '—'
    def verdict(r,k):
        if r.get(k) in ('',None):return '—'
        return '过' if r[k] in ('1','True') else '未过'
    for g,items in GROUPS.items():
        out+=['## '+('原六件与长预算母法' if g=='old' else '独立三件异形空腔、三件高核'),'']
        for i,(n,title) in enumerate(items):
            out+=['### '+title+'　'+n,'']
            if g=='moment' or i in (1,2):
                out+=[' · '.join(f'[{db} dB 三切面与三维体](figures/{n}_{db}.png)' for db in [70,80]),'']
            rows=select(scores,group=g,target=n)
            assert len(rows)==(16 if g=='old' else 8)
            table('dB|方法|秒|12³ 误差|IoU|24³ 误差|IoU|内|外|体积比|入带|H1|H2|联判|严格|双钟',
                  [[r['snr'],r['arm'],num(r,'charged_s','.2f')]+[num(r,k) for k in 'rel_l2 iou_30 native_l2 native_iou interior_l2_24 background_rms_24 native_volume'.split()]+
                   [num(r,k,'.2f') for k in 'fit_sigma h1_sigma h2_sigma'.split()]+[verdict(r,'joint4'),verdict(r,'strict'),verdict(r,'strict_both')] for r in rows])
            if g=='moment':
                table('dB|方法|局部格数|局部真值|局部预测|局部 MAE|纯空气误填率|核 IoU*',
                  [[r['snr'],r['arm'],r['feature_n']]+[num(r,k) for k in 'main_mean feature_mean feature_mae air_rate symmetric_core_iou'.split()] for r in rows])
            elif i==1:
                table('dB|方法|真核均值|预测核均值|核均值绝差|核 IoU|复制后核 IoU|核 IoU*',
                  [[r['snr'],r['arm']]+[num(r,k) for k in 'core_truth core_mean core_error core_iou projected_core_iou symmetric_core_iou'.split()] for r in rows])
            elif i in (2,5):
                table('dB|方法|参照占比|预测占比|占比绝差|复制后绝差|纯空气误填格数|纯空气误填率',
                  [[r['snr'],r['arm']]+[num(r,k) for k in 'void_truth void_fill void_excess projected_void_excess'.split()]+[r['air_fill'] or '—',num(r,'air_rate')] for r in rows])
            if g=='old':
                rows=select(mem,group=g,target=n)
                table('dB|M 秒|A 秒|主路径比|冷进程比|摊销 100 件|摊销 1000 件|摊销后三倍最少件数',
                  [[r['snr']]+[num(r,k,'.2f') for k in 'M_s charged_s same_ratio cold_ratio amortized_ratio_100 amortized_ratio_1000'.split()]+[r['count_to_3x'] or '无有限解'] for r in rows])
    out+=['原偏心核沿用母法区域 χ 真值 >3.9，核分割估计 ≥2.95。核 IoU* 将双方阈值统一到 ≥3.90。新组的局部均值和 MAE 分别限定在纯腔内空气或内部高核体积分数 ≥0.5 的格子。','',
        '## 超范围压力与告警','','εᵣ=9。入带误差超过 2.5σ，或 12³ 材料峰值至少 5.49 时提醒。提醒不改变结果。','']
    table('材料|形态|12³ 峰|24³ 峰|入带|H1|H2|告警|两波',
        [[r['target'],r['family']]+[num(r,k) for k in 'peak peak24 fit_sigma h1 h2'.split()]+[verdict(r,'alert'),verdict(r,'waves')] for r in records('pressure')])
    out+=['## 计算方向与独立验证','','两档先平均。A 减参考的材料、H1、H2 差为负向好，IoU 为正向好。四项同胜按两档均值逐件计数。双档全胜逐档核对四项，允许 IoU 持平。波形两档过线要求每档 H1 与 H2 都过。','']
    table('材料组|参考|Δ 24³ 误差|Δ IoU|Δ H1|Δ H2|四项同胜|双档全胜|波形两档过线 A / 参考|净收益',
        [[r['group'],r['ref']]+[num(r,k,'.5f') for k in 'diff_native_l2 diff_native_iou diff_h1_sigma diff_h2_sigma'.split()]+
        [r['beat_fine_all'],r['both_all'],r['both_db']+' / '+r['ref_both_db'],verdict(r,'net')] for r in records('effects')])
    (D/'TABLES_ZH.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':main()
