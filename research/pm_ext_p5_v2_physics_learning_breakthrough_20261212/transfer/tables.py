"""Readable individual records and matched analysis. Offline only."""
from evaluate import *
from gallery import GROUPS
def main():
    verify()
    if not (E7/'wave_change_summary.csv').exists():
        from wave_change import main as compare_directions
        compare_directions()
    if not (E7/'mass_limits.csv').exists():
        from representation import main as attainable
        attainable()
    if not (E7/'held_joint.csv').exists():
        from held_noise import main as noise_scale
        noise_scale()
    scores=records('scores')
    mem=records('runtime')
    out=['# 逐件数值与过线条件','',
      '[主报告](REPORT_ZH.md) · [切面、体积与逐码复波](gallery.html) · [三轴比较](frontier.html) · [完整分数](evidence/scores.csv) · [时间](evidence/runtime.csv) · [块内分解](evidence/components.csv)','',
      '每个材料的 70 与 80 dB 是配对条件。12³ 列为粗格相对误差和复制分割 IoU。24³ 列是实际细格上的同一对量。内与外分别为 χ≥.30 区的细格相对误差和真空气区的绝对 RMS。体积为估计与真实前景体素数的比值。H1 是两个隐藏接收口，H2 是 4.60 GHz。入带、H1 与 H2 用各自实分量噪声标准差归一化，输出为每个实数的 RMS。','',
      '联判要求原材料两项与双盲波分别达到 .30、.70、9、12。严格列再要求主路径不超过 80 秒、母法耗时至少是它的三倍、核腔不退。只对原组核算严格列。M40 是 M 较早的同程读出。双钟在严格列之上还要求进程启动到写完都满足时间条件。A 在训练时惩罚低三频校正后的第四频波误差，X 直接惩罚第四频，L 只拟合图像，V 重演第六轮主法，C 关闭学习。判定使用未舍入数值。','']
    def table(header,rows):
        out.extend(['|'+header+'|','|'+'---|'*(1+header.count('|'))])
        for rec in rows:out.append('|'+'|'.join(map(str,rec))+'|')
        out.append('')
    def num(r,k,f='.3f'):return format(float(r[k]),f) if r.get(k) not in ('',None) else '—'
    def verdict(r,k):
        if r.get(k) in ('',None):return '—'
        return '过' if r[k] in ('1','True') else '未过'
    for g,items in GROUPS.items():
        out+=['## '+('原六件与长预算母法' if g=='old' else '独立三件弯折空腔、三件复合高核'),'']
        for i,(n,title) in enumerate(items):
            out+=['### '+title+'　'+n,'']
            if g=='trans' or i in (1,2):
                out+=[' · '.join(f'[{db} dB 三切面与三维体](figures/{n}_{db}.png)' for db in [70,80]),'']
            rows=select(scores,group=g,target=n)
            assert len(rows)==(18 if g=='old' else 10)
            table('dB|方法|秒|12³ 误差|IoU|24³ 误差|IoU|内|外|体积比|入带|H1|H2|联判|严格|双钟',
                  [[r['snr'],r['arm'],num(r,'charged_s','.2f')]+[num(r,k) for k in 'rel_l2 iou_30 native_l2 native_iou interior_l2_24 background_rms_24 native_volume'.split()]+
                   [num(r,k,'.2f') for k in 'fit_sigma h1_sigma h2_sigma'.split()]+[verdict(r,'joint4'),verdict(r,'strict'),verdict(r,'strict_both')] for r in rows])
            if g=='trans':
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
    out+=['## 训练项、物理步和正式终点','','下表按物体等权平均。建议未经物理受理，以独立重解计。直接项和校正项各用同一个物体的 h 作基准，列出 log(1 + 比值)，不乘图像损失系数。建议双波按观测条件计数，分母 12。每种方法仍只有六件。','']
    table('组|方法|直接项|校正项|建议 L2|建议带内|建议第四频|建议 H1|建议 H2|建议双波|终点 L2|终点 H1|终点 H2',
         [[r['group'],r['arm']]+[num(r,k,'.4f') for k in 'direct_cost transfer_cost l2 fit band4 h1 h2'.split()]+[r['waves']]+
          [num(r,k,'.4f') for k in 'final_l2 final_h1 final_h2'.split()] for r in records('suggestion_means')])
    out+=['[各建议逐件变化](evidence/suggestion_effects.csv) · [删一件重算均值差与优劣翻转数](evidence/suggestion_contrasts.csv) · [波形差的逐件预测](evidence/wave_change_objects.csv)','',
          '### 同步数比较','','A 与第六轮 V 的差，等于相同两步的差、A 多做一步后的差和 V 重放差之和。每行先对材料内两档平均，再对六件平均。负值有利于 A，IoU 已取负。','']
    table('组|指标|物体数|共同两步 A−V|两步胜|A 第三步影响|增加一步改善数|V 重放差|正式 A−V',
         [[r['group'],r['metric'],r['n'],num(r,'matched','.6f'),r.get('matched_wins','—'),num(r,'extra','.6f'),
           r.get('extra_wins','—'),num(r,'replay','.2e'),num(r,'total','.6f')] for r in records('prefixes_summary')])
    out+=['### 谱内传递对方法间差别的预测','','n 件材料。把两档得到的 4.20 GHz 复波差堆叠。每行列出相对整向量误差和方向余弦的中位数，方向余弦取实内积。H 是直接预测，Q 是校正后预测，零预测的相对误差为 1。','']
    table('组|A 对|时点|n|H 误差|Q 误差|H 余弦|Q 余弦|Q 胜 H|Q 同胜 H 与零',
          [[r['group'],r['ref'],dict(suggestion='建议',two='第二步',final='正式')[r['stage']],r['n']]+
           [num(r,k,'.4f') for k in 'H_rel Q_rel H_cos Q_cos'.split()]+[r['Q_beats_H'],r['Q_beats_both']]
           for r in records('wave_change_summary')])
    out+=['## 固定 12³ 块平均以后还有多大余地','','本表用真值给出理想极限。最少细分块数指在其余粗块必须整块复制时，达到 IoU 0.70 至少要允许几块自由分割。左右端上限、下限分别锁定 A 自由精修前后每块总量。没有加入复波约束。每个界单独求解，不一定同时可取。[证明](THEORY_ZH.md)','']
    caps=records('block_limits');limits=records('mass_limits')
    arr=[]
    for cap in caps:
        n=cap['target']
        for db in (70,80):
            l=unique(limits,target=n,snr=db,stage='base_material')
            r=unique(limits,target=n,snr=db,stage='end_material')
            arr.append([n,db,num(cap,'coarse_cap','.5f'),cap['min_refined_blocks']]+
                   [num(a,k,'.4f') for a in (l,r) for k in ('l2_floor','actual_l2','iou_cap','actual_iou')])
    table('材料|dB|复制上限|最少细分|起点 L2 下限|实际|起点 IoU 上限|实际|终点 L2 下限|实际|终点 IoU 上限|实际',arr)
    (D/'TABLES_ZH.md').write_text('\n'.join(out).rstrip()+'\n')
if __name__=='__main__':main()
