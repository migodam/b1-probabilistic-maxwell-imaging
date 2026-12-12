"""Build detailed per-object tables from the verified aggregate metrics."""
import csv
from pathlib import Path
D=Path(__file__).resolve().parent/'evidence'
def load(stem):
    with (D/(stem+'.csv')).open() as f:return list(csv.DictReader(f))
def num(v,p=3):
    return '—' if v in ('',None) else f'{float(v):.{p}f}'
def pct(v):return '—' if v in ('',None) else f'{100*float(v):.2f}'
def sci(x):return f'{float(x):.2e}'
def include(out,head,rows,fields):
    out.append('| '+' | '.join(head)+' |')
    out.append('|:--|'+'--:|'*(len(head)-1))
    for r in rows:
        out.append('| '+' | '.join(str(f(r) if callable(f) else r[f]) for f in fields)+' |')
    out.append('')
def f(k,p=3):return lambda r:num(r[k],p)
def pc(k):return lambda r:pct(r[k])
def label(r):return ('H¹ ' if r['phase']=='h1' else '')+r['arm']
def tables():
    s=load('summary');fine=load('fine48');control=load('control');diag=load('spectrum')
    out=['# 两个独立实物的完整计分表','','[返回报告](../REPORT_ZH.md) · [完整汇总 CSV](summary.csv) · [逐频波误差](held_by_frequency.csv)',
         '', 'H¹ 表示追加梯度先验的单独配对批次。纯空气 FFT-air 使用原始傅里叶交替方程，FFT-CIE-I 具有材料和电流暖起点。Native 只有原始 LM 正则项，LM 与两对软消元臂共享稀疏先验。','']
    for name in ('TwoCubes','CubeSpheres'):
        rows=[r for r in s if r['target']==name]
        out.extend([f'## {name}','','### 复波相对二范数误差，单位为 %','',
          '同频 TP 取 13 个训练频率中从未拟合的另一极化。5.25 GHz 单独列。带外取 7.50、7.75、8.00 GHz。无校表示仅换相量，无串漏表示保留增益、去掉 PP 串漏，末列为主要判据。',''])
        include(out,['方法','训练 PP','同频 TP','5.25 PP','5.25 TP','带外 PP','带外 TP 无校','带外 TP 无串漏','带外 TP'],
                rows,[label,*map(pc,['fit','cross_only_rel','in_pp_rel','in_tp_rel','out_pp_rel','phasor_only_out_tp_rel','gain_only_out_tp_rel','out_tp_rel'])])
        out.extend(['### 标称几何评分','',
                   '对比度相对误差和 IoU 以小数表示。全格、纯内和背景列分别为相对介电常数在整个体积、纯目标单元与纯空气单元的均方根误差。二值支撑按 χ ≥ 0.5。峰值与非零数均从封存体读出。',''])
        include(out,['方法','对比度误差','IoU','全格','纯内','背景','χ 峰值','非零数','差分平方和'],rows,
                [label,f('real_contrast_relative_l2',4),f('iou_in_box',4),f('real_permittivity_rmse',4),
                 f('inside_pure_real_permittivity_rmse'),f('outside_pure_real_permittivity_rms_over_air',5),
                 f('peak',2),'nonzero',f('roughness',1)])
        out.extend(['### 同机计时、物理复核与停止','',
          '时间单位均为秒。总钟含算子准备、粗格、在线迭代及复核。选中时为最终候选完成合法审计的时刻。细格审计数包含初始审计，受理数只数更新。每种方法均可在门限前停下，超时后的候选不计。最大残差覆盖所有完成的训练审计。',''])
        include(out,['方法','总钟','选中时','粗格结束','细格审计','受理','LU / FFT','审计秒','最坏残差','停止'],rows,
                [label,f('wall',2),f('best_s',2),f('coarse_s',2),'completed_audits','accepted',
                 lambda r:r['n_lu']+' / '+r['n_fft'],f('completed_audit_s',2),lambda r:sci(r['train_max']),'stop'])
        out.extend(['### 冻结后的三个带外 TP 频率与细化','',
            '同一 24³ 材料逐轴复制成 48³。24、48 与单频误差均为 %。场变动以 24³ 的预测二范数归一。细读出耗时与训练分开。',''])
        include(out,['方法','24³','48³','7.50','7.75','8.00','场变动','48³ 秒','48³ 残差'],
                [r for r in fine if r['target']==name],[label,*map(pc,['rel24','rel48','7500','7750','8000','shift_over24']),
                                             f('wall48',2),lambda r:sci(r['residual48'])])
    out.extend(['## 物理求解器相同材料复算','',
            '同一首批 Port-Cayley 材料，每频 36 个接收右端。第二遍时间只用于热态比较，第一遍也公开。复波差相对全盒 FFT 预测归一。',''])
    include(out,['编号','MHz','遍次','非零数','压缩 LU 秒','全盒 FFT 秒','比值','复波差','LU 残差','FFT 残差'],control,
           ['target','f',lambda r:str(1+int(r['trial'])),'nonzero',f('LU_s',4),f('FFT_s',4),
           lambda r:num(float(r['FFT_s'])/float(r['LU_s']),1),lambda r:sci(r['rel']),lambda r:sci(r['LU_res']),lambda r:sci(r['FFT_res'])])
    out.extend(['## 7.25 GHz 单源掩码的端点谱','',
        '仅取首批两个端口方法的封存材料。每栏按开路 / 虚拟反馈排列。Born 和 CIE 在非零电流支撑上的谱与全域只差补零，DR 在压缩空间重建传播反射，不能当作全域波谱。',''])
    def pair(key):return lambda r:num(r['open_'+key],5)+' / '+num(r['loaded_'+key],5)
    include(out,['编号','方法','行数','非零数','ρ(Born)','ρ(CIE)','ρ(DR 支撑)','Im G 最低值'],diag,
                ['target','arm','rhs0','nonzero',pair('rho_Born'),pair('rho_CIE'),pair('rho_DR_support'),pair('Im_min')])
    out.extend(['## 计时和误差解释','',
     '停止码 no_decrease 表示连续三次候选未降低原物理正则目标，steps 表示达到 LM 步数上限，limit 和 wall_limit 都表示达到预算。辅助电流及真实预测轨迹见 [训练](training.csv) 与 [盲测](held_trajectory.csv)。',
     '', '首次和追加批的完整预测计时见 [汇总](summary.csv)。每臂直接耗时 readout_s 与组内共享准备 setup_shared_s 分列，后者分摊给 shared_n 个候选。'])
    (D/'tables_zh.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':tables()

