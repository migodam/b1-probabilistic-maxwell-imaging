"""Add P3 to the current handbook and research index, idempotently."""
import csv,sys
from pathlib import Path
D=Path(__file__).resolve().parent
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
REL=REPO+'/releases/tag/pm-p3-manifold-20261212'
CODE='research/'+D.name
BASE='.artifacts/'+D.name
MARK='<!-- PM_P3_MANIFOLD_20261212 -->'
RF='pm_p3_rf_20261212'
GRID='pm_p3_joint_20261212'
SIGN='pm_p3_sign_20261212'
TITLE='低频材料预测能否识别高频隐藏端符号'
def append(p,rows,col):
    with p.open(newline='') as f: old=list(csv.reader(f))
    keys={r[col] for r in old if len(r)>col}
    with p.open('a',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        for r in rows:
            assert len(r)==len(old[0]),r
            if r[col] not in keys:
                writer.writerow(r);keys.add(r[col])
def register(root):
    h=root/'research/experiment_handbook'
    append(h/'COHORTS.csv',[
      (RF,'Inv_SLAM C2 同相位、64 口双标号、开关板孪生及 P3 故障重放','合成射频校准',
        '3 件 C2、15 阵列，2/4 口各 3 件名义板，均已曝光；重复噪声及频点配对',
        '5 或 6 个并联态和目标或串联读数，0.425–6 GHz 分族，依法表征或故意用旧表征','P3 复算包',
        'inputs/ 取标准与合成后的上三角波；噪声向量仅用于压力条件生成','固定倍率辛 GN、SDP、断桥与过期表征',
        BASE+'/calibration',CODE+'/calibration','FREEZE_ZH.md','*_truth.npz 只进 score_rf.py，见 invalid_readouts.csv',REL),
      (GRID,'P3 双块 VIE 机制试验','三维全波仿真','2 件双块，已知分区、同物体跨网格与相位配对',
        '3 GHz，4+12，18 码训练与 6 码留出，6³ 或 12³ 采集，五个替换标准','P3 复算包',
        'joint/legal/*.npz，含标准、训练波、两区基及名义负载','固定背景 GLS、交替和 Schur 试验',
        BASE+'/joint',CODE,'JOINT_FREEZE_ZH.md','joint/vault/ 与 joint.py evaluate，追加档已曝光',REL),
      (SIGN,'原 pm_highres3d_20261211 冻结复波的 P3 定向重放','三维仿真派生视图',
        '6 件已曝光体模。主组 70 dB 六件与 80 dB 空心体，网络诊断另含配对 65/80 dB',
        '16 口 4 主动，四频 24 码，12³/24³，完整继承父观察 ID','P3 复算包',
        '父 legal/、原外折岭、从低两频预测的高两频 S','符号诊断与跨频定向材料反演',
        BASE,CODE,'FREEZE_ZH.md','seal_imaging.py 后运行 score_imaging.py。原强两阶段和一步法封存复用',REL)],0)
    with (D/'calibration/OBSERVATIONS.csv').open(newline='') as f:obs=list(csv.reader(f))[1:]
    for j in range(2):
        for n in (6,12):
            for d in (0,1):
                key=f'J{j}_n{n}_d{d}'
                for sub,role in [('legal','train'),('vault','held')]:
                    obs.append([GRID,'J'+str(j),'pm3_'+key+'_'+role,role,sub+'/'+key+'.npz',f'格 {n}³，目标相移 {d}，J{j} 的相同标准和噪声方向'])
    for t in ('four_cubes','eccentric_core_shell','hollow_cube','two_cubes','crossed_bars','graded_shell'):
        for k in (65,70,80):
            key=f'{t}_{k}'
            obs.append([SIGN,t,'pm3_sign_'+key,'pilot','pilot/'+key+'.npz','pm_highres3d_20261211_'+key+'_coded。两频定向及 pilot_siegel 同条件'])
    append(h/'OBSERVATIONS.csv',obs,2)
    ops=[
        ('symplectic','initialize / gn / synchronize','固定倍率复辛回缩和桥图 SDP，对照加性图表','原波目标、LSMR、对偶证书与诊断另记','calibration/geometry.py'),
        ('siegel','fit_band / retract','复对称严格收缩上的正交架 LM 与 Möbius 回缩','原物理 S 坐标 Fisher，记录残差和真实评估次数','siegel.py'),
        ('sign','coupling / certificate','低两频物理材料预测两高频，4096 符号与对偶证书','另付低频重建、高频传播和签名变换','run_imaging.py'),
        ('joint','solve / evaluate','全图表加二维材料的交替与 Schur','同格跨格、漂移配对，真实代价回溯','joint.py')]
    append(h/'OPERATORS.csv',[(f'pm_p3_{a}_20261212',b,'M4 CPU',c,d,CODE+'/'+e,CODE+'/'+e) for a,b,c,d,e in ops],0)
    for page,line in [
      ('README.md',f'查 {RF}、{SIGN}、{GRID}。已曝光空心体只改高频一处方向并同步权重，材料 Rel-L2 从 0.900 降到 0.384。'),
      ('OPERATORS_ZH.md','pm_p3_symplectic_20261212 校准，pm_p3_siegel_20261212 拟合，pm_p3_sign_20261212 跨频检验，pm_p3_joint_20261212 联合更新。'),
      ('BASELINES_AND_ERRATA_ZH.md','P3 核实 V8 开关板 0.231% / 0.176% 是首件 Touchstone 跨三个外载，另三 DUT 重放为 0.237% / 0.188%。有限图表转成病态齐次矩阵会污染读出，保留 679 个直接复算和 C2 断图 SVD 的 99 个无效材料读出。SDP 对偶证书认证输入相关矩阵的最优解。')]:
        p=h/page
        if MARK not in p.read_text():
            with p.open('a') as f:f.write(f'\n{MARK}\n\n## {TITLE}\n\n{line} [主报告](../{D.name}/index.html) · [校准](../{D.name}/calibration/index.html) · [复现](../{D.name}/handoff.html)\n')
    index=root/'research/index.html'
    if index.exists() and MARK not in index.read_text():
        raw=index.read_text()
        pos=raw.index('<!-- PM_HIGHRES_3D_20261211 -->')
        card=f'{MARK}<section class="card"><h2>{TITLE}</h2><p>4.2 GHz 的隐藏端变号如何改变材料反演。复辛校准、断桥、对称圆盘与三维对照。</p><p><a href="{D.name}/">中文报告</a> · <a href="{D.name}/theory.html">定理</a> · <a href="{D.name}/atlas.html">三维切片</a> · <a href="{D.name}/handoff.html">复现</a></p></section>'
        index.write_text(raw[:pos]+card+raw[pos:])
if __name__=='__main__':register(Path(sys.argv[1]).resolve())
