"""Add the two cohorts, matched operators and current entry point. Preserve previous records."""
import os,csv,sys
from pathlib import Path
U=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(U))
from register import add
G='pm_p5v2_confirmation_20261212'
H='pm_p5v2_pec_detail_dev_20261212'
ROOT='research/'+U.name
SRC='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-subcells-20261212'
TAG='<!-- PM_P5V2_SUBCELL_20261212 -->'
def apply(root):
    b=root/'research/experiment_handbook'
    store='.artifacts/'+U.name
    add(b/'COHORTS.csv',[(G,'Inv_SLAM P5-v2 独立三维确认','三分量 VIE 仿真','6 个不同隐式几何，70/80 dB 同物体配对',
        '24³ 全波造波，4 频 × 24 码，H1 两隐藏口，H2 4.6 GHz','复算包',
        'confirmation/legal/confNN.npz 单档 coded 复波与对应实分量标准差，公共名义设计',
        '几何预注册后一次造波。训练和选择均禁止。首次封存评分后只作曝光组',store,ROOT,
        'confirmation/PROTOCOL_ZH.md','refinement/grade.py 先核对全体封存再评分',SRC),
        (H,'Inv_SLAM P5-v2 闭腔独立开发','PEC 模态场仿真','两组各 4 件余弦水平集，独立抽码与参数',
        '12³ 造波，20 码拟合，H1 新站、H2 新频 8 码','复算包',
        'cavity_refine/independent/ 的 y 和 gamma，真值和留出只供开发',
        '开发调参已暴露，不能纳入闭腔六件。两批器件扰动分布不同',store,ROOT,
        'cavity_refine/DEV_CONTRACT_ZH.md','cavity_refine/develop.py 与 develop2.py',SRC)])
    obs=[]
    with (U/'confirmation/observations.csv').open() as f:
        for r in csv.DictReader(f):
            obs.append([G,r['material'],r['observation'],'confirmation','confirmation/'+r['path'],
            f"{r['snr']} dB。配套独立 H1/H2 仅限封存后在 confirmation/vault/{r['material']}.npz 评分"])
            for held in ('h1','h2'):
                obs.append([G,r['material'],r['observation']+'_'+held,'sealed-holdout',
                    f"confirmation/vault/{r['material']}.npz#{held}_{r['snr']}",
                    '新接收探头，全部 768 项' if held=='h1' else '4.60 GHz，240 项上三角'])
    for split,base in [('dev',806052),('fresh',845052)]:
        for i in range(4):
            name=f'{split}_{i:02d}'
            obs.append([H,name,H+'_'+name+'_y','development',f'cavity_refine/independent/{name}.npz#y',f'材料种子 {base+i}，校准容差分布见开发合同'])
    add(b/'OBSERVATIONS.csv',obs,2)
    ops=[('subcell','load / op','CPU','48 个带符号置换下共享的三维保均值映射和精确分段稀疏切线','200 件材料训练与 25 件验证计时，独立任务另计加载及每个候选','cell/neural.py'),
         ('subcell_fine','Fine / advance','Colab CUDA','1,728 均值，24³ 全波，C、P、L、A 同预算与校准消融',
          '原始入带逐候选重解，每例多读出与独立进程另计','refinement/solver.py'),
         ('pec_detail','quadratic / guidance','Colab CPU','高 Q 闭腔细网 216 均值与守恒细节，INR 及插值引导',
          '两套共同均值，210 秒全额含装配及留出预测','cavity_refine/detail.py'),
         ('fresnel_strict','armwork / primary_wave','Colab CPU','两实物未配对先验与确定性平滑引导独立对照',
          '210 秒硬时钟含带外 TP 主读出，披露全部超时','fresnel_strict/solver.py')]
    add(b/'OPERATORS.csv',[(f'pm_p5v2_{k}_20261212',entry,device,desc,time,ROOT+'/'+p,ROOT+'/'+p) for k,entry,device,desc,time,p in ops])
    for file,text in [('README.md',f'预注册确认组 {G} 六件与已曝光六件分开。闭腔开发组 {H} 仅用于先验和均值更新选择。'),
         ('OPERATORS_ZH.md','在 1,728 个粗格变量上使用守恒映射和 24³ 原波物理切线，单列去除学习残差的同结构对照。高 Q 闭腔用均值约束的细格对偶求解。'),
         ('BASELINES_AND_ERRATA_ZH.md','高 Q 闭腔的边缘化均值更新在四件上一次也未受理。只比较该共同均值会高估细化收益。另对照直接物理均值及其上完全匹配的三臂细化。Fresnel 210 秒内完成拟合与 210 秒内包含带外读出为两份时钟，分开报告。')]:
        path=b/file
        if TAG not in path.read_text():
            with path.open('a') as f:f.write(f'\n{TAG}\n\n## 子体素学习和独立确认\n\n{text} [结果](../{U.name}/refinement/index.html) · [复算](../{U.name}/refinement/handoff.html)\n')
    index=root/'research/index.html'
    if index.exists() and TAG not in index.read_text():
        s=index.read_text()
        pos=s.index('<!-- PM_P5V2_CROSS_GRID_20261212 -->')
        index.write_text(s[:pos]+TAG+f'<section class="card"><h2>子体素学习与盲波确认</h2><p>六件新几何与原组六件分开检验。比较材料和复波，并复演实物与高 Q 闭腔的强对照。</p><p><a href="{U.name}/refinement/">中文报告</a> · <a href="{U.name}/refinement/atlas.html">三维切面和复波</a> · <a href="{U.name}/refinement/handoff.html">复算</a></p></section>'+s[pos:])
if __name__=='__main__':apply(Path(sys.argv[1]).resolve())
