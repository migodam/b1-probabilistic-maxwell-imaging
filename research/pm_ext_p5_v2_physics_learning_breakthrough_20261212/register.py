"""Idempotent additions to the shared handbook, including 230 new independent observation IDs."""
from pathlib import Path
import sys,csv,json
U=Path(__file__).resolve().parent
LOC='research/'+U.name
GROUP='pm_p5v2_independent_24_20261212'
MARK='<!-- PM_P5V2_CROSS_GRID_20261212 -->'
LABEL='跨网端口学习与独立坐标场'
SRC='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-physics-learning-20261212'
def add(p,rows,k=0):
    with p.open() as f:old=list(csv.reader(f))
    keys={r[k] for r in old if len(r)>k}
    with p.open('a',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        for r in rows:
            assert len(r)==len(old[0])
            if r[k] not in keys:w.writerow(r);keys.add(r[k])
def register(root):
    b=root/'research/experiment_handbook'
    folder='.artifacts/'+U.name
    add(b/'COHORTS.csv',[(GROUP,'Inv_SLAM P5-v2 独立随机三维材料','三分量矢量 VIE 仿真',
             '200 训练、25 验证、5 超范围压力，各含五族独立几何','24³ Galerkin 造波，12³ 材料体平均，四频 24 码，理想馈路，一件一档',
             '本轮复现包','data/{train,val,ood}/NNNN.npz 中 y、sigma，公共设计沿用高分辨率基准',
             '仅 train 训练，val 开发，ood 压力。六件原题及两实物不参与训练或调参',
             folder,LOC,'data/DESIGN_ZH.md','dev_score.py 仅验证与压力。原观测走独立 offline.py',SRC)])
    obs=[]
    for kind,n,start in [('train',200,250612000),('val',25,250622000),('ood',5,250632000)]:
        for i in range(n):
            obj=f'p5v2_{start+i}'
            snr=70 if kind=='ood' else 70+10*(i%2)
            obs.append([GROUP,obj,obj+'_y',kind,f'data/{kind}/{i:04d}.npz#y',
                   f'独立四频 24³，seed={start+i}，{snr} dB'])
    add(b/'OBSERVATIONS.csv',obs,2)
    device=' / '.join(sorted({r['device'] for r in csv.DictReader((U/'evidence/jobs.csv').open())}))
    hw={'hybrid_mps':'M4 MPS','mps':'M4 MPS','cpu':'Colab CPU','cuda':'CUDA'}
    production=' / '.join(sorted({hw[r['device']] for r in csv.DictReader((U/'data/materials.csv').open())}))
    add(b/'OPERATORS.csv',[(f'pm_p5v2_{k}_20261212',entry,dev,description,time,LOC+'/'+script,LOC+'/'+script) for k,entry,dev,description,time,script in [
       ('generate','sample / generate',production,'独立多形态 24³ 介质与全波观测','逐物体时钟、逐频原方程与设备审计','data/generate.py'),
       ('unroll','solve / predict',device,'校准、四频反投影、立方对称多尺度网络、受约束主动集和全频原波验收','训练、在线近端、全波、探针复用与新频读出分账','inversion.py'),
       ('lift','conservative','CPU','12³ 到 24³ 体均值保守的子体素延拓与稀疏切线','细网验证和候选的成本均在复算中','lift.py'),
       ('inr','ImplicitPrior.prox','CPU','逐次独立拟合 3D 连续坐标 MLP','每个场的拟合费用计入对应 210 s 成像时限','implicit.py'),
       ('closed','fit_one','CPU','3 GHz 高 Q 腔体物理、边界与坐标场三臂','逐件盲测，额外站点与新频读出另记','cavity/engine.py'),
       ('fresnel','fit / predict','Colab CPU','实测双目标，低频 12³ 延续到 24³，同极化拟合','210 s 逐臂审计，封存后带外交叉极化评分','fresnel/pair.py')]])
    for page,desc in [('README.md',f'查询 {GROUP}。独立训练、验证和压力样本与已曝光的开域、闭腔和实物分开记账。'),
       ('OPERATORS_ZH.md','多尺度立方对称网络与原波审计，体均值守恒的子体素延拓。共享坐标网络在闭腔和暗室逐候选独立拟合。'),
       ('BASELINES_AND_ERRATA_ZH.md','粗格重复分割和子体素分割应分别评分。固定粗块数时，按每块真阳性体素数降序可得粗格 IoU 的可达上限。历史 CPU 与当前加速设备的时长比不能归因给网络。')]:
        p=b/page
        if MARK not in p.read_text():
            with p.open('a') as f:f.write(f'\n{MARK}\n\n## {LABEL}\n\n{desc} [报告](../{U.name}/index.html) · [复现](../{U.name}/handoff.html)\n')
    index=root/'research/index.html'
    if index.is_file() and MARK not in index.read_text():
        s=index.read_text()
        j=s.index('<!-- PM_P5_PHYSICS_20261212 -->')
        index.write_text(s[:j]+MARK+f'<section class="card"><h2>{LABEL}</h2><p>校准漂移、盲波与细小结构。训练与精修逐项计时，实测及闭腔独立对照。</p><p><a href="{U.name}/">中文报告</a> · <a href="{U.name}/theory.html">公式</a> · <a href="{U.name}/handoff.html">复现</a></p></section>'+s[j:])
if __name__=='__main__':register(Path(sys.argv[1]).resolve())
