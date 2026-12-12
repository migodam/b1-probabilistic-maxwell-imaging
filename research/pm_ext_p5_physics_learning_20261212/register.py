"""Append the P5 records to the existing study handbook, respecting other studies."""
import argparse,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
STUDY=HERE.name
LOC='research/'+STUDY
PUB='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-physics-learning-20261212'
G='pm_p5_random3d_20261212'
R='pm_p5_feed_20261212'
MARK='<!-- PM_P5_PHYSICS_20261212 -->'
TITLE='三维物理展开、校准不变性与零样本去噪'
def append(file,rows,col):
    old=list(csv.reader(file.open()))
    ids={r[col] for r in old if len(r)>col}
    with file.open('a',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        for r in rows:
            assert len(r)==len(old[0])
            if r[col] not in ids:
                w.writerow(r)
                ids.add(r[col])
def register(root):
    book=root/'research/experiment_handbook'
    append(book/'COHORTS.csv',[
      (G,'P5 独立随机生成旋转椭球并集','三维矢量仿真','32 件训练、8 件诊断','12³ 同网格，四频 24 码，理想馈路，每件一档 70 或 80 dB',
       'P5 复算包','training/000.npz 至 039.npz 的 y、sigma，带标签训练只取前 32 件','逐层材料回归，后八件只作独立诊断',
       '.artifacts/'+STUDY,LOC,'FREEZE_ZH.md','train.py；权重和训练回执均在 evidence',PUB),
      (R,'复用 pm_highres3d_20261211 六件的带噪成像波，P5 生成弯缆和逐码标准','受控前端重放','六件已曝光，所有前端和 SNR 都在同一物体内配对',
       '差分 5+1，四频、24 码，每码 4×4 互易矩阵，−20 dB 耦合块','P5 复算包',
       'rf/reference_plane.npz，裸接、去嵌、漂移、额外标准和接收噪声','共同馈路抵消与跨次误差，不增加独立材料数',
       '.artifacts/'+STUDY,LOC,'RF_ZH.md','原材料与 H1/H2 沿用高分辨率评分包，封存后 evaluate.py',PUB)],0)
    obs=[]
    for i in range(40):
        label='train' if i<32 else 'diagnosis'
        key=f'p5_ell_{51212000+i}'
        obs.append((G,key,key+'_'+label,label,f'training/{i:03d}.npz#y',f'理想馈路 {70+10*(i%2)} dB，seed={51212000+i}'))
    for row in csv.DictReader((HERE/'evidence/inputs.csv').open()):
        if not row['observation_id'].endswith('_coded'): continue
        for branch in ('raw','cal','standard_noise','target_noise','both_noise','drift'):
            key=row['object_id']+'_'+row['observation_id'].split('_')[-2]+'_'+branch
            obs.append((R,row['object_id'],'p5rf_'+key,branch,'rf/reference_plane.npz#'+key,row['observation_id']+' 配对'))
    append(book/'OBSERVATIONS.csv',obs,2)
    opr=[]
    for id,entry,load,cost,code in [
       ('rf','fit_chart / recover','五背景标准识别四口分式图表，差分去嵌与失配重放','仿真、标准辨识、解码单列，硬件时间未知','rf.py'),
       ('unroll','gn / denoise / learned','三维六步开路矢量 Schur、立方对称材料近端、配对 B 和 C','独立造波与训练、推理、精修和留出复波分列','common.py'),
       ('fresnel','Frequency.audit / fit','Fresnel 24³ 自由空间并矢 VIE、512 个动态非零格，13 频 PP 审核','每臂 210 秒，实际超时与新频读出另记','fresnel/run.py'),
       ('closed','fit_one','六面 PEC 闭腔物理步，20 码及 3.36 GHz 留出','同一先验零样本迁移，逐端点墙钟、CPU 和新站复波','cavity/solve.py')]:
        opr.append(('pm_p5_'+id+'_20261212',entry,'Apple M4 / CPU',load,cost,LOC+'/'+code,LOC+'/'+code))
    opr.append(('pm_p5_cloud_readout_20261212','CUDAFixture / main','Colab T4 + L4 / CUDA','已封存三臂材料延拓至 24³，独立重算 H1/H2','云端复双精度原方程审核与回退分列，不替代主表',LOC+'/accelerator/fine.py',LOC+'/accelerator/P5.ipynb'))
    opr.append(('pm_p5_cloud_closure_20261212','predict / report','Colab CPU','同一量化精度下的两条独立前端展开轨迹与 H1/H2 预测','云端双进程 CPU 和墙钟，不用于重选模型',LOC+'/accelerator/canonical.py',LOC+'/accelerator/P5.ipynb'))
    append(book/'OPERATORS.csv',opr,0)
    for path,body in [('README.md',f'查询 {G} 与 {R}。六件开域合成、另一组闭腔及两件实物逐件配对，训练与测试隔离。'),
                      ('OPERATORS_ZH.md','开路多右端切线接六步物理展开，实测按动态支撑解原 VIE。一般耦合链路的去嵌需要完整矩阵。')]:
        p=book/path
        if MARK not in p.read_text():
            with p.open('a') as f:
                f.write(f'\n{MARK}\n\n## {TITLE}\n\n{body} [主报告](../{STUDY}/index.html) · [复现](../{STUDY}/handoff.html)\n')
    index=root/'research/index.html'
    if index.is_file() and MARK not in index.read_text():
        txt=index.read_text()
        pos=txt.index('<!-- PM_HIGHRES_3D_20261211 -->')
        card=f'{MARK}<section class="card"><h2>{TITLE}</h2><p>六步展开与去噪对照，逐件查看三维材料、新端口、新频率和 Fresnel 跨极化结果。</p><p><a href="{STUDY}/">中文报告</a> · <a href="{STUDY}/atlas.html">三维切面</a> · <a href="{STUDY}/handoff.html">复现</a></p></section>'
        index.write_text(txt[:pos]+card+txt[pos:])
if __name__=='__main__':
    register(Path(__import__('sys').argv[1]).resolve())
