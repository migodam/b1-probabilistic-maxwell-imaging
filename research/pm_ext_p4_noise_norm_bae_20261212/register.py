"""Append only this study's registrations, with specimen IDs held constant across conditions."""
from pathlib import Path
import argparse,csv,json,os,io
HERE=Path(__file__).resolve().parent
STUDY=HERE.name
R='research/'+STUDY
SRC='.artifacts/'+STUDY
RELEASE='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p4-noise-norm-20261212'
LABEL='<!-- PM_P4_TOTAL_COVARIANCE_20261212 -->'
def read(p):return list(csv.DictReader(p.open()))
def add_csv(p,rows,key=0):
    with p.open(newline='') as f:
        existing=list(csv.reader(f))
    seen={r[key] for r in existing if len(r)>key}
    width=len(existing[0]); block=io.StringIO()
    out=csv.writer(block,lineterminator='\n')
    for row in rows:
        assert len(row)==width, (p,width,row)
        if row[key] not in seen:
            out.writerow(row);seen.add(row[key])
    if block.tell():
        with p.open('a',newline='') as f:f.write(block.getvalue())
def append(p,title,body):
    if LABEL not in p.read_text():
        with p.open('a') as h:h.write(f'\n\n{LABEL}\n## {title}\n\n{body}\n')
def inputs():
    records=[]
    for n in (16,12):
        for i in range(12):
            for k,ghz in enumerate((2.4,3.0,3.6,4.2)):
                records.append(('p4prior12','p4_superellipsoid_%02d'%i,
                    f'p4prior12_{i:02d}_n{n}_band{k}','offline-only',
                    f'prior/grid{n}_band{k}.npz',f'样本行 i={i}，{ghz} GHz，细粗网配对，训练专用'))
    for d in read(HERE/'results/a_observations.csv'):
        if d['view'] in ('ideal','coded'):
            name=f"n{d['grid']}_{d['target']}_{d['view']}"
            records.append(('p4a_70',d['target'],d['observation_id']+'__p4','pilot-gls',
                          'a/'+name+'_state.npz',f"{d['observation_id']} 的合法先导。H1/H2 分开评分"))
    for d in read(HERE/'b/b_objects.csv'):
        if d['budget']!='work45' or d['arm']!='v8':continue
        c=d['case']
        records.append(('p4b_75',d['object_id'],d['parent_observation_id']+'__p4_'+c,'16x-anchors',
                        'closed75_phasor/fit_packets/'+c+'.npz',f"按 objects 选 {d['object_id']}，20 码固定容差配对"))
    for d in read(HERE/'c_codes/observations.csv'):
        records.append(('p4c_codes',d['name'],d['observation_id']+f"__p4_{d['mode']}_{d['kind']}_{d['k']}",
            'anonymous','c_codes/legal/'+f"{int(d['index']):03d}.npz",'四频训练，24 个独立新码单独计分'))
    for d in read(HERE/'c_freq/results/paired.csv'):
        if d['mode']!='local' or d['method']!='GLS':continue
        records.append(('p4c_freq',d['source_id'],d['observation_id'],'freq-stress',
                     f"c_freq/in/{d['i']}.npz",d['condition']+' 在 SAMPLES 的位置，X1–X3 留出'))
    assert len(records)==96+24+12+84+42 and len(set(r[2] for r in records))==len(records)
    return records
def register(root):
    base=root/'research/experiment_handbook'
    cohorts=[]
    title='级联误差、网格近似与稳健保真项'
    for id,desc,pop,condition,legal,role,source,score in [
      ('p4prior12','独立先验全矢量端口波','12 件随机超椭球组合','两套粗细网、四频，逐材料留一','不提供测试波','离线估计误差矩','A_PRIOR_ZH.md','a_checks.py'),
      ('p4a_70','高分辨率旧体模配对','原 6 件，同物体两种网格和阵列','70 dB，四频，12³/24³ 与 16³/32³','本视图热噪材料先导、训练波、名义开关','封存后评两组留出和三维材料','A_FREEZE_ZH.md','a_score.py'),
      ('p4b_75','20 码闭腔重放','原 pmpc09_3d 六件','75 dB，背景平均 16 次，统一负时谐','每件本臂的五锚与目标原波','原 45 次与 12 秒截止','b/FREEZE_ZH.md','b/b_score.py'),
      ('p4c_codes','24 码故障重放','与 A 同六件','单触点卡死或 15° 跳相，0/1/2/4/8 码','匿名训练包、名义负载、空场','互易 S 和新码，非材料重建','c_codes/FREEZE_ZH.md','c_codes/score_codes.py'),
      ('p4c_freq','五锚两臂扫频','四件谐振和两件不等端口对照','141 频，C 臂 15° 跳变或整格错频','带噪五锚、B/C 与板','裸导纳与三种外载 X1–X3','c_freq/FREEZE_ZH.md','c_freq/score.py')]:
        cohorts.append((id,'Inv_SLAM，PM-P4，2026-12-12。先验独立抽样，测试为已曝光母本的配对衍生',desc,pop,condition,
            '同轮 Release',legal,role,'.artifacts/port_maxwell_full_audit_remediation_20261211' if id=='p4b_75' else SRC,
            R,R+'/'+source,R+'/'+score,RELEASE))
    add_csv(base/'COHORTS.csv',cohorts)
    add_csv(base/'OBSERVATIONS.csv',inputs(),2)
    ops=[]
    for key,entry,dev,work,fees,path in [
       ('p4_bae','Metric.whiten / Objective.eval','M4 MPS 或 CPU','实增广低秩细粗差、三态 RLC 切线和四频体素续算','离线先验、先导、续算及留出分账','a_metric.py'),
       ('p4_cuda','Field.forward','Colab T4 · complex128','五频体积积分方程独立端口重解，只输入终点材料','同步 GPU、独立 CPU 原方程复核、峰值显存分列','a_cuda.py'),
       ('p4_switch','gamma_jac / eta_factor','CPU','五锚及共享开关幅相传递','含前端、15+30 次与 12 秒前缀','b/b_fit.py'),
       ('p4_code_irls','lm / weights','CPU','复数点式和整码稳健反演','10+60 次上限及新码','c_codes/invert.py'),
       ('p4_frequency','Fit.local / Fit.band','CPU','复波分臂损失、相位和频格对齐','前端、局部、平滑和预测分账','c_freq/inverse.py')]:
        ops.append((key,entry,dev,work,fees,R+'/'+path,R+'/'+path))
    add_csv(base/'OPERATORS.csv',ops)
    links=f'[研究报告](../{STUDY}/index.html) · [推导](../{STUDY}/theory.html) · [交接](../{STUDY}/handoff.html)'
    append(base/'README.md',title,'查询 p4prior12、p4a_70、p4b_75、p4c_codes、p4c_freq。12 件独立先验用于训练，三组母对象各六件，码域沿用 A。'+links)
    append(base/'OPERATORS_ZH.md',title,'p4_bae、p4_switch、p4_code_irls、p4_frequency 分别处理网格误差、级联协方差、偶发错码和频移。p4_cuda 从终点材料以复双精度独立核验三维原方程和两组留出预测。'+links)
    append(base/'BASELINES_AND_ERRATA_ZH.md','V8 表 7 的两套网格误差与闭腔参考','70 dB 的 26.67σ／12.60σ 是 12³／24³ 的 24 个材料频点投影差中位数。16³／32³ 对应 18.34σ／8.84σ。闭腔 0.407／0.513 以 6³ 计分且权重已含标量模型误差。1.375° 来自已知上游的独立扫描。§3.2 的六件中有两件不等端口对照，256% 对应四口通带。'+links)
    index=root/'research/index.html'
    if index.exists():
        txt=index.read_text()
        if LABEL not in txt:
            marker='<!-- PM_HIGHRES_3D_20261211 -->'
            if marker not in txt:raise ValueError('missing parent index marker')
            card=f'{LABEL}<section class="card"><h2>{title}</h2><p>以独立粗细网样本估计波差，用原仪器数据分离标定、开关和异常频点的影响。</p><a href="{STUDY}/">配对结果</a> · <a href="{STUDY}/handoff.html">复算与数据</a></section>'
            index.write_text(txt.replace(marker,card+marker,1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    register(p.parse_args().root.resolve())
