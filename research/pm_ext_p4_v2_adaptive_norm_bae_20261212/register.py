"""Append only this study's registrations, with specimen IDs held constant across conditions."""
from pathlib import Path
import argparse,csv,json,os,io
HERE=Path(__file__).resolve().parent
STUDY=HERE.name
R='research/'+STUDY
SRC='.artifacts/'+STUDY
RELEASE='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p4-v2-adaptive-norm-bae-20261212'
LABEL='<!-- PM_P4_ADAPTIVE_V2_20261212 -->'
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
    names=['four_cubes','eccentric_core_shell','hollow_cube','two_cubes','crossed_bars','graded_shell']
    rows=[]
    for d in read(HERE/'results/parent_a.csv'):
        if d['view'] not in ('coded','ideal'):continue
        i=names.index(d['target'])
        rows.append(('p4v2_field',d['target'],d['observation_id']+'__p4v2_grid','70dB',
           f"legal/n{d['grid']}_{i}_{d['view']}.npz",d['observation_id']+' 的同波重放，H1/H2 见母观测清单'))
    for i in range(100,112):
        rows.append(('p4v2_thermal',f'p4_superellipsoid_{i}',f'p4v2_z{i}_18_nominal','thermal-only',
                     f'null_y/z{i}.npz','新样本，P4 种子加序号，匹配 18³ 生成与最终拟合'))
    for d in read(HERE/'codes/observations.csv'):
        rows.append(('p4v2_contact',d['target'],d['source']+'__p4v2_'+d['mode']+'_k'+d['k'],'anonymous',
                    f"codes/legal/{int(d['i']):03d}.npz",d['source']+'，四频共用故障前缀，与 A 为同六件'))
    for d in read(HERE/'b/b_observations.csv'):
        rows.append(('p4v2_delay',d['object_id'],d['observation_id'],'16x-anchors',
            f"b/legal/{int(d['token']):02d}.npz",d['parent_observation_id']+'，原 3 GHz 加 2.94 和 3.06，3.36 GHz 留出'))
    for d in read(HERE/'freq/results/views.csv'):
        rows.append(('p4v2_sweep',d['parent'],d['observation_id'],d['condition'],
                     'freq/inputs/c/'+d['id']+'.npz',d['source']+'，同次训练 A/B 在 freq/inputs/ab/'+d['front']+'.npz'))
    assert len(rows)==len(set(r[2] for r in rows))==210
    for d in read(HERE/'freq/results/views.csv'):
        if d['condition'].startswith('gauss'):
            k=int(d['object'])*4+int(d['repeat'])
            rows.append(('p4v2_sweep',d['parent'],d['observation_id']+'__phase_curve','phase-scan',
                         'phase_inputs/k'+str(k)+'.npz','limits.py 固定 11 级相跳，同包配对，无新对象，角度和位置见 results/limits.csv'))
    assert len(rows)==len(set(r[2] for r in rows))==258
    for i in range(200,206):
        for v in ('ideal','coded'):
            key=f'u{i}_{v}'
            rows.append(('p4v2_transfer',f'p4_superellipsoid_{i}','p4v2_fresh_'+key,'70dB',
                         'fresh/packets/'+key+'.npz','12³/24³ 追加机制独立验证，未作选择'))
    assert len(rows)==len(set(r[2] for r in rows))==270
    for i in range(300,306):
        t=f'p4_superellipsoid_{i}'
        rows.append(('p4v2_four',t,f'p4v2_four_c{i}','4-contact',f'four/observed/c{i}.npz',
                     '独立材料，复用同次底波，四个新错档，H1/H2 归正常端接，评分包'))
        for v in ('ideal','coded'):
            rows.append(('p4v2_four',t,f'p4v2_four_aux_u{i}_{v}','generation-only',
                      f'four/packets/u{i}_{v}.npz','仅为配对采集生成底波，未用作额外成像或统计样本'))
    assert len(rows)==len(set(r[2] for r in rows))==288
    return rows
def register(root):
    base=root/'research/experiment_handbook'
    groups=[]
    title='端口波中的子网格误差、共享相漂与错档识别'
    for k,desc,pop,contract,legal,role,ref,score in [
        ('field','三维材料和两项未见波','原高分辨率 6 件','两套生成网格各有理想和切换视图','当前训练波、码本、仪器几何','中间网格主检验，匹配网仅作对照','PLAN_IMAGES_ZH.md','score_images.py'),
        ('transfer','双网格细化新件验证','另 6 件超椭球组合','每件双阵列，旧六件之外','本次训练波和硬件规格','同追加次数继续与加密对照','FRESH_ZH.md','fresh_score.py'),
        ('four','四码故障下的定额计算','第三批 6 个独立超椭球组合','每件新四码观测，生成底波不另计分','本次故障训练波和硬件规格','固定 23³ 两表配对及改表触发','BUDGET_ZH.md','score_budget.py'),
        ('thermal','匹配白噪三维负对照','12 个新超椭球组合','18³ 生成及最终估计，报告 12³ 投影','原四频，准确端接','同先验无故障平方风险','NULL_ZH.md','controls.py'),
        ('contact','24 码自动端接替换','与 field 同 6 件','零至四个错码，另设精确开关控制','一份匿名训练包，名义状态表','未见码及三维材料 H1/H2','codes/FREEZE_ZH.md','score_images.py'),
        ('delay','闭腔单频及三频标定','pmpc09_3d 六件','75 dB，16 倍平均，逐档、共享、准确表征','匿名五标准、20 码、设计元件公差','6³ 及 12³ 材料、两组波','b/FREEZE_ZH.md','b/score.py'),
        ('sweep','三臂频移及随机跳相','P8 原 12 负载','每件四热噪、六故障，141 格','本条 C 与同次 A/B 的合法根、五锚和板','裸导纳及 X1 至 X3','freq/FREEZE_ZH.md','freq/score.py')]:
        groups.append(('p4v2_'+k,'Inv_SLAM，PM-P4-v2，2026-12-12。母本已公开，新包与评分独立隔离',
                desc,pop,contract,'项目 Release',legal,role,SRC,R,R+'/'+ref,R+'/'+score,RELEASE))
    add_csv(base/'COHORTS.csv',groups)
    add_csv(base/'OBSERVATIONS.csv',inputs(),2)
    ops=[]
    for k,entry,hw,model,account,p in [
        ('em','Maxwell.solve','Colab L4 / T4','16 路同时激励，3D Galerkin 与配点互易切线','原方程缺陷、场次数及预测分列','em.py'),
        ('grid','fit_one','Colab L4 / T4','保体积转移，保边盒约束，隐子格反演','原波 Armijo，7/9/18+8 上限','image_run.py'),
        ('resolve','run_pass','Colab L4 / T4','原始训练波偏差门，触发时体积元数量至少翻倍','上限八次四频评价，另计原网续算','refine.py'),
        ('path','integrate','Colab CPU','固定奇异方向的非线性路径积分','八节点，独立计闭合差','integrate.py'),
        ('mixed','engine.main','Colab CPU / GPU','按当前采集的结构证据，选择端接表、延迟或跳相错频修正','另列高斯控制、同先验与系统代价','engine.py'),
        ('delay','derive','Colab CPU','闭腔元件条件先验和实切线正交补','初值物理导数和 45 次目标调用分开','b/structured.py'),
        ('contact','scan','CPU','留一码网络的替换似然','两次扫描，保留复数先导费用','codes/detect.py'),
        ('sweep','evidence','Colab CPU','B 根条件创新，C 整臂对齐和逐点相跳','每对象四次正常与六种故障分别结算','freq/mechanism.py')]:
        ops.append(('p4v2_'+k,entry,hw,model,account,R+'/'+p,R+'/'+p))
    add_csv(base/'OPERATORS.csv',ops)
    links=f'[报告](../{STUDY}/index.html) · [推导](../{STUDY}/theory.html) · [交接](../{STUDY}/handoff.html)'
    append(base/'README.md',title,'查 p4v2_field、p4v2_contact、p4v2_delay、p4v2_sweep、p4v2_thermal、p4v2_transfer、p4v2_four。前两组同六件。旧材料、负载和新热噪控制分开计数。'+links)
    append(base/'OPERATORS_ZH.md',title,'p4v2_em 与 p4v2_grid 做全波细分与体积投影，p4v2_resolve 按噪声能量决定是否加密，p4v2_path 追踪留出预测改变。p4v2_mixed 从合法观测调用 p4v2_delay、p4v2_contact 和 p4v2_sweep。'+links)
    append(base/'BASELINES_AND_ERRATA_ZH.md','物理修正、错档识别和装置先验必须分开归因','P4 训练误差均值没有直接加到 H1/H2。旧材料直接换细网读出会破坏原来的误差抵消。闭腔的母重放为 0.5131，同入口本轮机器为 0.5142，静态名义电路已能显著降低此误差。精确端接和匹配网格负对照需分开。'+links)
    def put_page(file,marker,body):
        page=base/file
        if not page.exists():return
        html=page.read_text()
        if LABEL not in html:
            assert marker in html
            page.write_text(html.replace(marker,'\n'+LABEL+'\n'+body+'\n'+marker,1))
    nav=f'<a href="../{STUDY}/index.html">报告</a> · <a href="../{STUDY}/viewer.html">切片</a> · <a href="../{STUDY}/handoff.html">复算</a>'
    for filename,desc in [('index.html','七组观测 288 个 ID，含 12 个仅用于生成的底波。高分辨率和错档是同六件，独立控制与新件迁移验证另列。'),
        ('errata.html','全协方差不会直接校准未见探头。端接证据改善新码并不保证三维留出全胜，闭腔需报告仅用名义电路的对照。'),
        ('operators.html','查 p4v2_em、p4v2_grid、p4v2_resolve、p4v2_path、p4v2_mixed、p4v2_delay、p4v2_contact、p4v2_sweep。')]:
        put_page(filename,'</main>',f'<h2 id="pm-p4v2">{title}</h2><p>{desc}{nav}</p>')
    articles=[]
    for q in groups:
        articles.append(f'<article data-entry><h3><code>{q[0]}</code> · {q[3]}</h3><p>{q[1]} · {q[2]}</p><p>{q[4]}</p><p>在线输入　{q[6]}<br>实验用途　{q[7]}</p>{nav}</article>')
    for q in ops:
        articles.append(f'<article data-entry><h3><code>{q[0]}</code> · {q[2]}</h3><p><code>{q[1]}</code></p><p>{q[3]}。{q[4]}</p><a href="{RELEASE.replace("/releases/tag/","/blob/")}/{q[6]}">源程序</a></article>')
    put_page('catalog.html','<script>const rows=','\n'.join(articles))
    # Allow the supplemental cohort in an already initialized handbook.
    cat=base/'catalog.html'
    if cat.exists():
        html=cat.read_text()
        if LABEL in html and '<code>p4v2_four</code>' not in html:
            article=next(a for a in articles if '<code>p4v2_four</code>' in a)
            cat.write_text(html.replace(LABEL,LABEL+'\n'+article,1))
    for file,old,new in [('index.html','六组观测 270 个 ID。','七组观测 288 个 ID，含 12 个仅用于生成的底波。'),
                         ('README.md','p4v2_thermal、p4v2_transfer。','p4v2_thermal、p4v2_transfer、p4v2_four。'),
                         ('OPERATORS_ZH.md','p4v2_mixed 从法定观测','p4v2_mixed 从合法观测')]:
        f=base/file
        if f.exists() and LABEL in f.read_text() and old in f.read_text():
            f.write_text(f.read_text().replace(old,new,1))
    index=root/'research/index.html'
    if index.is_file():
        text=index.read_text()
        if LABEL not in text:
            anchor='<!-- PM_P4_TOTAL_COVARIANCE_20261212 -->'
            if anchor not in text:anchor='<!-- PM_HIGHRES_3D_20261211 -->'
            if anchor not in text:raise ValueError('research index did not contain the parent card')
            card=f'{LABEL}<section class="card"><h2>{title}</h2><p>同一组材料与未见波，检验双网格、开关表征及三臂扫频的自动故障修正。</p><a href="{STUDY}/">P4 第二轮</a> · <a href="{STUDY}/viewer.html">三维切片</a> · <a href="{STUDY}/handoff.html">数据与复现</a></section>'
            index.write_text(text.replace(anchor,card+anchor,1))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    register(p.parse_args().root.resolve())

