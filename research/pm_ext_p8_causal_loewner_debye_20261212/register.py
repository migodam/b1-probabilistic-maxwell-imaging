"""Append this study without replacing existing handbook pages or records."""
import argparse,csv,io
from pathlib import Path
from html import escape
import markdown

HERE=Path(__file__).resolve().parent
FOLDER=HERE.name
TAG='pm-ext-p8-causal-20261212'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
LINK=REPO+'/releases/tag/'+TAG
MARK='<!-- PM_P8_CAUSAL_20261212 -->'
PROJECT='research/'+FOLDER
CAL='pm_p8_rational_20261212'
MAT='pm_p8_debye_20261212'
OBS=[l.split('|')[1:3] for l in (HERE/'A_FREEZE_ZH.md').read_text().splitlines() if l.startswith('|b11_')]
assert len(OBS)==12
def add_csv(path,rows,column=0):
    with path.open(newline='') as f:
        old=list(csv.reader(f))
    seen={row[column] for row in old if len(row)>column}
    stream=io.StringIO()
    writer=csv.writer(stream,lineterminator='\n')
    for row in rows:
        assert len(row)==len(old[0])
        if row[column] not in seen:
            writer.writerow(row)
            seen.add(row[column])
    if stream.tell():
        with path.open('a',newline='') as f:f.write(stream.getvalue())
def add(p,content,where=None):
    if not p.exists():return
    old=p.read_text()
    if MARK in old:return
    if not where:
        with p.open('a') as f:f.write('\n\n'+MARK+'\n'+content+'\n')
    else:
        if where not in old:raise RuntimeError(f'No insertion point in {p}')
        p.write_text(old.replace(where,MARK+content+where,1))
def main(root):
    h=root/'research/experiment_handbook'
    title='宽带正实校准与三维 Debye 反演'
    links=f'[中文报告](../{FOLDER}/index.html) · [三场切片](../{FOLDER}/viewer.html) · [复算](../{FOLDER}/handoff.html)'
    cohort=[
       (CAL,'Zheng Huijie 项目原实验 4 与 2026-12-11 审计 B，P8 配对复用','2p/4p 分布线电路仿真',
        '12 件已曝光负载，同件重复不增样本','0.5–4.0 GHz，141 点，0.5 pF 三臂，匹配板，1×',
        'P8 Release 含原始波和重复观测','legal_raw_wave，板模型，五锚，三臂','同波 local/band/正实 VF–GLS，格间解析检查',
        PROJECT,PROJECT,'A_FREEZE_ZH.md','a_score.py，外载 X1–X3 和 q 面',LINK),
       (MAT,'Inv_SLAM，P8 2026-12-12 解析体模及独立细网合成，组织量级参考 UWCEM',
        '三维各向同性矢量 FFT-VIE','4 件独立合成体模，开放数据前封存每件三臂预测',
        '12³/24³，16 口 24 码 70 dB，4 训练频，两个未见探头及整段 4.6 GHz 留出，τ=13 ps',
        'P8 Release 含 legal、vault 和两轮封存','design、coded_70、coded_sigma_70','多频常复、独立逐频、Debye 三场对照',
        PROJECT,PROJECT,'B_ACQUIRE_ZH.md','b_seal.py 后 b_score.py，H1/H2/H12',LINK)]
    add_csv(h/'COHORTS.csv',cohort)
    views=[]
    for key,parent in OBS:
        path='../../.artifacts/port_maxwell_full_audit_remediation_20261211/b_regime3/cases/'
        obj=key.split('__')[0]
        if '_dut' in key:obj=obj.replace('b11','pmhw09')
        views.append((CAL,obj,key,'matched-1x',path+key+'/raw.npz','复用 '+parent+'，仅读 legal_raw_wave'))
        if '_dut' in key:
            name=key.split('__')[0]+'__fresh_noise_1x'
            views.append((CAL,obj,name,'repeat-3','../../.artifacts/'+FOLDER+'/repeat/legal/'+name+'.npz',
                          '已曝光重复，另见 pmr3c09 与 p4c_freq 及 repeat_sources.csv'))
    for c in ['d1','d2','d3','d4']:
        for view,part,note in [('coded','legal','主训练，四频上三角'),('h1','vault','隐藏开路接收'),('h2','vault','隐藏 4.6 GHz 复波')]:
            views.append((MAT,c,f'{MAT}_{c}_70_{view}',view+'-70dB','../../.artifacts/'+FOLDER+'/b/'+part+'/'+c+'.npz',note+'，键 '+view+'_70'))
    add_csv(h/'OBSERVATIONS.csv',views,2)
    ops=[]
    for key,entry,scope,account,name in [
        ('p8_positive_real_vf','a_run.fit, a_vf.repair','GLS 切线加权 VF、Hamiltonian 穿越、正实强制及残差扩阶','局部共享、全部候选、失败与复核分账','a_vf.py'),
        ('p8_debye_maxwell','Fixture.evaluate, debye, b_fit.stage','三场 Debye 复对比度、互易切线、16 口开关原波','所有频点试探、缓存、开放接收及带外重解','b_model.py')]:
        file=PROJECT+'/'+name
        ops.append((key+'_20261212',entry,'Apple M4 CPU',scope,account,file,file))
    add_csv(h/'OPERATORS.csv',ops)
    for src,dest,label,content in [
        ('README.md','index.html',title,f'查 {CAL} 和 {MAT}。12 件原波及三次额外噪声，四件细网色散体模，双留出计分。'),
        ('OPERATORS_ZH.md','operators.html','正实共享极点和 Debye 装载切线','查 p8_positive_real_vf_20261212 和 p8_debye_maxwell_20261212。同频同材料复用开路场，实频变化时重解。'),
        ('BASELINES_AND_ERRATA_ZH.md','errata.html','v8 第 8 页尖峰的负载归属','按原数组，256.422%→2.282% 是四端口双通带。逐频未通过的是两端口陷波 6.638%。原扩展六件含两件非共振。正实 VF 的 12/12 来自解封前追加的扩阶规则，初始限 8 阶只过 11/12。')]:
        text=f'## {label}\n\n{content} {links}'
        add(h/src,text)
        add(h/dest,markdown.markdown(text),'</main>')
    html=''
    for code,head,body in [(CAL,cohort[0][3],cohort[0][4]),(MAT,cohort[1][3],cohort[1][4])]+[(r[0],r[1],r[3]) for r in ops]:
        html+=f'<article data-entry><h3><code>{code}</code> · {escape(head)}</h3><p>{escape(body)}</p><a href="../{FOLDER}/">研究与数据</a></article>'
    add(h/'catalog.html',html,'<script>const rows=')
    card=f'<section class="card"><h2>{title}</h2><p>三臂 VF 跨频降噪、未被采样的尖峰与三维色散体模的双留出预测。</p><a href="{FOLDER}/">配对结果</a> · <a href="{FOLDER}/viewer.html">三场剖面</a> · <a href="{FOLDER}/handoff.html">复算</a></section>'
    add(root/'research/index.html',card,'<!-- PM_P4_TOTAL_COVARIANCE_20261212 -->')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    main(p.parse_args().root)

