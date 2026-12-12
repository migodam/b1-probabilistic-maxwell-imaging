"""Append this study without replacing existing handbook pages or records."""
import argparse,csv,io
from pathlib import Path
from html import escape
import markdown

HERE=Path(__file__).resolve().parent
FOLDER=HERE.name
TAG='pm-ext-p8-v2-causal-20261212'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
LINK=REPO+'/releases/tag/'+TAG
MARK='<!-- PM_P8_V2_CAUSAL_20261212 -->'
PROJECT='research/'+FOLDER
CAL='p8v2_a_20261212'
MAT='p8v2_b_20261212'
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
    title='P8-v2　宽带极点辨别与三维组织色散'
    links=f'[中文报告](../{FOLDER}/index.html) · [交互剖面](../{FOLDER}/viewer.html) · [复算](../{FOLDER}/handoff.html)'
    cohort=[
        (CAL,'Zheng Huijie 项目原实验 4、审计 B、P4-C 和 P8，新 10+8 网表为 P8-v2 设计',
         '2p/4p 三臂分布线板仿真','12 件开发、10 件原盲、8 件追加。公开后均已曝光，176+8 份带噪输入',
         '141 频、0.5–4.0 GHz，三臂 0.5 pF 同板，1×，跳相、错频、离群、重复噪声',
         'P8-v2 Release 的 a/legal 和 a/vault','legal_raw_wave 与匹配板','局域、平滑、正实 VF，14,001 点、真极点与闭区间上界',
         PROJECT,PROJECT,'A_ACQUIRE_ZH.md','score_a.py，physical_modes.py，interval_a.py，另验 X 外载',LINK),
        (MAT,'Inv_SLAM，母 16 口基准及 P8，组织参数量级参考 UWCEM 和 Lazebnik 等',
         '三维矢量 FFT-VIE 与频变材料','四件已曝光结构加四件新多组织体模，每件有四个配对观测组',
         '16³/32³、16 口 24 码 70 dB，1.5–6.5 GHz 六频，探头及 7.2 GHz 留出',
         'P8-v2 Release 的 b/legal、vault、predictions、cone、long、projection 和 readout','design、coded_70、coded_sigma_70',
         '常复、逐频、单/双 Debye、联合 TV，另有谱先验和子格读出',PROJECT,PROJECT,
         'B_ACQUIRE_ZH.md','score_b.py 和 score_extra.py，H1/H2/H12 和三场分评。score_long.py、score_projection.py 补充',LINK)]
    add_csv(h/'COHORTS.csv',cohort)
    views=[]
    with (HERE/'evidence/a_observations.csv').open() as fp:
        for r in csv.DictReader(fp):
            obj=r['network'].split('__')[0]
            if obj.startswith('n'):obj='p8v2_'+obj
            if '_dut' in obj:obj=obj.replace('b11','pmhw09')
            path='../../.artifacts/'+FOLDER+'/a/legal/'+r['token']+'.npz'
            views.append((CAL,obj,r['id'],r['mode']+'-1x',path,r['source']+'，legal_raw_wave'))
    with (HERE/'evidence/a_fresh_ids.csv').open() as fp:
        for r in csv.DictReader(fp):
            path='../../.artifacts/'+FOLDER+'/a/fresh/legal/'+r['token']+'.npz'
            views.append((CAL,'p8v2_'+r['object'],r['id'],'fresh-1x',path,r['source']+'，追加扩阶独立迁移，legal_raw_wave'))
    for c in ('d1','d2','d3','d4','u1','u2','u3','u4'):
        for g,note in [('coded','训练上三角'),('h1','带内两个开路探头'),('h2','7.2 GHz 主动口上三角'),('h12','7.2 GHz 两个开路探头')]:
            part='legal' if g=='coded' else 'vault'
            views.append((MAT,c,f'p8v2_b_{c}_70_{g}',g+'-70dB','../../.artifacts/'+FOLDER+'/b/'+part+'/'+c+'.npz',note+'，键 '+g+'_70'))
    assert len({v[2] for v in views})==216
    add_csv(h/'OBSERVATIONS.csv',views,2)
    ops=[]
    for key,entry,device,scope,account,name in [
        ('p8v2_pruning','a_solve.solve, a_model.mode_metrics','CPU','模态 Hankel 强度、带宽筛选、正实重拟合与故障见证','同输入前端复用，分记扩阶、修正、失败与时间','a_solve.py'),
        ('p8v2_chord','physical_modes.port_modes, interval_a.chords','CPU','电路真实极点与连续带误差上界','离线分析，网表和估计分别计弦误差','interval_a.py'),
        ('p8v2_joint_tv','b_fit.stage, b_cone.reconstruct','Apple M4 MPS + CPU','三维多频色散联合 TV、有界 GN、未知组织谱','104 频点机会，开路复用和 CPU 原残差审计，d1/d2 追加 78 次','b_fit.py'),
        ('p8v2_ambiguity','two_point.construct, two_point.score','CPU','弱色散两点全波最小误判率，d4 已知几何诊断','42 次 32³ 多右端，独立复实化热噪声','two_point.py'),
        ('p8v2_interface','subcell.prolong, b_replay.CPU128','CPU','六频定权的 16³ 到 32³ 共同界面与带外读出','附加精度复算和 32³ 场解单独收费','subcell.py')]:
        path=PROJECT+'/'+name
        ops.append((key+'_20261212',entry,device,scope,account,path,path))
    add_csv(h/'OPERATORS.csv',ops)
    for src,dest,label,body in [
        ('README.md','index.html',title,f'查 {CAL}、{MAT}。22 件负载与另 8 件的格间极点和故障，8 件体模的色散、网格与定量分离。'),
        ('OPERATORS_ZH.md','operators.html','P8-v2　极点强度、色散切线与子格界面','查 p8v2_pruning、p8v2_chord、p8v2_joint_tv、p8v2_interface、p8v2_ambiguity，均后缀 _20261212。界面法用六频确定共同权重。'),
        ('BASELINES_AND_ERRATA_ZH.md','errata.html','P8-v2　格间与三维判断的边界','原 P8 采样点最坏 1.383%，14,001 点复查升到 3.274%。非色散法没有原生三场，离线同谱投影不得改写其复波预测。16³/32³ 真投影的子格读出改善不计为盲成像成功。d4 的三组两点反例是额外物性干预，不是新增独立几何。')]:
        text=f'## {label}\n\n{body} {links}'
        add(h/src,text)
        add(h/dest,markdown.markdown(text),'</main>')
    cards=''
    for code,head,body in [(c[0],c[3],c[4]) for c in cohort]+[(r[0],r[1],r[3]) for r in ops]:
        cards+=f'<article data-entry><h3><code>{code}</code> · {escape(head)}</h3><p>{escape(body)}</p><a href="../{FOLDER}/">研究与数据</a></article>'
    add(h/'catalog.html',cards,'<script>const rows=')
    card=f'<section class="card"><h2>{title}</h2><p>22 件负载与另 8 件的极点与格间上界，八件三维体模的物性分离、网格与 7.2 GHz 留出。</p><a href="{FOLDER}/">配对结果</a> · <a href="{FOLDER}/viewer.html">三场剖面</a> · <a href="{FOLDER}/handoff.html">复算</a></section>'
    add(root/'research/index.html',card,'<!-- PM_P8_CAUSAL_20261212 -->')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    main(p.parse_args().root)
