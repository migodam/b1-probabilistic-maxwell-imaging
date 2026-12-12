"""Idempotent handbook additions. No overwrites of other research projects."""
from study import *
from io_utils import read
import csv,io
def append(file,rows,key=0):
    with file.open(newline='') as f:prev=list(csv.reader(f))
    ids={row[key] for row in prev if len(row)>key}
    buf=io.StringIO()
    writer=csv.writer(buf,lineterminator='\n')
    for row in rows:
        assert len(row)==len(prev[0])
        if row[key] not in ids:
            writer.writerow(row);ids.add(row[key])
    if buf.tell():
        with file.open('a') as f:f.write(buf.getvalue())

from ledger import entries,source_name,oid
from pec_check import cases,base_dir,PANELS
import argparse
R='research/'+U.name
SRC='.artifacts/'+U.name
TAG='pm-p7-v2-realtime-20261212'
RELEASE='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/'+TAG
MARK='<!-- PM_P7_V2_REALTIME_20261212 -->'
O='pm_p7v2_open_20261212';C='pm_p7v2_sparse_pec_20261212';S='pm_p7v2_sparse_open_20261212'
L='pm_p7v2_walsh_20261212'
title='实时闭环选码、局域信息与三维成像'
def observations():
    rows=[]
    for r in read(U/'fields/open_sources.csv'):
        ds,n,m,tag,f,parent,txt=list(r.values())
        assert ds==S
        rows.append((ds,n,m,tag,f,parent+'，'+txt))
    for a,path in entries():
        n,s,k,b=a
        suffix='新接线有源口 0,2,7,13' if b=='wire' else '同接线，均匀权重，预计算静态' if b=='uniform' else '同接线，实测时延已计费'
        rows.append((O,n,oid(*a),'paired-'+b,str(path.relative_to(W))+'#y',
           f'{source_name(n,s)}_coded，{k} 码 {2*k} s，{suffix}，H1 与 H2 独立评分'))
    for fam,r in cases():
        name=r['observation_id']
        f=base_dir(fam)/'scans'/(name+'.npz')
        key=name if fam=='pec' else f'v2_{fam}__{name}'
        text='先知，仅限离线' if r['arm']=='oracle' else '按已采前缀控制'
        if r['arm']=='pathzero':text='非因果固定序列返还积分，离线诊断'
        if r['arm'] in ('empty','random','fi','uniform','p_static'):text='预计算静态设计'
        if fam!='pec':text='事后机制诊断，'+text
        rows.append((C,r['target'],key,fam+'-'+r['arm'],str(f.relative_to(W))+'#train',
          f"新 PEC 3D，{int(r['k'])} 码 {int(r['budget_s'])} s，{text}"))
    for i,r in enumerate(read(U/'router/summary.csv')):
        name=f"p7v2walsh_x{int(r['rho'])}_k{int(r['k'])}_{r['arm']}"
        rows.append((L,'walsh_15',name,'analytic-'+r['arm'],
            f'router/realizations.npz#records[{i}]','15 扇区与 64 对相位噪声配对，解析机理验证。轴见 router.py。'))
    assert len(rows)==len(set(r[2] for r in rows))==36+816+740+120
    return rows
def register(base,local=False):
    h=base/'research/experiment_handbook'
    desc=[
       (S,'Inv_SLAM P7-v2 独立生成，沿用 pm_highres3d_20261211 仪器噪声方向',
        '开域偏心单体与双体','6 个新材料，各 70/80 dB，36 个父源与留出观测','12³/24³，3.25%–6.2% 占比，4+12 口',
        'sparse_open/legal 的公开设计。按承诺的负载和驻留放行训练复波','OPEN_SPARSE_ZH.md','assess.py'),
       (O,'Inv_SLAM P7-v2 重放 pm_highres3d_20261211 与 '+S,
        '开域三维闭环扫描','6 个已曝光经典与 6 个新偏心材料，816 个条件，含 24 个删反馈对照。sparse_01 的两组训练波用于数值停滞开发',
        '12³/24³，4+12，70/80 dB，K=8/12/16/24，2K 秒','legal、native/legal、wiring/legal 下已采购的 y、codes、sigma','FREEZE_ZH.md','assess.py'),
       (C,'Inv_SLAM P7-v2 生成，物理源 pm_highq_parasitic_20261209_closed_modal',
        '高 Q 闭腔局域异常','10 件独立材料，5 件弱照，540 主试验，200 个曝光后机制条件',
        '6³/12³，4+8，70/80 dB，K/2 秒，544 或 6553 候选','cavity/public.npz 与按序放行的 scans 训练波。先知与留出严禁在线使用',
        'cavity/FREEZE_ZH.md','cavity/scoring.py'),
       (L,'Inv_SLAM P7-v2 无源互易网络构造','解析相位与振幅',
        '一个网络，15 个未知扇区，64 组配对噪声与相位。120 组设置，不计三维样本',
        '1+16+1 口，544 三态负载，单反射扇区','已见探测波和固定候选，不提供真扇区和相位',
        'ROUTER_ZH.md','router.py')]
    items=[(i,origin,kind,n,contract,'同轮 Release',online,
             '预设联合门与追加机制诊断分列，曝光和成本见交接',SRC if i!=L else R,R,
             R+'/'+ref,R+'/'+score,RELEASE) for i,origin,kind,n,contract,online,ref,score in desc]
    append(h/'COHORTS.csv',items)
    obs=observations()
    append(h/'OBSERVATIONS.csv',obs,2)
    ops=[]
    for op,entry,device,task,cost,path in [
       ('pm_p7v2_native','Native.call','M4 CPU','四频 Born 模板，216 块，544 码，48 字节下发','逐轮实测壁钟。流水只能用已完成批次','hot.py'),
       ('pm_p7v2_fit','fit / audit','M4 或 i9 CPU','四频逐码异方差盒 GN，独立 SciPy 物理复核','按试步与一阶证书终止，预计算和预测另计','converge.py'),
       ('pm_p7v2_precision','refine','CPU','原离散 complex128 残差迭代修正','只对证书未达者续算，保留原始端点','refine.py'),
       ('pm_p7v2_ternary','Census','CPU','12 个寄生口全部 531441 个三态加载上限','仅离线验证，不向闭环提供真值','fields/ternary_audit.py'),
       ('pm_p7v2_pec','decide','M4 CPU','216 维全腔 Born 后验和局域收益','544 码，含串行和硬件时序模型','cavity/control.py'),
       ('pm_p7v2_router','simulate','CPU','可分离 Walsh 模式和静态信噪比上界','已付探测、决策和实际剩余积分','router.py')]:
        ops.append((op,entry,device,task,cost,R+'/'+path,R+'/'+path))
    append(h/'OPERATORS.csv',ops)
    links=f'[中文报告](../{U.name}/index.html) · [时延曲线](../{U.name}/phase.html) · [三维材料](../{U.name}/viewer.html) · [复算](../{U.name}/handoff.html)'
    for name,head,note in [
       ('README.md',title,f'按 {O}、{S}、{C} 和 {L} 查询。六件经典体、六件新偏心体、十件新高 Q 闭腔材料及一个解析正例分开统计。'),
       ('OPERATORS_ZH.md',title,'pm_p7v2_native 只接收已放行复波。pm_p7v2_fit 按真实积分计权并另行验证留出预测。pm_p7v2_ternary 只做物理上界。'),
       ('BASELINES_AND_ERRATA_ZH.md','实时选码与加载方向的证据',
        '首轮 27.7 ms 只对即使决策免费也有增益的九个条件求临界时间的中位数。S03 的合格终点仍可在相同训练目标下被额外扫描提供的初值改进。局部幅度 Fisher 增强仍可损伤位置、材料和双留出。控制器方差、真值全码上限和成像指标分列。Windows 首版移植错用旋转符号，随机卷积测试已在正式运行前拦截，修正后两频相对误差低于 1.48×10⁻⁷。')]:
        p=h/name
        if MARK not in p.read_text():
            with p.open('a') as f:f.write(f'\n\n{MARK}\n## {head}\n\n{note} {links}\n')
    if local:return
    p=base/'research/index.html'
    s=p.read_text()
    if MARK not in s:
        anchor='<!-- PM_P7_CLOSED_LOOP_20261212 -->'
        assert anchor in s
        card=MARK+f'<section class="card"><h2>{title}</h2><p>实测 544 三态码的实时决策成本，检验未知位置的三维异常、弱照区域与异步采集。给出全三态上限和可超过两倍的解析条件。</p><p><a href="{U.name}/">研究报告</a> · <a href="{U.name}/phase.html">时延曲线</a> · <a href="{U.name}/viewer.html">三维材料</a> · <a href="{U.name}/handoff.html">复算</a></p></section>'
        p.write_text(s.replace(anchor,card+anchor,1))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('--local',action='store_true')
    a=p.parse_args()
    register(a.base,a.local)
