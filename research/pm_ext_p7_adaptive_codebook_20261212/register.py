"""Append derived observation IDs and operator entries safely to the existing handbook."""
from pathlib import Path
import csv,io,argparse
from settings import HERE,manifest,stem
from io_utils import read

R='research/'+HERE.name
SRC='.artifacts/'+HERE.name
RELEASE='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p7-closed-loop-20261212'
MARK='<!-- PM_P7_CLOSED_LOOP_20261212 -->'
O='pm_p7_open_20261212'; C='pm_p7_cavity_20261212'
title='闭环开关码、积分时间与三维材料误差'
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
def observations():
    data=[]
    for x,s,a,k,t in manifest():
        key=stem(x,s,a,k,t)
        data.append((O,x,'p7o_'+key,'paired-'+a,
                     f'legal/{key}.npz#y',f'pm_highres3d_20261211_{x}_{s}_coded；{k} 码 {t}s；'+
                     ('先知离线限定' if a=='oracle' else '固定 H1/H2，未来测量不可读')))
    for table in ('objects.csv','empty_pad.csv'):
        for r in read(HERE/'cavity'/table):
            key=r['observation_id'];x=r['target'];a=r['arm']
            data.append((C,x,'p7c_'+key,'paired-'+a,
                         f'cavity/predictions/{key}.npz#train',
                         f"{x}/closed_modal/p4_k20_s{int(r['snr'])}_r2_l1；"+
                         ('先知离线限定' if a=='oracle' else '在线只给已采前缀')))
    assert len(data)==len({r[2] for r in data})==576
    return data
def register(base,local=False):
    h=base/'research'/'experiment_handbook'
    items=[]
    for id0,source,kind,count,contract,legal,protocol,score in [
        (O,'pm_highres3d_20261211','开域四频 3D','276 个观测条件','12³/24³，4+12 端口，24/32/48 s，12/16/24 码',
         'legal/ 各臂的 codes、sigma 与已采 y。真值、实际器件和未见测量不得进入控制器','FREEZE_ZH.md','evaluate_open.py'),
        (C,'pm_highq_parasitic_20261209_closed_modal','全封闭 PEC 3D','300 个观测条件',
         '6³/12³，4+8 端口，6/8/12 s，12/16/24 码','cavity/public.npz 和按序请求的训练复波',
         'cavity/FREEZE_ZH.md','cavity/score.py')]:
        items.append((id0,'Inv_SLAM P7 从 '+source+' 复用带噪档及反事实加载',kind,
          '6 件已曝光合成物体，70/80 dB 和预算均配对，'+count,contract,
          '同轮 Release',legal,'同采时设计、同驻留诊断、双留出封存。先知仅离线。',SRC,R,R+'/'+protocol,R+'/'+score,RELEASE))
    append(h/'COHORTS.csv',items)
    obs=observations()
    append(h/'OBSERVATIONS.csv',obs,2)
    ops=[]
    for op,entry,work,accounting,path in [
        ('pm_p7_dopt','Controller.decide','四频开路状态、64 维材料切线、D 与边缘加权 A','四频 2 秒决策窗，544 候选，更新与下发计入驻留','oed.py'),
        ('pm_p7_fft','apply12','四右端向量化剪枝 FFT，12³ 到 24³ 精确补零卷积','全波试步和审计全部计费，静态装配单列','green12.cpp'),
        ('pm_p7_cavity','step','216 维后验与 544 个 PEC 腔体寄生负载码','0.9 秒决策窗，按最终驻留重定热噪，保留 0.3 秒超时','cavity/core.py')]:
        ops.append((op,entry,'Apple M4 CPU',work,accounting,R+'/'+path,R+'/'+path))
    append(h/'OPERATORS.csv',ops)
    links=f'[报告](../{HERE.name}/index.html) · [三维查看器](../{HERE.name}/viewer.html) · [复算](../{HERE.name}/handoff.html)'
    notes=[('README.md',title,f'查询 {O} 和 {C}。两组各六件独立材料，比较静态码与依反馈选择的 12、16、24 码。'),
           ('OPERATORS_ZH.md',title,'pm_p7_dopt 和 pm_p7_cavity 按已采前缀更新设计。pm_p7_fft 复用母 12³ 开路场及同一离散核。'),
           ('BASELINES_AND_ERRATA_ZH.md','材料信息、盲波外推和计时的区别',
            '母 24 码按空场网络选本，与逐码材料 D-opt 分列。已知材料的贪心值也不是成像上界。固定采时少码不代表节时，须扣除决策和仪器开销。')]
    for name,t,b in notes:
        file=h/name
        if MARK not in file.read_text():
            with file.open('a') as f:f.write(f'\n\n{MARK}\n## {t}\n\n{b} {links}\n')
    if local:return
    file=base/'research/index.html'
    text=file.read_text()
    if MARK not in text:
        marker='<!-- PM_HIGHRES_3D_20261211 -->'
        assert marker in text
        card=(MARK+f'<section class="card"><h2>{title}</h2><p>逐轮用已采复波选取下一批三态负载，六件开域和六件闭腔材料检验是否可将 24 码缩成 12 或 16 码。</p><p><a href="{HERE.name}/">研究报告</a> · <a href="{HERE.name}/viewer.html">三维查看器</a> · <a href="{HERE.name}/handoff.html">复现</a></p></section>')
        file.write_text(text.replace(marker,card+marker,1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('--local',action='store_true')
    a=p.parse_args()
    register(a.base,a.local)
