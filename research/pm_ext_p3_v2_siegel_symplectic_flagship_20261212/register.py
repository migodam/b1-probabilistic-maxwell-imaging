"""Idempotent B1 handbook entries. Append only this study's rows to each checkout."""
from base import *
from itertools import product
MARK='<!-- PM_P3_V2_SIEGEL_20261212 -->'
CODE='research/'+D.name
DATA='.artifacts/'+D.name
TAG='pm-p3-v2-siegel-20261212'
LINK='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/'+TAG
TITLE='什么时候能证明隐藏端的符号选对了？'
edge='pm_p3v2_edge_20261212'
rf='pm_p3v2_rf64_20261212'
cav='P3V2CAV8'
hist='pm_p3v2_transfer_20261212'
def observations():
    with (D/'calibration/OBSERVATIONS.csv').open() as f:rows=list(csv.reader(f))[1:]
    for a in read(O/'edge/cases.csv'):
        key=a['id']
        condition={'nist':'NIST mds2-4091、前5次正向训练，后5次反向留出',
           'closed':'V8 closed_modal/p4_k20 原观测，前16码训练、后4码留出',
           'modal':'8口一阶模，12件独立混合配对'}[a['family']]
        rows.append([edge,a['family']+('_'+a['obj'] if a['family']!='nist' else ''),'v2_'+key,'training','legal/'+key+'.npz',condition])
    for q in ('Table6c27','Figure6b'):
        rows.append([edge,'NPL'+q,'p3v2_npl_'+q,'sweep','raw/'+q+'.txt','NPL MAT 58 交错频率留出，S11 反射与 S21 传输记录'])
    for obj in range(1,9):
        key=f'B{obj:02d}'
        for db in (65,80):
            for protocol in ['D24','X15D9','D24plusX15']:
                for k in range(4):
                    rows.append([cav,key,f'{cav}/{key}/{protocol}/s{db}/f{k}',protocol,
                        f'legal/{key}_{db}.npz'+(f' + cross/{key}_{db}.npz' if protocol!='D24' else ''),
                        '0基训练频索引。X15D9 仅使用 y 前9码；/pol 是对拟合代表重标，不重采'])
            rows.append([cav,key,f'{cav}/{key}/hold/s{db}','held',f'vault/{key}.npz','H1 原四频外接收，H2 3.018 GHz，含真值和隐端相位，仅评分'])
    rows.append([cav,'B01','P3V2CAV8/B01/D24plusX15/s25/f0','exposed','../transfer/noise.npz','单频噪声灵敏度，第一条原噪方向，128次另抽重复'])
    rows.append([cav,'dev','P3V2CAV8/dev/sphere','development','dev/sphere_{0..4}.npz','χ 7 的开发球，未计入八件'])
    for q in read(E/'transfer16_input.csv'):
        key=q['id']
        rows.append([hist,q['obj'],'p3v2_'+key,'pilot','online/'+key.rsplit('_',1)[0]+'.npz',
             'pm_highres3d_20261211 的首预算一步预测，P3 两种网络，频点配对，历史真值仅分组阈值与评分'])
    assert len(set(r[2] for r in rows))==len(rows)
    write(E/'observations.csv',[dict(zip(('dataset','object_id','observation_id','version','path','parent_or_note'),r)) for r in rows])
    return rows
def append(file,items,col=0):
    with file.open(newline='') as f:
        prev=list(csv.reader(f));seen={r[col] for r in prev if len(r)>col}
    with file.open('a',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        for row in items:
            assert len(row)==len(prev[0])
            if row[col] not in seen:w.writerow(row);seen.add(row[col])
def register(root):
    h=root/'research/experiment_handbook';src='同轮复算包和原始公开数据'
    rows=[[cav,'P3-v2 新生成，V8 closed_modal_dual','3D 互易全波闭腔','8 件新高对比复合拓扑，先双封存，等时二阶段为追加已曝光',
        '四频 12³/6³，热噪 65/80 dB，8 隐端，D24 与 X15D9 各 48 秒，D24plusX15 75.42 秒',src,
        'legal/ 空室与实测波，X15 另读 cross/，主盲测先封存再换接','跨频图、符号证书、双边加载与介质',DATA+'/blind',CODE,'BLIND_FREEZE_ZH.md',
        'score.py 与 audit.py 读取 vault；25 dB 单频为同件噪声重复',LINK],
     [edge,'P3-v2 合成，旧 V8，NPL Gregory 及 NIST Candell 等','端口仿真与测量',
        '12 个模网络、6 件旧闭腔、NPL 校准反射和独立传输、1 件 NIST 混响室；后续两轮已曝光',
        '四奇异值三参考相位两噪声，闭腔 16/4 码，实测奇偶频率或反向接收留出',src,
        'legal/ 的原加载波与空室，raw/ 实测按固定索引拆分','极点、圆盘信赖域与测地线',DATA+'/edge',CODE,'edge/FREEZE_ZH.md','edge_run.py score 和 npl.py',LINK],
     [rf,'原 P3 合成 64 口，Sol 生成匹配故障对照','射频前端','15 件已曝光阵列，600 配对条件',
        '四频，×1/20，环、路径、双断、二邻弦与错标',src,'legal/ 六标准与目标','固定倍率辛 GN、低秩 SDP、精确离散和曲率',DATA+'/calibration',CODE+'/calibration','FREEZE_ZH.md','truth/ 只供离线审查，audit_rf.py 重放',LINK],
     [hist,'原 P3 与高分辨率三维研究','派生视图','6 件已曝光体模，同物跨方法及三档 SNR 配对',
        '16 口 4 频，低频预测及首预算一步预测',src,'网络、训练波、原预测，留一时其余五件训练标签','4095 割、相对谱及全频同步',DATA+'/transfer',CODE,'CERT_FREEZE_ZH.md','certify.py, relative.py, transfer.py；留出件只供评分',LINK]]
    append(h/'COHORTS.csv',rows)
    append(h/'OBSERVATIONS.csv',observations(),2)
    defs=[('disk','fit / logmap / attempt','复圆盘阻尼、指数与有限步','记录函数、回退、CPU 与墙钟','geodesic.py'),
     ('sync','block / witness','全频符号与同时置信界','四步物理先导及换接单独计时','joint.py'),
     ('cut','margins / folds','方向性割支撑和相对 SDP','六件按组交叉验证','certify.py'),
     ('material','evaluate / optimize','闭腔 D24、X15D9 和双边割线','共用 6³，原波审计与盒约束 GN','material.py'),
     ('bm','solve_bm / verify_grounded','球面 BM、严格余项','配合精确 DP 和有理下界','calibration/bm.py')]
    append(h/'OPERATORS.csv',[[f'pm_p3v2_{k}_20261212',a,'Apple M4 CPU',b,c,CODE+'/'+d,CODE+'/'+d] for k,a,b,c,d in defs])
    for name,body in [('README.md','P3V2CAV8 八件闭腔，pm_p3v2_edge_20261212 近边界与实测腔，pm_p3v2_rf64_20261212 的断桥，pm_p3v2_transfer_20261212 历史六件。'),
       ('OPERATORS_ZH.md','查 pm_p3v2_disk、sync、cut、material、bm。四频先导付费，15 组换接可等时替换或另购，双边割线回到原波目标。'),
       ('BASELINES_AND_ERRATA_ZH.md','P3-v2 的 B04、80 dB 第一频，九码几何解的真值割有唯一离散最优，普通 SDP 却严格不紧。旧六件的预测对偶和真值对偶不能混用。D24 只有原端口，X15 允许换线，不能把换接当成免费的等价观测。')]:
        path=h/name
        if MARK not in path.read_text():
            with path.open('a') as f:f.write(f'\n{MARK}\n\n## {TITLE}\n\n{body} [报告](../{D.name}/index.html) · [切片](../{D.name}/atlas.html) · [交接](../{D.name}/handoff.html)\n')
    idx=root/'research/index.html'
    if idx.is_file() and MARK not in idx.read_text():
        a=idx.read_text();pos=a.index('<!-- PM_P3_MANIFOLD_20261212 -->')
        card=f'{MARK}<section class="card"><h2>{TITLE}</h2><p>八件闭腔体模、真实腔体与 64 口断桥。离散最近方向唯一时，普通 SDP 仍可能不紧。</p><p><a href="{D.name}/">P3-v2 报告</a> · <a href="{D.name}/theory.html">定理</a> · <a href="{D.name}/atlas.html">交互切片</a> · <a href="{D.name}/handoff.html">复算</a></p></section>'
        idx.write_text(a[:pos]+card+a[pos:])
if __name__=='__main__':
    if len(sys.argv)>1:register(Path(sys.argv[1]).resolve())
    else:observations()
