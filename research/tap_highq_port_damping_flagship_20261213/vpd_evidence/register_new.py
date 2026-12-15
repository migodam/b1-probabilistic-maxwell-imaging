"""Append-only entries pointing to evidence from this study; no private data in the registry."""
from pathlib import Path
import csv,sys,os,html
Z=Path(__file__).resolve().parent
P=Z.parent.name
N=Z.name
CODE=f'research/{P}/{N}'
RELEASE='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tap-highq-port-damping-20261213'
FAMILY='vpd_paper_a_evidence'
MARK='<!-- VPD_PAPER_A_EVIDENCE -->'
PREFIX=f'.artifacts/{P}/{N}/'
def observations():
    rows=[]
    def add(item,oid,view,file,note):
        rows.append([FAMILY,item,oid,view,PREFIX+file,note])
    for j in range(3):
        add('a1_balls',f'vpd_a1_balls_f{j}','noisy S',f'balls/packets.npz#S[{j}]','known geometry two-parameter test, Q1000, 60 dB')
        for n in (40,60,80):
            add('a1_balls',f'vpd_yee_{n}_{j}','Yee clean',f'yee/yee{n}_{j}.npz#T','post-exposure cross-solver check, same two spheres')
    for i in range(1,9):
        k='s%02d'%i;u='vpd_a4_'+k+'_Q300_S60'
        group='gap' if i in (2,3,4) else 'mixed' if i in (6,7) else k
        add(group,u+'_F16','noisy S','std/obs/'+k+'.npz#S','20 cubed synthetic, known law except s07, paired geometry or loss condition')
        for h,sl in [('H1','[:-1,16:]'),('H2','[-1,:16]')]:
            add(group,u+'_'+h,'clean '+h,'std/truth/'+k+'.npz#T'+sl,'offline only')
        for band in (1,2,3):
            b=2*(band-1)+(i-1)//4
            p='vpd_g%02d_B%d'%(i,band);j=(i-1)%4
            add('vpd_g%d'%i,p+'_F16','noisy S',f'obs_bands/b{b:02d}.npz#S[{j}]',f'paired band {band}, Q300, 60 dB, seed {461215000+i}')
            add('vpd_g%d'%i,p+'_H1','clean H1',f'truth_bands/g{i}.npz#T[band_ix[{band-1},:-1],16:]','offline only')
        add('vpd_g%d'%i,'vpd_g%02d_H2'%i,'clean H2',f'truth_bands/g{i}.npz#T[-1,:16]','same H2 for three bands, offline only')
    assert len(set(r[2] for r in rows))==len(rows)
    with (Z/'observations.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('dataset object_id observation_id version path parent_or_note'.split())
        w.writerows(rows)
    return rows
def append(path,rows,col=0):
    with path.open(newline='') as f:d=list(csv.reader(f))
    seen={r[col] for r in d if r}
    with path.open('a',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        for r in rows:
            assert len(d[0])==len(r)
            if r[col] not in seen:w.writerow(r);seen.add(r[col])
def insert(path,key,content):
    raw=path.read_text()
    if MARK in raw:return
    assert key in raw
    path.write_text(raw.replace(key,MARK+content+key,1))
def main(root,web):
    hb=root/'research/experiment_handbook'
    rows=observations()
    append(hb/'OBSERVATIONS.csv',rows,2)
    append(hb/'COHORTS.csv',[[FAMILY,'Inv_SLAM / Astra 与 Sol','PEC 高 Q 强散射机制与频带检验',
         '新 8 件三频带配对，双球 1 件与五类标准体分列，原主组和相图已曝光',
         '16³→8³ 和 20³→8³→12³/16³，Yee 双球核对','同一项目 Release','obs_bands/*.npz 和 std/obs 下的 S,f,q,snr；双球已知几何',
         '合成，评分后曝光；同物体的频带、损耗和初值不独立',PREFIX,CODE,'DESIGN_ZH.md',
         '真值与 H1/H2 离线，物理预算回放，Yee 空背景校正前后并列',RELEASE]])
    ops=[
     ('basin','basin.py','train','Colab CPU','两球精确全波吸引域','末点参数及原波，24 步和追加 24 步分别计'),
     ('rivals','compare.py','compute','Colab T4/L4','逆序、自适应、动态及冻结双侧','整带原波复核，阶段内固定左侧和观测右侧的精确导数'),
     ('current','subspace.py','run','Colab L4','腔体 S-DBIM–LM 与 VPD+CIE-I','确定性电流、重加载、同重启对照计入时钟'),
     ('cone','local.py','diagnosis','Colab L4','有限端口逐坐标噪声界','预设质量条件，真方向只作离线诊断'),
     ('yee','yee.py','assemble','Colab CPU','PEC 三维 Yee 边差分与端口','合成验证，非实测。列自响应偏差与空腔校正前后'),
     ('mesh','resolution_solver.py','large','Colab L4','12³ 和 16³ 细化','各自 8³ 预测转入，共同原物理 LM，每体素可变')]
    lines=[['vpd_a_'+k,fn,device,desc,cost,CODE+'/'+file,CODE+'/'+file] for k,file,fn,device,desc,cost in ops]
    append(hb/'OPERATORS.csv',lines)
    tag='Paper A · 虚拟端口阻尼与频序对照'
    blocks=[('README.md','index.html','旧主组和 320 条件按原 ID 重放。新三带是 8 件材料的配对。双球 289 个初值只算一件。'),
            ('OPERATORS_ZH.md','operators.html','新增冻结权重、数据选频、腔体子空间场、有限端口方向界和独立 Yee 离散。'),
            ('BASELINES_AND_ERRATA_ZH.md','errata.html','原硬件切换用 Split，纯 VPD 另跑。单频余弦翻正、有限步成功区域与最终自由体素恢复应分列。亮块阈值的必要性针对所有 H 的统一保证。')]
    for fn,pg,note in blocks:
        md=hb/fn
        if MARK not in md.read_text():
            with md.open('a') as stream:stream.write(f'\n{MARK}\n## {tag}\n\n{note} [报告](../{P}/{N}/index.html) · [复算](../{P}/{N}/handoff.html)\n')
        if web:insert(hb/pg,'</main>',f'<h2>{tag}</h2><p>{note} <a href="../{P}/{N}/index.html">报告</a> · <a href="../{P}/{N}/handoff.html">复算</a></p>')
    if web:
        cat=hb/'catalog.html'
        def card(key,desc):return f'<article data-entry><h3><code>{key}</code></h3><p>{desc}</p><a href="../{P}/{N}/handoff.html">数据与复现</a></article>\n'
        contents=cat.read_text()
        if MARK not in contents:
            k1='<h2>算子与实现入口</h2>';k2='<script>const rows='
            assert k1 in contents and k2 in contents
            contents=contents.replace(k1,MARK+card(FAMILY,blocks[0][2])+k1,1)
            contents=contents.replace(k2,''.join(card(row[0],row[3]+' · '+row[4]) for row in lines)+k2,1)
            cat.write_text(contents)
        insert(root/'research/index.html',f'<a href="{P}/">实验报告</a>',f'<a href="{P}/{N}/">Paper A 关键对照</a> · ')
    print('registered',len(rows),'new measurement IDs and',len(ops),'operators')
if __name__=='__main__':
    if len(sys.argv)>1:main(Path(sys.argv[1]),'--web' in sys.argv)
    else:observations()
