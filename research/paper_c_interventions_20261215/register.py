"""Register only this study, locally and in the existing B1 checkout."""
from rfcore import *
import sys
TAG='PAPER_C_INTERVENTIONS_20261215'
B=V.name
LINK='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-c-interventions-20261215'
url='https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/'+B+'/'
def entries():
    rows=[]
    def add(fam,obj,id,version,note):
        rows.append([fam,obj,id,version,'legal/'+id+'.npz',note])
    for file in ['minimum','lc']:
        for r in read(file+'.csv'):
            add('paper_c_rf_20261215',r['key'],r['id'],'differential_'+file,
                'tmtt13_kit_'+r['key']+'_reciprocal 配对。已曝光，固定和重调 LC 分列')
    for r in read('drift.csv'):
        if r['method']=='single':
            add('paper_c_rf_20261215',r['key'],r['id'],'absolute_stationarity',
                'tmtt13_kit_'+r['key']+'_reciprocal，按顺序键索引。window 与速度法用 repeat')
    for r in read('access.csv'):
        if r['method']=='monitor16':
            n=int(r['dut'])
            add('paper_c_switch_20261215',f'array16_dut{n}',r['id'],'four_access',
                  f'tma_n16_d{n:02d}_f4_l04_k1__base 原种子裸 DUT 新增四口监测与负载')
    for r in read('new_audit.csv'):
        add('paper_c_loss_20261215','fixture_'+r['dut'],r['id'],'new_lc_paired',
           '冻结后生成，12 个网络各三档单程衰减，同一 DUT 和噪声')
    for r in read('hybrid_field.csv'):
        add('paper_c_hybrid_20261215','shielded_pair_01',r['id'],'lc_yee',
          r['parent']+' 已曝光设计。替换一态独立三维场，按 clean/noisy 对照')
    rows.extend([list(r.values()) for r in read('../em3d/OBSERVATIONS.csv')])
    assert len(set(r[2] for r in rows))==len(rows)
    write('observations.csv',[dict(zip(['dataset','object_id','observation_id','version','path','parent_or_note'],r)) for r in rows])
    print('registered observations',len(rows))
    return rows
def append(file,rows):
    with file.open() as inp:
        old=list(csv.reader(inp))
    ids={r[2] if file.name=='OBSERVATIONS.csv' else r[0] for r in old if r}
    with file.open('a',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        for row in rows:
            assert len(row)==len(old[0]),(file,len(row),old[0])
            if row[2 if file.name=='OBSERVATIONS.csv' else 0] not in ids:w.writerow(row)
def register(root,obs):
    h=root/'research/experiment_handbook'
    cwd='research/'+B
    sets=[]
    for id,author,desc,contract,legal,score in [
       ('rf','LibreVNA, NPL Gregory, NIST Candell 等与 Astra','已曝光五份 DUT。NPL 单口扩端，仿真开关','复用原波噪声。漂移和失谐配对','分状态的 w 与已知标准','verify.py'),
       ('switch','Pillar 1 Sol 母电路，Astra 改四口读取','原 15 件十六口，已曝光','单频换接与可调负载','data,L,mon,cal 按臂限权','access.py score'),
       ('loss','Astra 新合成','12 件前端与 DUT 一一配对，冻结后首测','0.5 至 4 GHz，三档衰减','W 的所选行，s,hold','prospective.py score'),
       ('em3d','Sol 独立 Maxwell','同一屏蔽双微带，同件三网格三频','六态与两留出','legal/ 的声明和选定读数','em3d/score_em.py'),
       ('hybrid','Astra 调用 Sol 独立 Maxwell','同一屏蔽双微带，已曝光','两网格新增固定 LC','四态加串臂','verify.py')]:
        sets.append([f'paper_c_{id}_20261215',author,'多端口校准',desc,contract,'本轮 Release',legal,'Paper C',
           '.artifacts/'+B+('/em3d' if id=='em3d' else ''),cwd,'PROTOCOL_ZH.md',score,LINK])
    ops=[]
    for f,func,descr in [('rfcore','chart','辛图表与二口混合标准'),('certificate','bound','四态误差半径和无源排支'),('scan','fit','扫描内时序'),('velocity','motion','两轮酉校正'),('access','estimate','四口终接十六口'),('pooled','pooled','定标原点共享'),('dense_monitor','dense','稠密监测'),('em3d/yee','Yee.solve','板上全矢量 Maxwell')]:
        path=cwd+'/'+f+'.py'
        ops.append(['pc15_'+f.split('/')[-1],func,'Apple M4 CPU',descr,'采集与求解分列',path,path])
    append(h/'OBSERVATIONS.csv',obs);append(h/'COHORTS.csv',sets);append(h/'OPERATORS.csv',ops)
    for name,content in [('README','从 paper_c_rf_20261215、paper_c_loss_20261215、paper_c_switch_20261215、paper_c_em3d_20261215 和 paper_c_hybrid_20261215 查原始读数。'),
       ('BASELINES_AND_ERRATA_ZH','一般前端至少五态。已知互易存在四态例外。无源排支不能验证跨面隔离。四口表征的时变对照计监测与额外物理标准，状态锁定时全部失败。'),
       ('OPERATORS_ZH','从 pc15_rfcore、pc15_certificate、pc15_velocity、pc15_access 及 pc15_yee 进入。')]:
        p=h/(name+'.md')
        if TAG not in p.read_text():
            with p.open('a') as f:f.write(f'\n\n<!-- {TAG} -->\n## Paper C · 保持连接的最少校准干预\n\n{content} [研究]({url}) · [交接]({url}handoff.html)\n')
    i=root/'research/index.html'
    if i.exists() and TAG not in i.read_text() and 'TMTT_ACTIVE_20261213' in i.read_text():
        tag='<!-- TMTT_ACTIVE_20261213 -->'
        item=f'<!-- {TAG} --><section class="card"><h2>Paper C · 最少校准读数与器件侧验证</h2><p>一般五态、互易四态、扫描内漂移与三维微带跨面旁路。</p><p><a href="{B}/">中文主文</a> · <a href="{B}/theory.html">证明</a> · <a href="{B}/em3d/">场验证</a> · <a href="{B}/handoff.html">数据</a></p></section>'
        i.write_text(i.read_text().replace(tag,item+tag,1))
if __name__=='__main__':
    obs=entries()
    for root in sys.argv[1:]:register(Path(root),obs)
