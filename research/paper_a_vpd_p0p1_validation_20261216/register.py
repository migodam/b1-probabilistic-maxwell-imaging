"""Write stable IDs for public simulated data and optionally append to an existing handbook."""
from cases import *
import csv,sys
from pathlib import Path
SUB='research/paper_a_vpd_p0p1_validation_20261216'
LINK='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-a-vpd-p0p1-20261216'
WEB='https://migodam.github.io/b1-probabilistic-maxwell-imaging/'+SUB+'/'
TAG='PAPER_A_P0P1_20261216'
def register(hand=None):
    obsrows=[];ds=[];ops=[]
    for g,family,desc in [('Y','yee','独立 Yee 两网格，80 主档、60 敏感性，补充同物积分正演'),('E','box','124×88×82 mm 与原腔同物配对'),('H','device','十种装置或扰动条件，原始与加性扣空配对')]:
        dt=f'vpd16_{family}_20261216'
        ds.append([dt,'Inv_SLAM / Astra 与 Sol，2026-12-16','Paper A 合成 3D 高 Q 腔',f'{g}01–{g}06 共 6 件，'+desc,
         '16³ 原生标量材料，16+2 口，II 和 III，60 dB，8³ 自由体素，45 s/三件','同一项目公开复现包',
         'data/train 仅 S、f、snr、q，空腔由名义模型装配','合成并已评分，所有条件按材料配对，禁止用于后续未见验证',SUB+'/data',SUB,'FREEZE_ZH.md','score.py 离线原生材料和 H1 H2，严格四项共同满足',LINK])
        for tag in [t for t in TAGS+['y60','twin','yie'] if pool(t)==g]:
            for i in range(1,7):
                obj='a16_'+iid(tag,i)
                for b in ['II','III']:
                    base=oid(tag,b,i)
                    for c in modes(tag):
                        path=obs(f'{tag}_{b}_{c}_{(i-1)//3}').relative_to(D)
                        obsrows.append([dt,obj,base+'_'+c,'training S',f'{SUB}/{path}#S[{(i-1)%3}]',
                            '60 dB shared draw, 16 x 16, '+c+', '+tag])
                    origin=SUB+'/'+str(offline(tag,i).relative_to(D))
                    for k in ['S','H1','H2']:
                        obsrows.append([dt,obj,base+'_device_'+k,'acquired '+k,origin+'#'+b+k,
                           ('pre-correction' if k=='S' else 'offline only')+', clean T and T0 in same file'])
    for name,fn,entry,device,work,cost in [
        ('yee','yee_forward.py','cases','T4','三维 Yee 交错边旋度、电极投影与物质加载','逐级独立方程复核，开发件与 6 正式件分列'),
        ('wall','walls.py','raw_wall','CPU','有限电导六面表面导纳','PEC 核加六面边界反应，成对复用一次'),
        ('feed','strip.py','acquire','CPU','阵列带状偶极子及匹配电路','96 段每臂，8 段互耦投影，仪器预计算单列'),
        ('invert','invert.py','solve','L4 / T4','母算法的独立逐条件调用','同一条件各算法同设备同预算，按记录的回调计时'),
        ('replay','score.py','assess','CPU + CUDA','原生材料、未见接收和带外预测','封存后复算，replay.py 另解七频'),
        ('cal','packet.py','make','CPU','测量面相移与空腔校正','保留未校准原波，各设备同一噪声方向')]:
        ops.append(['vpd16_'+name,entry,device,work,cost,SUB+'/'+fn,SUB+'/'+fn])
    assert len(obsrows)==len({r[2] for r in obsrows})==840
    with open(D/'observations.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('dataset object_id observation_id version path parent_or_note'.split());w.writerows(obsrows)
    if not hand:return
    for fname,records,idx in [('OBSERVATIONS',obsrows,2),('COHORTS',ds,0),('OPERATORS',ops,0)]:
        path=Path(hand)/(fname+'.csv')
        with open(path,newline='') as f:existing=list(csv.reader(f))
        seen={r[idx] for r in existing if len(r)>idx}
        with open(path,'a',newline='') as f:
            writer=csv.writer(f,lineterminator='\n')
            if not path.read_bytes().endswith(b'\n'):f.write('\n')
            for r in records:
                assert len(r)==len(existing[0])
                if r[idx] not in seen:writer.writerow(r)
    p=Path(hand)/'README.md'
    if TAG not in p.read_text():
        with open(p,'a') as f:
            f.write(f'\n<!-- {TAG} -->\n## Paper A　跨求解器、非理想仪器和跨腔复核\n\n')
            f.write(f'用 vpd16_yee_20261216、vpd16_device_20261216 和 vpd16_box_20261216 查询 18 件材料的 840 个视图。60 与 80 格、原腔与长腔、原始与扣空均为件内条件。 [报告]({WEB}) · [交接]({WEB}handoff.html) · [原波与模型]({LINK})\n')
if __name__=='__main__':register(*sys.argv[1:])
