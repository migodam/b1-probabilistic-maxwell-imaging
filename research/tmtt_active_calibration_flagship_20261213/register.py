"""Append the Pillar 1 cohort to a B1 study tree. The observation IDs refer to the release layout."""
from common import *
MARK='<!-- TMTT_ACTIVE_20261213 -->'
TITLE='不断开待测网络时，哪些误差仍能校准？'
LINK='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tmtt-active-calibration-20261213'
CODE='research/'+V.name
BASE='.artifacts/'+V.name
def observations():
    with (V/'arrays/OBSERVATIONS.csv').open() as f:
        old=list(csv.reader(f));head=old[0];r=old[1:]
    def add(group,obj,key,version,path,note):
        r.append(['tmtt_active_'+group+'_20261213',obj,'tmtt13_'+key,version,path,note])
    for a in read(OUT/'blind.csv'):
        add('blind',a['object'],'blind_'+a['token'],'blind_8x141','legal/'+a['token']+'.npz',a['kind']+' 14,001 格只用于评分')
    for name,file in [('f05','fresh/legal/r0008'),('n10','legal/r0064'),('n04t1','legal/r0071')]:
        add('history',name,'legacy_'+name,'p8v2_raw',A.name+'/a/'+file+'.npz','已曝光 P8-v2 记录')
    for a in read(OUT/'fault.csv'):
        add('history','P4_'+a['object'],'fault_'+a['key'],'p4v2_'+a['group'],K.name+'/freq/inputs/c/'+a['key']+'.npz',a['id']+' 前缀文件 ab/'+a['front']+'.npz')
    for family in ['multi','mems']:
        for p in sorted((O/family/'legal').glob('*.npz')):
            add('stress',p.stem[:3],family+'_'+p.stem,family,family+'/legal/'+p.name,'T01 或 T07 的配对故障')
    def ident(name):return 'EM_filter' if name.startswith('EM-') else name
    for p in sorted((O/'external').glob('*.npz')):
        add('transfer',ident(p.stem),'arm_'+p.stem,'arm_native','external/'+p.name,'在线仅 wave、f、ids 及已表征板。其余离线')
    for p in sorted((O/'kits/input').glob('*.npz')):
        add('transfer',ident(p.stem.split('_')[0]),'kit_'+p.stem,'kit_native','kits/input/'+p.name,'分标准访问。旧校准、可断接、5+1 配对')
    for p in sorted((O/'additive').glob('*.npz')):
        add('transfer',p.stem.split('_')[0],'short_'+p.stem,'short_ladder','additive/'+p.name,'在线仅 wave。两至四态追加')
    for n in (16,64):
        add('direct','direct'+str(n),'direct_'+str(n),'direct_9x141',f'wave{n}.npz','额外已知模态先验')
    assert len({x[2] for x in r})==len(r)
    wcsv('observations.csv',[dict(zip(head,v,strict=True)) for v in r])
    return r
def append(p,rows,i=0):
    with p.open() as f:
        reader=csv.reader(f);head=next(reader);seen={x[i] for x in reader if len(x)>i}
    with p.open('a',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        for x in rows:
            assert len(x)==len(head)
            if x[i] not in seen:w.writerow(x);seen.add(x[i])
def register(root,obs):
    h=root/'research/experiment_handbook'
    specs=[
      ('blind','Inv_SLAM，Astra 首测','12 件二口与四口新电路，同团队首测后已曝光','141 点三臂采样，14,001 格计分','legal/ 的 wave 和已知开关板','blind','FREEZE_ZH.md','score.py 读 vault'),
      ('array','Inv_SLAM，Sol 延伸 P3-v2','16 与 64 口各 15 件已曝光，1180 视图','4 至 6 GHz，桥长、电容、开路、标号','legal/ 加指定的桥声明','arrays','arrays/FREEZE_ZH.md','arrays/score_arrays.py 读 truth'),
      ('history','Inv_SLAM，P4-v2 与 P8-v2','原 12 件 120 条，另三条已知反例，有重复','冻结波重放，未增加独立件','c、ab 前缀或原始波，不读候选根',None,'FREEZE_ZH.md','score.py 和 review.py'),
      ('transfer','LibreVNA、NPL Gregory、NIST Candell 等与自建波导','四份实测双口、一份单口扩端和一个二维全波滤波器，已曝光','原生留出、方向性、校准标准配对','按行选择原波，模拟开关及前端','', 'EXTERNAL_ZH.md','real.py、classical.py、validate.py'),
      ('stress','Inv_SLAM，T01 和 T07 已曝光','同两件的 64 条配对输入','MEMS 公差、分数档和共模','各子目录 legal/ 及声明板参数','','STRESS_ZH.md','stress.py 读原始网表'),
      ('direct','Inv_SLAM，事后规模试验','16 与 64 口各一个直接臂网络','九态标量下游，已知实正交基','wave16.npz 和 wave64.npz','large','LARGE_ZH.md','scalable.py、validate.py')]
    cohorts=[]
    for id,origin,pop,contract,fields,folder,doc,score in specs:
        d='.artifacts' if folder is None else (BASE+'/'+folder).rstrip('/')
        cohorts.append(['tmtt_active_'+id+'_20261213',origin,'多端口 VNA 校准',pop,contract,'本轮 Release',fields,'Pillar 1',d,CODE,doc,score,LINK])
    append(h/'COHORTS.csv',cohorts)
    append(h/'OBSERVATIONS.csv',obs,2)
    defs=[('chart','calibrate','一般与互易图表、串联、三臂、固定正实池','采集与 CPU 分开','engine.py'),
          ('ring','fit','大阵列秩二、四同步','含证书和 3×15 GN','arrays/array_engine.py'),
          ('witness','evidence','三臂条件残差','共同前缀按唯一输入计','witness.py'),
          ('waveguide','solve','H 极化平行板外端口','有限体积与全部离散端口模','guide.py'),
          ('kit','run_kit','经典 VNA 标准','记录换接、旧校准和采集','classical.py'),
          ('chord','correct','近边界复散射弦步','同始点和预算','chord.py'),
          ('passive','solve','散射域全轴收缩','频率奇偶互预测','scattering.py')]
    append(h/'OPERATORS.csv',[[f'tmtt_{id}_20261213',entry,'Apple M4 CPU',purpose,account,CODE+'/'+file,CODE+'/'+file] for id,entry,purpose,account,file in defs])
    for page,body in [('README.md','Pillar 1 新 12 件网表、历史六类跳相错频、公开实测 DUT 的数值级联与 16/64 口阵列。检索 tmtt_active_。'),
      ('OPERATORS_ZH.md','tmtt_chart_20261213 提供统一主动校准接口。判明五并联之后是目标 OFF、独立串联还是三臂。保留上游非互易与真实原生双向读数。'),
      ('BASELINES_AND_ERRATA_ZH.md','旧 f05 在 5.00 和 5.02 间跳变。固定候选权重可消除该开关。正常故障效率 1 仍可有 1.602% 误差。公开实测 DUT 级联的是仿真开关。16 项可换接参照和一般 5+1 有不同物理权限。SDP 最优不能证明桥声明或实际方向正确。')]:
        p=h/page
        if MARK not in p.read_text():
            with p.open('a') as f:f.write(f'\n{MARK}\n\n## {TITLE}\n\n{body} [主文](../{V.name}/index.html) · [理论](../{V.name}/theory.html) · [复算](../{V.name}/handoff.html)\n')
    p=root/'research/index.html'
    if p.exists() and MARK not in p.read_text():
        s=p.read_text();a=s.index('<!-- PM_P3_MANIFOLD_20261212 -->')
        card=f'{MARK}<section class="card"><h2>{TITLE}</h2><p>Pillar 1 · 多端口 VNA。五并联、三臂故障与正实网络，12 个盲测电路、实测 DUT 级联和 64 口断桥边界。</p><p><a href="{V.name}/">中文研究稿</a> · <a href="{V.name}/theory.html">定理与反例</a> · <a href="{V.name}/arrays/">64 口</a> · <a href="{V.name}/handoff.html">交接</a></p></section>\n'
        p.write_text(s[:a]+card+s[a:])
if __name__=='__main__':
    rows=observations()
    for s in sys.argv[1:]:register(Path(s).resolve(),rows)
    print(len(rows),'observation views')

