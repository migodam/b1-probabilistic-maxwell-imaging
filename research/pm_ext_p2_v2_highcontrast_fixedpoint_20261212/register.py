"""Idempotent registration. Expects a research/experiment_handbook under the named project."""
from pathlib import Path
import csv,sys,importlib.util
HERE=Path(__file__).resolve().parent
NAME=HERE.name
PATH=f'research/{NAME}'
FAMILY='pm_p2_v2_3d_20261212'
PEC='pm_p2_v2_pec500_20261212'
MARK='<!-- PM_P2_V2_20261212 -->'
URL='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p2-v2-highcontrast-20261212'
def add(p,rows,col=0):
    with p.open(encoding='utf8',newline='') as f:
        old=list(csv.reader(f))
    known={r[col] for r in old if r}
    with p.open('a',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n')
        for row in rows:
            assert len(row)==len(old[0]),(row,old[0])
            if row[col] not in known:
                w.writerow(row)
                known.add(row[col])
def read(name):
    with (HERE/name).open() as f:return list(csv.DictReader(f))
def cavity_ids():
    ids=[]
    def record(identifier,case,path,offline,role,full):
        for field in ('train','h1','h2'):
            root=path if field=='train' and path else offline
            channel=('sn[:-1]' if field=='train' else ('hn[:-1]' if field=='h1' else 'sn[-1]'))
            if field=='train' and path:channel='data'
            usage=role if field=='train' else ('held' if role=='fit' else 'sensitivity')
            ids.append([PEC,case,identifier+'_'+field,usage,root+'/'+case+'.npz#'+channel,full])
    for r in read('cavity/evidence/systems.csv'):
        case=r['id'].removeprefix(PEC+'_').rsplit('_n',1)[0]
        sub=r['n']+('_cut' if r['cut']!='0' else '')
        record(r['id'],case,sub+'/legal',sub+'/vault','fit' if sub!='32' else 'mesh_only','16 主动，26 模主试验或 34 模截断检查')
        if sub=='32_cut':
            record(r['id'].replace('_n32_', '_n24_'),case,None,'order/24_cut/vault','mesh_only','34 模，24³ 独立积分')
    for pre,folder in [('four','coded'),('cover','cover'),('transfer','transfer'),('replication','replication')]:
        for r in read(f'cavity/evidence/{pre}_systems.csv'):
            case,suffix=r['id'].removeprefix(PEC+'_').rsplit('_n',1)
            n,profile=suffix.split('_')
            root=f'{folder}/{profile}/{n}'
            record(r['id'],case,root+'/legal',root+'/offline','fit' if n=='24' else 'mesh_only',
                f'{profile} 四主动，24 时隙，'+('新随机材料，不删样' if pre in ('transfer','replication') else '已曝光几何'))
    for r in read('cavity/evidence/depth_systems.csv'):
        sub='n'+r['n']+'_k'+r['k']
        root='depth/'+sub
        record(r['id'],r['case'],root+'/legal',root+'/offline','fit' if sub in ('n32_k70','n32_k114') else 'mesh_only','114 模先作跨阶敏感性，后独立重拟合。70 模为同阶压力测试')
    assert len(ids)==len({r[2] for r in ids})==513
    with (HERE/'cavity/observations.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('dataset','object_id','observation_id','version','path','parent_or_note'))
        w.writerows(ids)
    return ids
def run(root,html=False):
    hb=root/'research'/'experiment_handbook'
    src=read('acquisition/observations.csv')
    assert len(src)==54
    obs=[(FAMILY,r['material'],r['observation'],r['role'],r['path'],r['source_id']) for r in src]+cavity_ids()
    add(hb/'COHORTS.csv',[
        (FAMILY,'Sol 生成，复用 P2 首轮两件公开高对比','全矢量 3D Galerkin 仿真',
         '三种几何九材料，七个新增条件，ε′ᵣ 6/9/12','四主动与十二寄生，24 码，70 dB，24³、32³ 独立生成',
         '公开复算包','legal 的 design、coded_70、coded_sigma_70','12³ 反演，16³ 敏感性，原波计时',
         '.artifacts/'+NAME+'/acquisition',PATH+'/acquisition','FREEZE_ZH.md','vault，ref32 下两目录，H1 探针、H2 4.6 GHz',URL),
        (PEC,'P2-v2 独立 PEC 模态求积','实对称 Galerkin 矩与复端口仿真',
         '三种几何九条件，另两组各 18 个独立随机材料，重复测量不增加样本数','Q=500，16 端口或 4 主动 24 时隙，六频，26/34/70/114 模',
         '公开复算包','各自 legal 中的 data','完整端口、逐码、公共参考拼接、盲测和截断敏感性',
         '.artifacts/'+NAME+'/cavity',PATH+'/cavity','FREEZE_ZH.md','各组 vault 或 offline，H1 双探针，H2 4.23 GHz',URL)])
    add(hb/'OBSERVATIONS.csv',obs,2)
    # Only this study's paired 114-mode data gained a subsequent training contract.
    registry=hb/'OBSERVATIONS.csv'
    with registry.open('r',newline='') as f:old=f.readlines()
    new=[]
    for line in old:
        if line.startswith(PEC+',') and ',depth/' in line and '增加内部模态的敏感性' in line:
            line=line.replace('_n32_k114_train,mesh_only,','_n32_k114_train,fit,')
            line=line.replace('_n32_k114_h1,sensitivity,','_n32_k114_h1,held,')
            line=line.replace('_n32_k114_h2,sensitivity,','_n32_k114_h2,held,')
            line=line.replace('增加内部模态的敏感性','114 模先作跨阶敏感性，后独立重拟合。70 模为同阶压力测试')
        new.append(line)
    if new!=old:
        with registry.open('w',newline='') as f:f.writelines(new)
    spec=[
        ('aa','run','Colab L4','材料复移位和受保护块 Anderson','波坐标与原方程同时检查，含初始化','wave/anderson.py'),
        ('gcr','run','Colab L4','DR 右预条件器与块 GCR','原电流残差，16 列，独立计时','wave/accelerate.py'),
        ('collect','solve','Colab CPU','独立 24³、32³ Galerkin 三维观测','18 列原方程和网格差','acquisition/collect.py'),
        ('open','Problem','Colab L4','Soft-Wave 和 Port-Wave，形态先验对照','180 s 主时限，混合精度、原波审计','synthetic/search.py'),
        ('pec','Job','Colab CPU','虚拟耗散及同日程无耗散，模态 CIE','90 s，逐试探原波审计，单线程','cavity/fit.py'),
        ('cover','Cover.decode','Colab CPU','GF(4) 主动四口共现和完整网络恢复','20+4 时隙，原码评价','cavity/cover.py'),
        ('replication','TVFit','Colab CPU','12³ 直接拟合，TV 与精确软状态消元','四口覆盖，未投影材料和体积主终点，90 s','cavity/replication_fit.py'),
        ('no_load','main','CPU','任意被动参考的谱半径下界','精确整数检验 36 组不等式','cavity/no_load.py'),
        ('fresnel','batch','Colab T4','Fresnel 实测软电流 Schur 消元与波反馈','210 s，同初值，带外 TP 独立计分','fresnel/campaign.py')]
    add(hb/'OPERATORS.csv',[('pm_p2_v2_'+a+'_20261212',b,c,d,e,PATH+'/'+f,PATH+'/'+f) for a,b,c,d,e,f in spec])
    for name,txt in [
       ('README.md',f'开放域用 {FAMILY}，Q=500 闭腔用 {PEC}。每件有独立的训练、探针和带外 ID。随机两组各 18 件分列。实测沿用 fresnel3d_iop2009_pp13_tp5_20261208。'),
       ('OPERATORS_ZH.md','端口变换须同时作用于观测与预测。pm_p2_v2_cover_20261212 依赖统一被动参考和端口对共现。反演估计回到原物理波选取。pm_p2_v2_no_load_20261212 可独立检验含混合材料的暗模频带。'),
       ('BASELINES_AND_ERRATA_ZH.md','P2-v2 合成开发首版的行优先复权右乘遗漏转置，开发第一轮两条软波臂仅留作错误记录。实增广核对后修正。完整端口块 Krylov 可能保持子空间不变。Fresnel 旧 CIE-I 计时含大量逐列回退，区分阶段、原波复核与固定材料谱。')]:
        f=hb/name
        if MARK not in f.read_text():
            with f.open('a',encoding='utf8') as fp:
                fp.write(f'\n\n{MARK}\n## 高对比三维与端口耗散 P2-v2\n\n{txt} [报告](../{NAME}/index.html) · [证明](../{NAME}/theory.html) · [复算](../{NAME}/handoff.html)\n')
    if html:
        site=root/'research/index.html'
        src=site.read_text()
        pivot='<!-- PM_P2_SPECTRAL_20261212 -->'
        if MARK not in src:
            assert pivot in src
            card=MARK+f'<section class="card"><h2>端口耗散怎样改变强散射反演</h2><p>P2-v2。任意被动终端的谱半径下界、四口拼接、两组独立闭腔新材料与三维开放域和实测盲测。</p><p><a href="{NAME}/">中文报告</a> · <a href="{NAME}/theory.html">定理与反例</a> · <a href="{NAME}/explorer.html">交互相图</a> · <a href="{NAME}/atlas.html">切面对照</a> · <a href="{NAME}/handoff.html">复算入口</a></p></section>\n'
            site.write_text(src.replace(pivot,card+pivot,1))
        h=importlib.util.spec_from_file_location('handbook_site',hb/'render_site.py')
        r=importlib.util.module_from_spec(h);h.loader.exec_module(r)
        # Extract only this study's entries. The site also contains hand-edited
        # anchors and articles owned by other studies.
        generated={}
        r.write_page=lambda page,title,body,source:generated.update({page:body})
        r.main()
        for key in ('index.html','operators.html','errata.html','catalog.html'):
            page=hb/key
            original=page.read_text()
            if MARK in original:continue
            if key=='catalog.html':
                group=[line for line in generated[key].splitlines() if line.startswith('<article data-entry><h3><code>pm_p2_v2_')]
                assert len(group)==11
                for pivot,entries in [('<h2>算子与实现入口</h2>',group[:2]),('<script>const rows=',group[2:])]:
                    assert pivot in original
                    original=original.replace(pivot,MARK+'\n'+'\n'.join(entries)+'\n'+pivot,1)
            else:
                body=generated[key].split(MARK,1)[1].strip()
                assert body.startswith('<h2') and NAME in body
                body=body.split('</p>',1)[0]+'</p>'
                assert '</main>' in original
                original=original.replace('</main>',MARK+'\n'+body+'\n</main>',1)
            page.write_text(original)
    print(len(obs),'observation identifiers registered')
if __name__=='__main__':run(Path(sys.argv[1]),'--site' in sys.argv)

