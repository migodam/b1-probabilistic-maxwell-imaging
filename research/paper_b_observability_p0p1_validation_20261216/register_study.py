"""Append only these study identifiers. Never replace a pre-existing catalog."""
from study import *
from html import escape
K=HOME.name
FAM='pb_observability_20261216'
FIELD='pb_field_20261216'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
REL=REPO+'/releases/tag/paper-b-observability-20261216'
SITE='https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/'+K+'/'
STEM='research/'+K
MARK='<!-- PaperB_observability_20261216 -->'
def catalog():
    rows=[]
    def add(fam,id,suffix,ver,source,note):
        assert (WORK/source).is_file(),source
        rows.append(dict(dataset=fam,object_id=id,observation_id=id+'/'+suffix,version=ver,path='.artifacts/'+K+'/'+source,parent_or_note=note))
    for n,a in cases():
        p=legal(n,a);assert np.load(p)['y'].shape==(10,4,20,10)
        for i in range(10):
            sid=f'pb16_target_{i+1:02}'
            add(FAM,sid,f'{label(n)}/assembly{a:02}/16to8/2700-3000-3150-3500_K20/fit','differential active four-port',str(p.relative_to(WORK)),
                f'y[{i}]，每频20码，装配00为标称，跨布局同噪声。'+('无源两阶段共用此读数。' if n=='S1' else ''))
    for j in range(10):
        for k,s in [('H','3000_hidden8'),('O','3600_full12')]:
            add(FAM,f'pb16_target_{j+1:02}',f'S1/nominal/{s}/offline','noiseless '+k,'held/reference.npz',f'{k}[{j}]，评分专用。')
    for p in sorted((WORK/'em').glob('S?_*.npz')):
        n,l,f,b=p.stem.split('_');id='pb_reference_'+('sphere' if b.startswith('sphere') else 'empty')
        add(FIELD,id,f'{n}/{l}/{f}/{b}/ports','field model '+l,'em/'+p.name,'静态参考体，独立场解。球在两种体积分辨率下为同一对象。')
    assert len({r['observation_id'] for r in rows})==len(rows)==940
    record('observations.csv',rows)
    return rows
def register(root):
    hb=root/'research/experiment_handbook'
    def append(name,field,rows):
        p=hb/name
        with p.open(newline='') as f:
            a=csv.DictReader(f);have={r[field] for r in a};cols=a.fieldnames;idx=cols.index(field)
        with p.open('a',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            for r in rows:
                assert len(r)==len(cols)
                if r[idx] not in have:w.writerow(r);have.add(r[idx])
    fams=[[FAM,'Huijie Zheng 项目，Inv_SLAM 本轮新生成，现已评分曝光','16³ 三维 RWG–VSIE 闭腔真值到 8³ 反演','10 件新材料、10 台模拟装配，全交叉及标称','四频各 20 码，标称八布局，偏差六布局，两阶段与 S1 共波',REL,'差分带噪 y、标称模型与标定球导数','目标和装配分别重抽。H、O 与装配仅用于离线。',STEM,STEM,'FREEZE_ZH.md','evaluate.py',SITE],
        [FIELD,'Inv_SLAM 重算原论文几何与标定球，参考体已曝光','四面体边元腔和片电流','空腔和一个标定球，多层网格及两种球体积分辨率','S1 与 S2 的十二口及微分，十种场离散，四频',REL,'静态几何、标定球和原时序','不新增盲测件。S1 采用半域，绝对谱未收敛。',STEM,STEM,'em/EM_ZH.md','all_states.py',SITE+'em/']]
    ops=[('edge','System.solve','贴体三维边元与面电流耦合','标定球和空腔，逐频时间','em/em_fem.py'),
         ('charge','corrections','逐带局部静电误差诊断','几何计算，未对波形拟合','charge.py'),
         ('dual','optimize','共享装配误差消元上界混合','每频 6561 态，双精度','joint_search.py'),
         ('solve','series','统一初值与原波切换','保留全部触顶与重复计算','estimate.py'),
         ('score','summary','材料与装配交叉重抽','10 个独立材料，十台装配','analysis_tables.py')]
    append('COHORTS.csv','dataset',fams)
    append('OBSERVATIONS.csv','observation_id',[list(r.values())for r in cb.csvread(DATA/'observations.csv')])
    append('OPERATORS.csv','operator',[['pb16_'+k,fn,'Apple M4 CPU',method,why,STEM+'/'+p,STEM+'/'+p] for k,fn,method,why,p in ops])
    for md,ht,title,detail in [('README.md','index.html','Paper B　边元复核与十件盲测','新材料和装配各十个，另列已知球与空场的独立三维求解。'),
       ('OPERATORS_ZH.md','operators.html','Paper B　全码秩与共享装配误差','加密增强边元在校准球消元后，S2 为 67，S1 上限 57。双标定功率单侧压低后为 58。'),
       ('BASELINES_AND_ERRATA_ZH.md','errata.html','Paper B　时序和初值','同一 S2 早期时序与共同候选池时序的球秩分别为 77、76。两者消元后均为 63。独立场的双回波等式失配，绝对谱尚未收敛。G3 逐频改善，四口虚拟阻尼未恢复。')]:
        a=hb/md;b=hb/ht
        if MARK not in a.read_text():
            with a.open('a') as f:f.write(f'\n\n{MARK}\n## {title}\n\n{detail} [研究结果](../{K}/index.html) · [复现](../{K}/handoff.html)\n')
        if b.exists() and MARK not in b.read_text():
            x=b.read_text();assert '</main>' in x
            b.write_text(x.replace('</main>',f'{MARK}\n<h2 id="pb16">{title}</h2><p>{detail} <a href="../{K}/">研究结果</a> · <a href="../{K}/handoff.html">复现</a></p>\n</main>',1))
    b=hb/'catalog.html'
    if b.is_file() and MARK not in b.read_text():
        x=b.read_text();idx=x.index('<h2>算子与实现入口</h2>')
        y=MARK+'\n'+''.join(f'<article data-entry><h3><code>{f[0]}</code> · {f[3]}</h3><p>{f[1]} · {f[2]}</p><p>{f[4]}。{f[7]}</p><a href="{f[-1]}">研究结果</a></article>\n' for f in fams)
        x=x[:idx]+y+x[idx:];idx=x.index('<script>const rows=')
        y=''.join(f'<article data-entry><h3><code>pb16_{k}</code> · {fn}</h3><p>{method}。{why}</p><a href="{REPO}/blob/paper-b-observability-20261216/{STEM}/{p}">源码</a></article>\n' for k,fn,method,why,p in ops)
        b.write_text(x[:idx]+y+x[idx:])
    b=root/'research/index.html'
    if b.exists() and MARK not in b.read_text():
        x=b.read_text();idx=x.index('<main>')+len('<main>')
        y=MARK+f'<section class="card"><h2>Paper B · 非对称腔能多看见哪些材料变化？</h2><p>边元重算消去装配误差后，S2 为 67，S1 至多 57。绝对谱偏差仍大。十件盲测中逐频累进救回 G3 零点失败。</p><p><a href="{K}/">中文报告</a> · <a href="{K}/em/">场解</a> · <a href="{K}/tables.html">逐件结果</a> · <a href="{K}/explore.html">三维和复波</a> · <a href="{K}/handoff.html">复现</a></p></section>\n'
        b.write_text(x[:idx]+y+x[idx:])
if __name__=='__main__':
    if len(sys.argv)>1:register(Path(sys.argv[1]))
    else:print(len(catalog()))
