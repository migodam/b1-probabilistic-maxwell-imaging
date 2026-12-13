"""Add the new observation IDs, operators and links without regenerating unrelated site pages."""
from field import *
from contract import *
import importlib.util,csv,shutil
FAMILY='p3pec13_fullwave_20261213'
TAG='tap-highq-port-damping-20261213'
URL='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/'+TAG
MARK='<!-- PILLAR3_PEC_20261213 -->'
NAME=HERE.name
PATH='research/'+NAME
def add(p,rows,col=0):
    with p.open(encoding='utf8',newline='') as f:old=list(csv.reader(f))
    known={r[col] for r in old if r}
    with p.open('a',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        for row in rows:
            assert len(row)==len(old[0])
            if row[col] not in known:
                w.writerow(row);known.add(row[col])
def entries():
    rows=[]
    prefix='.artifacts/'+NAME+'/'
    def emit(i,uid,file,version,note):
        rows.append(dict(dataset=FAMILY,object_id='pec13_i%d'%i,observation_id=uid,version=version,path=prefix+file,parent_or_note=note))
    for label in ('primary','phase'):
        with (ROOT/label/'index.csv').open() as stream:ix=list(csv.DictReader(stream))
        for r in ix:
            emit(int(r['obj']),r['id'],'obs_'+label+'/'+r['file']+'#S['+r['row']+']',label+'_S',
              'Q={q}, eps={eps}, SNR={snr}, layout={layout}, seed={seed}, locked raw training wave'.format(**r))
        shutil.copyfile(ROOT/label/'index.csv',HERE/'evidence'/(label+'_index.csv'))
    for folder in ('primary','phase','repeat','fine20','explore','meshdev','devcheck'):
        for p in sorted((ROOT/folder).glob('*.npz')):
            f=np.load(p);i=int(f['idx'])
            for tag,key in [('clean','T'),('empty','T0')]:
                uid='p3pec13_'+folder+'_'+p.stem+'_'+tag
                msg='development and exposed' if folder in ('meshdev','devcheck','explore') else 'offline only'
                emit(i,uid,folder+'/'+p.name+'#'+key,folder+'_'+tag,msg+', open receivers in last two rows, frequencies in f')
            if folder not in ('primary','phase','repeat','fine20'):continue
            for h,k in [('H1','[:-1,16:,:]'),('H2','[-1,:16,:]')]:
                emit(i,'p3pec13_'+folder+'_'+p.stem+'_'+h,folder+'/'+p.name+'#T'+k,folder+'_'+h,'never used in inversion or checkpoint selection')
    assert len(rows)==len(set(z['observation_id'] for z in rows))
    save_csv(HERE/'observations.csv',rows)
    return rows
def update(root,web):
    hb=root/'research/experiment_handbook'
    rows=entries()
    add(hb/'COHORTS.csv',[(FAMILY,'Inv_SLAM / Astra 与 Sol，2026-12-13','PEC 并矢全波有限电流口',
         '12 独立主组，4 相图模板，4 已曝光开发件','16³/8³ 主组及 12³/6³ 相图，含损耗，16+2 口',
         '公开复现包','obs_primary 或 obs_phase 中 S、f、q、snr，端口时隙表与空腔核',
         '16×16 或多隙 4×4，独立 H1、H2，零形状先验','.artifacts/'+NAME,PATH,'FORMAL_ZH.md','原生网格体积与原物理波，重复条件不增加件数',URL)])
    add(hb/'OBSERVATIONS.csv',[list(r.values()) for r in rows],2)
    spec=[('dyad','operators','Colab CPU','PEC 体积脉冲全波并矢','完整纵向自项和横向场，空腔装配单列','dyad.py'),
     ('direct','currents','Colab GPU','开路细网格再匹配','独立 LU，合成数据专用','capture.py'),
     ('step','Task.reduced','Colab L4/T4','双侧端口阻尼与电流消元','按完整端口或逐时隙求导','fast.py'),
     ('fit','series','Colab L4/T4','自由体素 DBIM、端口与两步干预','等批预算，原波残差最小选择','fit.py'),
     ('aux','solve','Colab L4/T4','三维腔 CIE-I 与 CSI','全波核，电流双精度，原波重审','tg_current.py'),
     ('replay','replay','Colab GPU','固定解开路重读及等审核次数','禁止通过留出波反选','replay.py')]
    add(hb/'OPERATORS.csv',[('p3pec13_'+a+'_20261213',b,c,d,e,PATH+'/'+f,PATH+'/'+f) for a,b,c,d,e,f in spec])
    docs=[('README.md',f'{FAMILY} 提供 12 件全波闭腔自由体素、4 件相图和单列开发数据。Q、SNR 与时隙是件内条件。'),
          ('OPERATORS_ZH.md','矩形腔并矢须含纵向场和分布自项。开路电流后匹配生成细网格真值，加载场方程反演。四口逐隙变换与满矩阵拼接后变换分列。'),
          ('BASELINES_AND_ERRATA_ZH.md','首个 PEC 模以下可有局域受迫波。馈线截止与腔本征频率分开。数据切线余弦、材料梯度余弦和非线性联合恢复需各自验证。')]
    for name,s in docs:
        p=hb/name
        if MARK not in p.read_text():
            with p.open('a') as h:h.write(f'\n\n{MARK}\n## 全波金属腔的端口阻尼与体素恢复\n\n{s} [论文](../{NAME}/index.html) · [证明](../{NAME}/theory.html) · [数据](../{NAME}/handoff.html)\n')
    if web:
        p=root/'research/index.html'
        s=p.read_text()
        if MARK not in s:
            pivot='<!-- PM_P2_V2_RESONANCE_20261212 -->'
            assert pivot in s
            card=MARK+f'<section class="card"><h2>高 Q 金属腔的虚拟端口阻尼与软电流延续</h2><p>PEC 全波并矢、自由体素和 12 件盲测。检验阻尼能翻转哪些梯度，端口覆盖怎样限制恢复。</p><p><a href="{NAME}/">实验报告</a> · <a href="{NAME}/theory.html">证明</a> · <a href="{NAME}/viewer.html">交互图册</a> · <a href="{NAME}/handoff.html">复现</a> · <a href="{URL}">数据包</a></p></section>'
            p.write_text(s.replace(pivot,card+'\n'+pivot,1))
        spec0=importlib.util.spec_from_file_location('handbook_site',hb/'render_site.py')
        r=importlib.util.module_from_spec(spec0);spec0.loader.exec_module(r)
        generated={};r.write_page=lambda page,title,body,source:generated.update({page:body});r.main()
        for key in ('index.html','operators.html','errata.html','catalog.html'):
            page=hb/key;original=page.read_text()
            if MARK in original:continue
            if key=='catalog.html':
                group=[row for row in generated[key].splitlines() if row.startswith('<article data-entry><h3><code>p3pec13_')]
                assert len(group)==1+len(spec)
                for pivot,entries0 in [('<h2>算子与实现入口</h2>',group[:1]),('<script>const rows=',group[1:])]:
                    assert pivot in original
                    original=original.replace(pivot,MARK+'\n'+'\n'.join(entries0)+'\n'+pivot,1)
            else:
                body=generated[key].split(MARK,1)[1].strip().split('</p>',1)[0]+'</p>'
                assert body.startswith('<h2') and NAME in body and '</main>' in original
                original=original.replace('</main>',MARK+'\n'+body+'\n</main>',1)
            page.write_text(original)
    print('registered',len(rows))
if __name__=='__main__':
    import shutil
    if len(sys.argv)==1:print(len(entries()))
    else:update(Path(sys.argv[1]),'--site' in sys.argv)

