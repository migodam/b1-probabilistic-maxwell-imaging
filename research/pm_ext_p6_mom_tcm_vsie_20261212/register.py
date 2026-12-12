"""Append P6 entries to the existing handbook. No historical rows are replaced."""
from pathlib import Path
import argparse
import csv
HERE=Path(__file__).resolve().parent
SLUG=HERE.name
STEM='research/'+SLUG
MARKER='<!-- PM_P6_RWG_20261212 -->'
TAG='pm-ext-p6-mom-tcm-vsie-20261212'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
SITE='https://migodam.github.io/b1-probabilistic-maxwell-imaging/'+STEM+'/'
FAMILY='pm_p6_rwg_20261212'

def register(root):
    hb=root/'research'/'experiment_handbook'
    def rows(file,key,values):
        path=hb/file
        with path.open(newline='') as stream:
            reader=csv.DictReader(stream)
            old={r[key] for r in reader}
            idx=reader.fieldnames.index(key)
            size=len(reader.fieldnames)
        with path.open('a',newline='') as stream:
            out=csv.writer(stream,lineterminator='\n')
            for val in values:
                assert len(val)==size
                if val[idx] not in old:
                    out.writerow(val)
    def note(file,title,body):
        path=hb/file
        if MARKER not in path.read_text():
            with path.open('a') as out:
                out.write('\n\n'+MARKER+'\n\n## '+title+'\n\n'+body+'\n')
    rows('COHORTS.csv','dataset',[[FAMILY,
        'Zheng Huijie 项目 20261209 材料，Inv_SLAM P6 用有限金属带与 RWG–VIE 重新生成复波。旧件已曝光',
        '三维 12 端口全波仿真','六件 pmpc09_3d_01 至 06，布局和网格为配对条件',
        '3 GHz，4 发收、8 寄生、20 码。主 6³，补充 8³，逐实轴噪声 0.0002',
        REPO+'/releases/tag/'+TAG,'仅 fit 的 y、空场、码和装置参数。held 及清洁目标波只供离线评分',
        '空场主选型，标定球与 8³ 事后对照',STEM,STEM,'FREEZE_ZH.md','verify.py',SITE]])
    views=[]
    import numpy as np
    with np.load(HERE/'data/parents.npz') as a:
        names=a['objects'].tolist()
    assert len(set(names))==6
    for n,arms in [(6,('closed','open','mixed','tight','cal')),(8,('closed','mixed','cal'))]:
        for arm in arms:
            for part in ('fit','held'):
                file=arm+('_grid8' if n==8 else ('_legal' if part=='fit' else '_score'))+'.npz'
                key='y' if part=='fit' else 'held'
                with np.load(HERE/'data'/file) as a:
                    assert a[key].shape==(6,200 if part=='fit' else 36)
                    if 'ids' in a:assert a['ids'].tolist()==names
                for i,obj in enumerate(names):
                    fields=f'{key}[{i}]'
                    if part=='fit':fields+=' 含噪上三角。仅此目标字段可在线使用'
                    elif n==6:fields+=f' 清洁留出，raw[{i}] 为带噪，held_empty 为空场。仅评分'
                    else:fields+=f' 清洁留出，空场取 {arm}_score.npz 的 held_empty。仅评分'
                    version=f'n{n}_k20_3GHz'
                    kind='补充' if n==8 or arm=='cal' else '主实验'
                    views.append([FAMILY,obj,f'{obj}/p6/{arm}/{version}/{part}',
                                f'{kind} {arm} {version} {part}','data/'+file,fields+'。母材料 '+obj+'。'])
    assert len(views)==len(set(v[2] for v in views))==96
    rows('OBSERVATIONS.csv','observation_id',views)
    with (HERE/'data/observations.csv').open('w',newline='') as stream:
        out=csv.writer(stream,lineterminator='\n')
        out.writerow(['dataset','object_id','observation_id','version','path','parent_or_note'])
        out.writerows(views)
    ops=[
        ('rwg','Mesh / impedance','三角片 Galerkin EFIE，独立有序求积和场评价','PEC 球、裸腔与有限带分别计时及加密','rwg.py'),
        ('aux','run / dyadic','光滑 PEC 球上配点，内置 RWG 等效源，复远场对 Mie','两种入射与七个辅助面，另验切向残差','pec_auxiliary.py'),
        ('vsie','Chamber / material / network','表面和三分量体场消元，逐材料复用开路场并闭合 20 码','分列金属预建、在线评估与留出','engine.py'),
        ('tcm','modal_coeff / secular','含片阻与负载的广义特征模、世俗方程、域内材料谱','逐装置全模与截断，另验逐码联合块','modes.py'),
        ('pmchwt','Surface','矢量球谐 PMCHWT 双流，均匀偏心球','固定阶与六参反演分开，记录全起点','surface/pmchwt.py'),
        ('fft','Voxel / Family','三分量 FFT–VIE，逐支撑复用，原算子复核','计入预建、起点与原始状态验收','surface/volume.py'),
        ('v8','replay','旧 15 与 30 码白化、同步删模及 48 个历史端点重评分','旧求解器成本独列','legacy/replay.py')]
    rows('OPERATORS.csv','operator',[['pm_p6_'+name+'_20261212',item,'M4 CPU 单线程 BLAS',detail,pay,
          STEM+'/'+path,STEM+'/'+path] for name,item,detail,pay,path in ops])
    links=f'[中文报告](../{SLUG}/index.html) · [交互谱](../{SLUG}/explore.html) · [复现](../{SLUG}/handoff.html)'
    note('README.md','P6　加载特征模与近场材料可辨性',
         '查 '+FAMILY+' 的 96 个视图。六件已曝光材料、五套装置及加密参考。偏心球复用 pdni_mie3_20261206 的十二件。'+links)
    note('OPERATORS_ZH.md','P6　RWG–VIE、端口特征模和介质球表面双流',
         '三个主入口为 pm_p6_rwg_20261212、pm_p6_vsie_20261212 和 pm_p6_tcm_20261212。'
         '金属带用正时谐，旧腔与双流球沿用负时谐。模态正交按总实功率度量，材料谱按成像区同码收发场的非共轭乘积计算。'+links)
    note('BASELINES_AND_ERRATA_ZH.md','P6　V8 第 5.2 节与加载场归一化',
         '增加 16.35 dB 来自 30 码空场的单 PEC 面对闭腔。86 到 53 来自 15 码开发件近场对闭腔，'
         '同条件回波增加 1.464 dB，秩还含开发件网格误差地板。P6 预扫的入射端电流归一化使导数少一半，'
         '已在生成观测前修正重扫。延长预算时，标定组留出分母须用同一主动补偿的空场，已从原预测重评。'
         '两份旧表保存在 data/pre_fix。原复电流矩点源有非无源情形，另列辐射电阻配平对照。'+links)
    # Preserve other studies' hand-written URLs, anchor names and HTML.
    from html import escape
    import markdown
    for md,page in [('README.md','index.html'),('OPERATORS_ZH.md','operators.html'),
                    ('BASELINES_AND_ERRATA_ZH.md','errata.html')]:
        dst=hb/page
        if dst.is_file() and MARKER not in dst.read_text():
            block=(hb/md).read_text().split(MARKER,1)[1].split('<!--',1)[0].strip()
            block=markdown.markdown(block).replace('<h2>','<h2 id="pm-p6-rwg">',1)
            dst.write_text(dst.read_text().replace('</main>','\n'+MARKER+'\n'+block+'</main>',1))
    dst=hb/'catalog.html'
    if dst.is_file() and '<code>'+FAMILY+'</code>' not in dst.read_text():
        src=dst.read_text()
        with (hb/'COHORTS.csv').open() as stream:
            row=next(q for q in csv.DictReader(stream) if q['dataset']==FAMILY)
        article=(f'<article data-entry><h3><code>{FAMILY}</code> · {escape(row["population"])}</h3>'
                 f'<p>{escape(row["origin"])} · {escape(row["kind"])}</p><p>{escape(row["contract"])}</p>'
                 f'<p>在线输入　{escape(row["online_fields"])}<br>实验用途　{escape(row["role"])}</p>'
                 f'<a href="{SITE}">原始来源</a></article>')
        loc=src.index('<h2>算子与实现入口</h2>')
        src=src[:loc]+article+'\n'+src[loc:]
        cards=[]
        for name,item,detail,pay,path in ops:
            cards.append(f'<article data-entry><h3><code>pm_p6_{name}_20261212</code> · M4 CPU 单线程 BLAS</h3>'
                         f'<p><code>{escape(item)}</code></p><p>{escape(detail)} {escape(pay)}</p>'
                         f'<a href="{REPO}/blob/{TAG}/{STEM}/{path}">源码</a></article>')
        loc=src.index('<script>const rows=')
        dst.write_text(src[:loc]+'\n'.join(cards)+'\n'+src[loc:])
    index=root/'research/index.html'
    if index.exists() and MARKER not in index.read_text():
        src=index.read_text()
        pos=src.index('<main>')+len('<main>')
        card=MARKER+f'\n<section class="card"><h2>Port–Maxwell P6 · 加载特征模与成像域材料方向</h2><p>在相同首返回波下，内移错高的 12 根有限偶极子使可检测方向从 29 增至 67。六件材料误差降低，但留出端口预测均变差。</p><p><a href="{SLUG}/">中文报告</a> · <a href="{SLUG}/theory.html">理论与反例</a> · <a href="{SLUG}/explore.html">交互图</a> · <a href="{SLUG}/handoff.html">数据与复现</a></p></section>\n'
        index.write_text(src[:pos]+card+src[pos:])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    register(p.parse_args().root)
