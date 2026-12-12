"""Append-only project index for the magnetic and dielectric branches."""
from pathlib import Path
import argparse,csv,json
from html import escape
import markdown
import numpy as np
HERE=Path(__file__).resolve().parent
SLUG=HERE.name
STEM='research/'+SLUG
TAG='pm-ext-p6-v2-mom-tcm-codesign-20261212'
MARK='<!-- PM_P6V2_TCM_20261212 -->'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
SITE='https://migodam.github.io/b1-probabilistic-maxwell-imaging/'+STEM+'/'
FAMILY='pm_p6v2_tcm_20261212'
STAR='pm_p6v2_star_20261212'
def catalog():
    out=[]
    names=np.load(HERE/'kernel/data/parents.npz')['objects']
    for p in sorted((HERE/'data/runs').glob('*/acquire.json')):
        s=json.loads(p.read_text());c=s['cfg']
        d=p.parent.relative_to(HERE);base=p.parent.name
        tones='-'.join(f'{f:g}' for f in c['fs'])
        v=f"{base}/{tones}GHz_k20_{c.get('metal','main')}_s{s['noise']}"
        for part,filename,field,role in [
                ('fit','legal','y','带噪主动上三角，在线仅本字段、空场及已知配置'),
                ('held','offline','h','匹配八口各频，h0 为空场，仅评分'),
                ('out','oob','s','3.6 GHz 十二口匹配留出，s0 为空场，仅评分')]:
            f=d/(filename+'.npz')
            with np.load(HERE/f) as a:assert len(a[field])==6
            for i,obj in enumerate(names):
                out.append([FAMILY,obj,f'{obj}/p6v2/{v}/{part}',v+' '+part,str(f),f'{field}[{i}] {role}。C 中 reach、detail 重放 joint，不计新样本。'])
    for r in csv.DictReader((HERE/'diagnosis/results/inputs.csv').open()):
        path,field=r['path'].split(':')
        out.append([FAMILY,r['object'],r['id'],r['role'],'diagnosis/results/'+path,field+'，反事实来源 '+r['source']])
    for r in csv.DictReader((HERE/'surface/data/observations.csv').open()):
        for field,part in [('train','fit'),('score','held')]:
            out.append([STAR,r['id'],r['id']+'/p6v2/3GHz_S8_k20/'+part,'3 GHz S8 12 口 '+part,'surface/'+r[field],
                       '仅 legal 配置及含噪波可见。offline 标签与留出离线使用。'])
    assert len(set(r[2] for r in out))==len(out)
    with (HERE/'data/observations.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['dataset','object_id','observation_id','version','path','parent_or_note'])
        for r in out:
            assert (HERE/r[4]).exists()
            w.writerow(r)
    return out
def register(root):
    hb=root/'research/experiment_handbook'
    def append(filename,key,values):
        p=hb/filename
        with p.open(newline='') as f:
            reader=csv.DictReader(f)
            have={r[key] for r in reader};index=reader.fieldnames.index(key);size=len(reader.fieldnames)
        with p.open('a',newline='') as f:
            writer=csv.writer(f,lineterminator='\n')
            for row in values:
                assert len(row)==size
                if row[index] not in have:writer.writerow(row)
    cohorts=[[FAMILY,'Zheng Huijie 项目源材料由 Inv_SLAM 于 20261209 生成。旧六件曝光后重用，P6-v2 生成新波','RWG–VIE 有限带闭腔合成','六件 pmpc09_3d_01 至 06。网格、频率和重复噪声配对',
        '四频主合同 2.70、3.00、3.15、3.50 GHz，每频 20 码。H3、3.6 GHz 隐藏，另有单频及三频',
        REPO+'/releases/tag/'+TAG,'legal 的 y、空场与配置，offline 及 oob 只作评分','依次开发，反演只读主动波',STEM,STEM,'FREEZE_ZH.md','verify.py',SITE],
        [STAR,'Inv_SLAM P6-v2 新生成，程序隔离后揭示','贴体光滑星形 PMCHWT 双流与 FFT-VIE','独立六件 p6v2_star_01 至 06，不和旧材料合并',
        '3 GHz，12 根近场金属带，S8 参考，四形状族、已知损耗，20 码',REPO+'/releases/tag/'+TAG,'surface/legal 做拟合，surface/offline 只作评分',
        '36 种形状尺度平移组合与连续介电实部估计',STEM,STEM,'surface/FREEZE_ZH.md','surface/verify.py',SITE+'surface/']]
    append('COHORTS.csv','dataset',cohorts)
    views=catalog();append('OBSERVATIONS.csv','observation_id',views)
    ops=[('array','Box / material / drive','带状馈口和金属盒，体积消元及功率波','金属和材料重装分列，保留绝对波','design.py'),
         ('modes','collect / aggregate','PL-TCM 逐码及跨频 ROI 材料导数，含奇偶与截断','直接和全模核验、极点另计','modal/prediction.py'),
         ('echo','exact / optimize','每频首返、球差分约束，逐码被动调谐','标定已备，声称可行改进','programmable.py'),
         ('transfer','calc_one','离线非线性路径分解，需真值','禁止用于选择解','transfer.py'),
         ('surface','piola / Surface','非球双流与近场天线双向反应','含候选库预计算和固定几何分账','surface/pmchwt.py'),
         ('fft','FFT-VIE','同几何 FFT 近场介质，移位求解','计入原算子重验','surface/fft_vie.py')]
    append('OPERATORS.csv','operator',[['pm_p6v2_'+a+'_20261212',b,'M4 CPU 单线程 BLAS',c,d,STEM+'/'+e,STEM+'/'+e]for a,b,c,d,e in ops])
    links=f'[主报告](../{SLUG}/index.html) · [切片与复波](../{SLUG}/explore.html) · [交接](../{SLUG}/handoff.html)'
    notes=[('README.md','index.html','P6-v2　有限带调位与未测波预测',f'查 {FAMILY}、{STAR}。共 {len(views)} 条观测视图。旧材料六件，独立曲面六件，分支分别判读。'),
           ('OPERATORS_ZH.md','operators.html','P6-v2　端口加载特征模、预测风险与非球双流','材料谱采用非共轭场积和实轴白化。设计用标定球约束，transfer.py 只用于离线。表面与体素按同一几何库、金属反应和读出比较。'),
           ('BASELINES_AND_ERRATA_ZH.md','errata.html','P6-v2　隐口测量任务与等回波口径','F 保留三态，T、M、R 可逐码调谐。M、R 对 F 的主合同均 6/6，对 T 为 2/6 和 5/6。保持隐藏带位置不足以保持读出。每频等空场首返与球差分，未知物体回波另列。模态早期 reconT 导出覆盖已用全模重放修复，旧值保留。曲面评分的复噪声断言已校正，拟合和选型不受影响。')]
    for md,ht,title,body in notes:
        block='## '+title+'\n\n'+body+links
        p=hb/md
        if MARK not in p.read_text():
            with p.open('a') as f:f.write('\n\n'+MARK+'\n\n'+block+'\n')
        p=hb/ht
        if p.exists() and MARK not in p.read_text():
            s=p.read_text();assert '</main>' in s
            p.write_text(s.replace('</main>','\n'+MARK+'\n'+markdown.markdown(block).replace('<h2>','<h2 id="pm-p6v2">',1)+'</main>',1))
    p=hb/'catalog.html'
    if p.exists() and MARK not in p.read_text():
        s=p.read_text();loc=s.index('<h2>算子与实现入口</h2>')
        cards=MARK+'\n'+''.join(f'<article data-entry><h3><code>{q[0]}</code> · {q[3]}</h3><p>{q[1]} · {q[2]}</p><p>{q[4]}</p><p>在线输入　{q[6]}<br>实验用途　{q[7]}</p><a href="{q[-1]}">原始来源</a></article>\n' for q in cohorts)
        s=s[:loc]+cards+s[loc:]
        loc=s.index('<script>const rows=')
        op=''.join(f'<article data-entry><h3><code>pm_p6v2_{a}_20261212</code> · M4 单线程 BLAS</h3><p><code>{b}</code></p><p>{c}。{d}</p><a href="{REPO}/blob/{TAG}/{STEM}/{e}">源码</a></article>\n' for a,b,c,d,e in ops)
        p.write_text(s[:loc]+op+s[loc:])
    p=root/'research/index.html'
    if p.exists() and MARK not in p.read_text():
        s=p.read_text();loc=s.index('<main>')+len('<main>')
        card=MARK+f'\n<section class="card"><h2>Port–Maxwell P6-v2 · 材料与隐藏口能否同时改善</h2><p>在四频双回波约束下，有限带调位使主动秩从 33 提升至 85。六件相对原三态均四项改善，对同样可编程的原腔为 2 件，加正交转角后为 5 件。</p><p><a href="{SLUG}/">中文报告</a> · <a href="{SLUG}/theory.html">理论</a> · <a href="{SLUG}/explore.html">逐件切片与复波</a> · <a href="{SLUG}/handoff.html">数据与复现</a></p></section>\n'
        p.write_text(s[:loc]+card+s[loc:])
    print(len(views),'paired observations, 2 cohorts, 6 operators')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,nargs='?')
    root=parser.parse_args().root
    if root:register(root)
    else:print(len(catalog()))

