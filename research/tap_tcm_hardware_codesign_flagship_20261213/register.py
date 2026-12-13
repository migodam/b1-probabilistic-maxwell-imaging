"""Idempotent observation-level and handbook registration."""
from pathlib import Path
import argparse,csv,json
import markdown
import numpy as np
HERE=Path(__file__).resolve().parent
SLUG=HERE.name
STEM='research/'+SLUG
TAG='tap-tcm-hardware-codesign-20261213'
MARK='<!-- TAP_TCM_20261213 -->'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
SITE='https://migodam.github.io/b1-probabilistic-maxwell-imaging/'+STEM+'/'
FAM={k:'tap_tcm_'+k+'_20261213' for k in ('old','new','confirm','star')}
def catalog():
    out=[]
    meta=list(csv.DictReader((HERE/'data/specimens.csv').open()))
    for src in sorted((HERE/'data/legal').glob('S*.npz')):
        a,e,c=src.stem.split('_')
        ids=[r['id'] for r in meta if r['cohort']==c]
        with np.load(src) as v:assert v['y'].shape==(len(ids),4,20,10)
        tag=f'{a}/{e}/{c}/2700-3000-3150-3500_K20'
        for j,i in enumerate(ids):
            out.append([FAM[c],i,f'{i}/pillar2/{tag}/fit',tag+' fit',src.relative_to(HERE).as_posix(),f'y[{j}]，已扣空主动波。S3 用 S2 金属。VV 复用 S1。标定表单独给出。'])
    for src in sorted((HERE/'data/offline').glob('hold_*.npz')):
        _,a,e,c=src.stem.split('_')
        ids=[r['id'] for r in meta if r['cohort']==c]
        for code,role,n in [('H','3000_8',36),('O','3600_12',78)]:
            with np.load(src) as v:assert v[code].shape==(len(ids),n)
            for j,i in enumerate(ids):
                out.append([FAM[c],i,f'{i}/pillar2/{a}/{e}/{c}/{role}/hold',a+' '+e+' '+role+' hold',src.relative_to(HERE).as_posix(),
                    f'{code}[{j}] 参考和 {code}_obs[{j}] 独立噪声。只供评分。S2 与 S3 共金属，S1 主网同时作共同任务。'])
    for r in csv.DictReader((HERE/'surface/data/observations.csv').open()):out.append(list(r.values()))
    assert len(set(r[2] for r in out))==len(out)
    with (HERE/'data/observations.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['dataset','object_id','observation_id','version','path','parent_or_note'])
        for r in out:
            assert (HERE/r[4]).is_file()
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
    cohorts=[]
    for k,origin,items,context in [
      ('new','Inv_SLAM 本轮首批新合成。主结果解封后用作补充开发','tap13_01 至 08，四族各二件','8³ 主反演，16³ 参考。工差、电路、网格属于配对干预'),
      ('confirm','Inv_SLAM 同分布新抽样，几何补充独立确认，现已曝光','confirm13_01 至 08，四族各二件','自由网格与锁定超椭球先验并列，禁止用留出选解'),
      ('old','Zheng Huijie 项目，Inv_SLAM 20261209 生成，已曝光','六件 pmpc09_3d_01 至 06','历史重放，12³ 参考，24 和 48 次评估')]:
        cohorts.append([FAM[k],origin,'静态闭腔 RWG–VIE 合成',items,'四频 20 码，3 GHz 八口与 3.6 GHz 十二口留出',REPO+'/releases/tag/'+TAG,
          'legal 中 y、空场、已知装置和标准件。offline 仅生成与评分',context,STEM,STEM,'CONFIRM_ZH.md' if k=='confirm' else 'FREEZE_ZH.md','score.py',SITE])
    cohorts.append([FAM['star'],'Inv_SLAM P6-v2 原有星形材料，复用噪声方向','闭腔 PMCHWT 与 FFT-VIE 互验','p6v2_star_01 至 06，已曝光',
      '同一金属下分段均匀表面与体积反演',REPO+'/releases/tag/'+TAG,'surface/legal 限定字段，offline 仅评分','按材料配对，另对照被动点源校准',
      STEM,STEM,'surface/FREEZE_ZH.md','surface/verify.py',SITE+'surface/'])
    append('COHORTS.csv','dataset',cohorts)
    views=catalog();append('OBSERVATIONS.csv','observation_id',views)
    ops=[('array','states / first / drive','离散有耗三态，有限带与静态路由','四频共同标定，传输损耗另计','hardware.py'),
        ('modes','dual / ceiling','材料秩迹上界与奇子空间','只在相应线性化及白化下成立','modal/dual.py'),
        ('limits','binary / constrained','全态三态增量与等回波幅度上界','不得迁移旧开域的 1.049','ceilings/constrained.py'),
        ('inverse','Raw / solve','全波非负反演与协方差估网基线','仅主动带噪输入','invert.py'),
        ('circuit','bank / config','公共电感前置的并联三支路','含关态电容的事后补充','split.py'),
        ('surface','fit / closure','非球 PMCHWT、FFT-VIE 与点源校准','已曝光六件与独立物理复算','surface/fit.py'),
        ('shape','sieve','几何界面补充与主动原波选解','首批事后，确认批预冻结','shape/sieve.py')]
    append('OPERATORS.csv','operator',[['tap_tcm_'+a+'_20261213',b,'M4 CPU 单线程 BLAS',c,d,STEM+'/'+e,STEM+'/'+e] for a,b,c,d,e in ops])
    links=f'[主文](../{SLUG}/index.html) · [切片](../{SLUG}/explore.html) · [复现](../{SLUG}/handoff.html)'
    notes=[('README.md','index.html','Pillar 2　静态天线几何与可检材料秩',f'查 tap_tcm_ 前缀及 20261213 后缀。四组材料分列，{len(views)} 条观测视图。'),
           ('OPERATORS_ZH.md','operators.html','Pillar 2　有耗三态、特征模与端口换接','可检秩用指定材料尺度及噪声白化。离散三支路、反馈上界、几何先验及表面复核均有独立入口。'),
           ('BASELINES_AND_ERRATA_ZH.md','errata.html','Pillar 2　校准与验证条件','S1 每频 20 码的空场秩上限 45，S2、S3 各 67。两批主图像与清洁双波各 3/8。换接增益不能从旧开域倍率外推。VV 初版校准干预的估网和反演空网络不一致，五组重算，留档 data/errata。主盲测无此问题。')]

    for md,ht,title,body in notes:
        block='## '+title+'\n\n'+body+links
        p=hb/md
        if MARK not in p.read_text():
            with p.open('a') as f:f.write('\n\n'+MARK+'\n\n'+block+'\n')
        p=hb/ht
        if p.exists() and MARK not in p.read_text():
            s=p.read_text();assert '</main>' in s
            p.write_text(s.replace('</main>','\n'+MARK+'\n'+markdown.markdown(block).replace('<h2>','<h2 id="tap-tcm-pillar2">',1)+'</main>',1))
    p=hb/'catalog.html'
    if p.exists() and MARK not in p.read_text():
        s=p.read_text();loc=s.index('<h2>算子与实现入口</h2>')
        cards=MARK+'\n'+''.join(f'<article data-entry><h3><code>{q[0]}</code> · {q[3]}</h3><p>{q[1]} · {q[2]}</p><p>{q[4]}</p><p>在线输入　{q[6]}<br>实验用途　{q[7]}</p><a href="{q[-1]}">原始来源</a></article>\n' for q in cohorts)
        s=s[:loc]+cards+s[loc:]
        loc=s.index('<script>const rows=')
        op=''.join(f'<article data-entry><h3><code>tap_tcm_{a}_20261213</code> · M4 单线程 BLAS</h3><p><code>{b}</code></p><p>{c}。{d}</p><a href="{REPO}/blob/{TAG}/{STEM}/{e}">源码</a></article>\n' for a,b,c,d,e in ops)
        p.write_text(s[:loc]+op+s[loc:])
    p=root/'research/index.html'
    if p.exists() and MARK not in p.read_text():
        s=p.read_text();loc=s.index('<main>')+len('<main>')
        card=MARK+f'\n<section class="card"><h2>Port–Maxwell · 静态天线几何能突破原腔可检材料秩上界</h2><p>原腔最多 45 个方向，新静态布局达到 67 个。两批八件的图像与留出波联合判据各通过三件。换接插损、加工公差与近场点源分别验算。</p><p><a href="{SLUG}/">中文报告</a> · <a href="{SLUG}/theory.html">理论</a> · <a href="{SLUG}/explore.html">逐件切片与复波</a> · <a href="{SLUG}/handoff.html">数据与复现</a></p></section>\n'
        p.write_text(s[:loc]+card+s[loc:])
    print(len(views),'paired observations, 4 cohorts, 7 operators')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,nargs='?')
    root=parser.parse_args().root
    if root:register(root)
    else:print(len(catalog()))

