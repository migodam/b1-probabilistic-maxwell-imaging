"""Index the physical data, keeping distinct material counts and observation IDs."""
from pathlib import Path
import argparse,csv,json
import markdown
import numpy as np
HERE=Path(__file__).resolve().parent
SLUG=HERE.name
STEM='research/'+SLUG
TAG='paper-b-pltcm-robust-20261213'
MARK='<!-- PAPER_B_PLTCM_20261213 -->'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
SITE='https://migodam.github.io/b1-probabilistic-maxwell-imaging/'+STEM+'/'
FAM={k:'pb_review_'+k+'_20261213' for k in ('new','confirm','assembly')}
def catalog():
    out=[]
    raw=list(csv.DictReader((HERE/'data/samples.csv').open()))
    for r in raw:
        k,n,i=r['key'],r['arm'],r['id'];j=int(i.split('_')[-1])-1
        level='16to8' if k in ('new','confirm') else '8to8'
        if level=='16to8':src=HERE/f'data/legal/{k}/{n}.npz';idx=j;ns=8
        else:src=HERE/f'data/legal/{k}/{n}/{j+1:02d}.npz';idx=0;ns=1
        with np.load(src) as f:assert f['y'].shape==(ns,4,20,10)
        tag=f'{n}/{k}/{level}/2700-3000-3150-3500_K20'
        out.append([FAM.get(k,FAM['assembly']),i,f'{i}/paperB/{tag}/fit',tag+' fit',src.relative_to(HERE).as_posix(),f'y[{idx}]，已扣空主动波。硬件对照及软加权共享同一带噪数据。'])
    for r in csv.DictReader((HERE/'data/transfer/samples.csv').open()):
        if not r['arm'].endswith('_E'):continue
        i=r['id'];n=r['arm'].split('_')[0];j=int(i.split('_')[-1])
        src=HERE/f'data/transfer/legal/{n}/{j:02d}.npz'
        with np.load(src) as f:assert f['y'].shape==(1,4,20,10)
        tag=f'{n}/lot16/{j}/2700-3000-3150-3500_K20'
        out.append(['pb_tangent_assemblies_20261213',i,f'{i}/paperB/{tag}/fit',tag+' fit',src.relative_to(HERE).as_posix(),'y[0]，与原确认装配方向配对，重做双配平，供两种权重使用。'])
    for src in ['pairs/data/observations.csv','pairs/data/additional_observations.csv','projection/data/lots/observations.csv']:
        for row in csv.DictReader((HERE/src).open()):out.append(list(row.values()))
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
    for k,items,context in [
      ('new','tap13_01 至 08，沿用首批八件','16³ 到 8³ 布阵重放，重新选码双配平'),
      ('confirm','confirm13_01 至 08，沿用第二批八件','16³ 到 8³ 再比较五种布阵，已曝光'),
      ('assembly','tap13_01 至 08，八个装配方向','8³ 到 8³，同一装配方向与同一材料配对，跨幅度复用')]:
        cohorts.append([FAM[k],'Huijie Zheng 项目 Pillar 2 既有材料，Inv_SLAM 新生成设备波，材料均已曝光','静态闭腔 RWG–VIE 模拟',items,
          '四频各 20 码，S1 公共 3 GHz 八口、3.6 GHz 十二口留出',REPO+'/releases/tag/'+TAG,
          'legal 中 y、标称装置与已知校准球。真装配和留出仅评分',context,STEM,STEM,'OBSERVATION_ZH.md','score_b.py',SITE])
    cohorts.extend([
      ['pb_tangent_assemblies_20261213','Inv_SLAM 新装配与原确认批已曝光材料','16³ 到 8³，母计划 S2 与六种双配平阵列','confirm13_01 至 08，各配一台新装配','四频主动扣空，120 列误差，冻结残差切换',REPO+'/releases/tag/'+TAG,'带噪 y、标称阵列与标定球','8 个模拟装配方向，材料和装配难度不能分离',STEM,STEM,'projection/CHECKPOINT_ZH.md','projection/lots_score.py',SITE+'projection/'],
      ['paper_b_finite_pairs_20261213','Inv_SLAM 构造与寻优，全部已曝光','有限差分双端材料','17 对构造，170 个配对视图','四频固定码与全码 Gaussian 二选一',REPO+'/releases/tag/'+TAG,'机制诊断，已知两端 Maxwell 模型','相同材料间距，网格与读出算配对',STEM,STEM,'pairs/FREEZE_ZH.md','pairs/verify.py',SITE+'pairs/']])
    append('COHORTS.csv','dataset',cohorts)
    views=catalog();append('OBSERVATIONS.csv','observation_id',views)
    ops=[('geometry','sample / promote','静态带阵布置与双回波选码','128 套加 3 个参照，17 个入选','promote.py'),
         ('interval','Bernstein / binary','独立连续电抗的整数多项式证书','限定 4 个被动口的 3.15 GHz 模型','bounds/continuum.py'),
         ('joint','profile / solve','全码迹上界，共享 120 个误差方向','标定球局部，硬消元 S1 至多 48','joint_bound.py'),
         ('pair','search / transfer','固定材料差异的全波判别','已找到的难例给出最坏情形上界','pairs/search.py'),
         ('tangent','Weighted','含扣空导数的硬投影和方差软化','标称损失必须同报','projection/fit.py'),
         ('fit','fit_batch / calc','交叉硬件选型与同波反演','保留 48 次和触顶延长','cross_fit.py')]
    append('OPERATORS.csv','operator',[['pb_pltcm_'+a+'_20261213',b,'M4 CPU 单线程 BLAS',c,d,STEM+'/'+e,STEM+'/'+e] for a,b,c,d,e in ops])
    links=f' [主文](../{SLUG}/index.html) · [逐件体视图](../{SLUG}/explore.html) · [复现](../{SLUG}/handoff.html)'
    notes=[('README.md','index.html','Paper B　静态天线、可检秩与加工误差',f'五个数据族共 {len(views)} 条视图。沿用原 16 件公开材料，另有 17 对构造，不累加重复条件。'),
           ('OPERATORS_ZH.md','operators.html','Paper B　全码上限与误差切空间','固定设备的装配误差跨频、跨码共享。消去这组未知参数后，原 S1 标定球局部最多 48，原 S2 可达 63。另有离散跨腔与连续调谐证书。'),
           ('BASELINES_AND_ERRATA_ZH.md','errata.html','Paper B　控制组和频率定义','式 (17) 纸面 H 在 3 GHz，旧实现四频，历史赢家不同。S1 空场每频 20 上界 45，频间可重分配时为 47。B2 更换分解后重算，B1 纠正 D、E 标签并保留初版。双配平不保证未知介质等回波。')]

    for md,ht,title,body in notes:
        block='## '+title+'\n\n'+body+links
        p=hb/md
        if MARK not in p.read_text():
            with p.open('a') as f:f.write('\n\n'+MARK+'\n\n'+block+'\n')
        p=hb/ht
        if p.exists() and MARK not in p.read_text():
            s=p.read_text();assert '</main>' in s
            p.write_text(s.replace('</main>','\n'+MARK+'\n'+markdown.markdown(block).replace('<h2>','<h2 id="paper-b-pltcm">',1)+'</main>',1))
    p=hb/'catalog.html'
    if p.exists() and MARK not in p.read_text():
        s=p.read_text();loc=s.index('<h2>算子与实现入口</h2>')
        cards=MARK+'\n'+''.join(f'<article data-entry><h3><code>{q[0]}</code> · {q[3]}</h3><p>{q[1]} · {q[2]}</p><p>{q[4]}</p><p>在线输入　{q[6]}<br>实验用途　{q[7]}</p><a href="{q[-1]}">原始来源</a></article>\n' for q in cohorts)
        s=s[:loc]+cards+s[loc:]
        loc=s.index('<script>const rows=')
        op=''.join(f'<article data-entry><h3><code>pb_pltcm_{a}_20261213</code> · M4 单线程 BLAS</h3><p><code>{b}</code></p><p>{c}。{d}</p><a href="{REPO}/blob/{TAG}/{STEM}/{e}">源码</a></article>\n' for a,b,c,d,e in ops)
        p.write_text(s[:loc]+op+s[loc:])
    p=root/'research/index.html'
    if p.exists() and MARK not in p.read_text():
        s=p.read_text();loc=s.index('<main>')+len('<main>')
        card=MARK+f'\n<section class="card"><h2>Paper B · 把装配误差纳入可检测材料秩上界</h2><p>在标定球处消去共同装配误差后，对称腔最多 48 个方向，非对称腔实得 63。随机错高倾斜也能突破空场旧上限，细尺度材料仍有难分对。</p><p><a href="{SLUG}/">中文报告</a> · <a href="{SLUG}/review.html">方法整理</a> · <a href="{SLUG}/theory.html">理论</a> · <a href="{SLUG}/explore.html">逐件切片与复波</a> · <a href="{SLUG}/handoff.html">数据与复现</a></p></section>\n'
        p.write_text(s[:loc]+card+s[loc:])
    print(len(views),'paired observations, 5 cohorts, 6 operators')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,nargs='?')
    root=parser.parse_args().root
    if root:register(root)
    else:print(len(catalog()))

