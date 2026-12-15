"""Append the study to the established Maxwell catalog and research index."""
from core import *
K=ROOT.name
NAME='pb_absolute_20261216'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
TAG='paper-b-absolute-spectrum-20261216'
REL=REPO+'/releases/tag/'+TAG
SITE='https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/'+K+'/'
STEM='research/'+K
MARK='<!-- PaperB_absolute_20261216 -->'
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
    fam=[NAME,'Huijie Zheng 项目，Inv_SLAM 重算，已曝光','Paper B 金属片、腔场和介质分辨率对照',
         '同一标定球和空场，824 个矩阵工况','S1、S2，四频，16³ 标定回波和 8³ 材料微分',REL,
         '给定几何、两项标定回波与驻留','仅做数值参考，不计作新材料或盲测',STEM,STEM,'THEORY_ZH.md','verify_study.py',SITE]
    ops=[('reaction','local_one','有限片动态真空反应','近片电荷与向量势独立积分','fem/reaction.py'),
         ('overlay','replace','交替片电流基和 Whitney 迹','固定场剖分精确分片求积','fem/overlay.py'),
         ('interior','enriched','材料区梯度增强','三背景共用一次分解','quadratic.py'),
         ('time','select','双回波时间分配','记录全码可行域与严格分离方向','balance.py'),
         ('trace','scan','任意切换的材料秩上限','每个背景穷举四频 26,244 个码','certify.py')]
    append('COHORTS.csv','dataset',[fam])
    append('OBSERVATIONS.csv','observation_id',[list(r.values()) for r in csv.DictReader(open(DATA/'observations.csv'))])
    append('OPERATORS.csv','operator',[['pbabs_'+k,fn,'Apple M4 CPU',method,why,STEM+'/'+p,STEM+'/'+p] for k,fn,method,why,p in ops])
    for md,ht,title,detail in [
        ('README.md','index.html','Paper B　严格双回波下的全码秩','已曝光的空腔与标定球。最细增强边元消元后 S2 实得 61，S1 全码至多 51。'),
        ('DATASETS_ZH.md','datasets.html','Paper B　场解辨析','pb_absolute_20261216 记录 824 个矩阵工况，沿用原参考球和空场，不增加盲测件。'),
        ('OPERATORS_ZH.md','operators.html','Paper B　片反应与全码秩','固定场网格重排面电流剖分，区分近片自反应、外区色散与材料区极化。两项校准功率分别约束。'),
        ('BASELINES_AND_ERRATA_ZH.md','errata.html','Paper B　严格双回波','幅度缩小不足以证实两项等式。原剖分与材料区增强后 S2 球背景全谱差 2.90%，完整导数差 10.70%。可共用码表，驻留须另行标定。')]:
        a=hb/md;b=hb/ht
        if MARK not in a.read_text():
            with a.open('a') as f:f.write(f'\n\n{MARK}\n## {title}\n\n{detail} [研究结果](../{K}/index.html) · [复现](../{K}/handoff.html)\n')
        if b.exists() and MARK not in b.read_text():
            x=b.read_text();assert '</main>' in x
            b.write_text(x.replace('</main>',f'{MARK}\n<h2 id="pbabs16">{title}</h2><p>{detail} <a href="../{K}/">研究结果</a> · <a href="../{K}/handoff.html">复现</a></p>\n</main>'))
    b=hb/'catalog.html'
    if b.is_file() and MARK not in b.read_text():
        s=b.read_text();p=s.index('<h2>算子与实现入口</h2>')
        s=s[:p]+MARK+f'<article data-entry><h3><code>{NAME}</code> · {fam[3]}</h3><p>{fam[2]}。{fam[4]}。</p><a href="{SITE}">研究结果</a></article>\n'+s[p:]
        p=s.index('<script>const rows=')
        y=''.join(f'<article data-entry><h3><code>pbabs_{k}</code> · {fn}</h3><p>{method}。{why}</p><a href="{REPO}/blob/{TAG}/{STEM}/{h0}">源码</a></article>\n' for k,fn,method,why,h0 in ops)
        b.write_text(s[:p]+y+s[p:])
    b=root/'research/index.html'
    if b.exists() and MARK not in b.read_text():
        s=b.read_text();p=s.index('<main>')+len('<main>')
        y=MARK+f'<section class="card"><h2>Paper B · 严格双回波下还能突破全码上限吗？</h2><p>原片剖分和局部动态反应将 S2 球背景的绝对谱差显著收窄。最细增强边元为 2.90%，消去装配后实得 61 个方向，S1 至多 51。两模型共用驻留在 2.70 GHz 不可行。</p><p><a href="{K}/">中文报告</a> · <a href="{K}/theory.html">推导与证书</a> · <a href="{K}/handoff.html">复算</a></p></section>'
        b.write_text(s[:p]+y+s[p:])
if __name__=='__main__':register(Path(sys.argv[1]))
