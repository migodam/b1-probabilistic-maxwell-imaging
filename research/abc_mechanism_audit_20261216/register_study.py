"""Add the derived measurement batches and operators to the Maxwell handbook, once per catalog."""
from pathlib import Path
import csv,json,sys
P=Path(__file__).resolve().parent
R=P.parents[1];K=P.name;D=P/'data';W=R/'.artifacts'/K
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
TAG='abc-mechanism-audit-20261216'
REL=REPO+'/releases/tag/'+TAG
SITE='https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/'+K+'/'
STEM='research/'+K
MARK='<!-- abc_mechanism_20261216 -->'
def records():
    src={r['observation_id']:r['object_id'] for f in ('observations','added_observations') for r in csv.DictReader(open(D/(f+'.csv')))}
    rows=[]
    for x in json.loads((W/'c/fits.lock.json').read_text())['files']:
        q=x['id'];tag=x['part']+format(x['bias_bp'],'+05d')
        f=W/'c/legal'/tag/(q+'.npz')
        assert f.is_file()
        rows.append(['abc_lc_20261216',src[q],'abc16_'+q+'_'+tag,'lc_wave_v1',str(f.relative_to(R)),
                 f'{q} 的第四态，{tag}，以基点为单位，共用原噪声。'])
    for phase in range(2):
        for name in json.loads((W/f'c2/phase{phase}.json').read_text())['files']:
            i,j,k,m=map(int,name[2:6]);assert k==phase
            q='c4_vertical_f'+['1','2p5','4'][i]+'_'+['wall','slot','shift'][m]+'__clean'
            purpose=['null','evaluation'][phase];scale=[.5,1,2][j]
            f=W/'c2'/name;assert f.is_file()
            rows.append(['abc_ports_20261216',src[q],f'abc16_{q}_{purpose}_m{j}','port_noise_v1',str(f.relative_to(R)),
                    f'{q}，{purpose}，接收噪声倍数 {scale}，1000 次条件重放。仅六态带噪读数可用于拟合。'])
    assert len(rows)==len(set(r[2] for r in rows))==792
    with (D/'derived_observations.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('dataset object_id observation_id version path parent_or_note'.split());w.writerows(rows)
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
    fam=[[dataset,'Huijie Zheng 与 Inv_SLAM 项目，已曝光',title,count,design,REL,legal,'配对事后检查，不增加独立样本',STEM,STEM,doc,scorer,SITE] for dataset,title,count,design,legal,doc,scorer in [
        ('abc_lc_20261216','四态标准元件失配','12 对前端与器件，756 个件次','81 频，三档损耗，C 或 L 偏移，21 个条件','原训练波和替换的第四波，回退才用标签，独立表征另列','C1_ZH.md','c1_score.py'),
        ('abc_ports_20261216','双参考面噪声重放','一件屏蔽双微带，36 个批次','三频三档，封墙标定独立，三种构型','仅六态训练波，不得读取预测、留出与裸器件','C2_ZH.md','c2_noise.py')]]
    ops=[('step','band','虚拟阻尼与局部重冻的同点切线','每带 175 次六频前向，含中心差分','a_same.py'),
         ('bounds','rescan','共用装配投影下重放全码上界','四频各 6561 码，固定时序，阈值只缩放尾项','b_bounds.py'),
         ('lc','predict','LC 误差与补标签频点读数','分路计拟合、拒步与补测','c1_run.py'),
         ('ports','run','独立噪声下的双参考面留出预测','独立封墙校准与检验，逐起点另计','c2_noise.py')]
    append('COHORTS.csv','dataset',fam)
    append('OBSERVATIONS.csv','observation_id',[list(r.values()) for r in csv.DictReader(open(D/'derived_observations.csv'))])
    append('OPERATORS.csv','operator',[['abc16_'+k,fn,'Apple M4 CPU',method,why,STEM+'/'+p,STEM+'/'+p] for k,fn,method,why,p in ops])
    for md,ht,title,detail in [
        ('README.md','index.html','三篇论文的配对复核','同向初梯度仍可给出不同更新。S2 在八个扫点超过全码界。标准容差和验证频率限制四态可靠性与旁路判断。'),
        ('DATASETS_ZH.md','datasets.html','标准偏差与两面验证','abc_lc_20261216 和 abc_ports_20261216 复用 12 对器件与一个微带模型。A、B 复用原观测 ID。'),
        ('OPERATORS_ZH.md','operators.html','材料更新、全码上限与校准读数','同点重冻、阈值重放、LC 失配与双面留出噪声检查。仅事后分别比较。'),
        ('BASELINES_AND_ERRATA_ZH.md','errata.html','三篇论文的复算口径','A 的 submit 在段内接受之前，未被接受的试探也可能合法返回。B 的球已知秩 77 和 76 分属原始与候选池时序。C 的 fine 对应 G2，4 GHz 开窗 0.580% 来自 vertical 即 G3。0.265240% 和 0.258500% 来自不同实现。原结果均保留。')]:
        a=hb/md;b=hb/ht
        if MARK not in a.read_text():
            with a.open('a') as f:f.write(f'\n\n{MARK}\n## {title}\n\n{detail} [研究结果](../{K}/index.html) · [复现](../{K}/handoff.html)\n')
        if b.exists() and MARK not in b.read_text():
            x=b.read_text();assert '</main>' in x
            b.write_text(x.replace('</main>',f'{MARK}\n<h2 id="abc16">{title}</h2><p>{detail} <a href="../{K}/">研究结果</a> · <a href="../{K}/handoff.html">复现</a></p>\n</main>'))
    b=hb/'catalog.html'
    if b.is_file() and MARK not in b.read_text():
        s=b.read_text();p=s.index('<h2>算子与实现入口</h2>')
        y=''.join(f'<article data-entry><h3><code>{r[0]}</code> · {r[3]}</h3><p>{r[2]}。{r[4]}。</p><a href="{SITE}">研究结果</a></article>\n' for r in fam)
        s=s[:p]+MARK+y+s[p:]
        p=s.index('<script>const rows=')
        y=''.join(f'<article data-entry><h3><code>abc16_{k}</code> · {fn}</h3><p>{method}。{why}</p><a href="{REPO}/blob/{TAG}/{STEM}/{h0}">源码</a></article>\n' for k,fn,method,why,h0 in ops)
        b.write_text(s[:p]+y+s[p:])
    b=root/'research/index.html'
    if b.exists() and MARK not in b.read_text():
        s=b.read_text();p=s.index('<main>')+len('<main>')
        y=MARK+f'<section class="card"><h2>三篇电磁论文的配对复核</h2><p>初始梯度同号时，材料更新从哪一步分开？全码秩优势能否跨阈值复现？四态放行后还会有多大误差？</p><p><a href="{K}/">中文报告</a> · <a href="{K}/a.html">A</a> · <a href="{K}/b.html">B</a> · <a href="{K}/c1.html">C</a> · <a href="{K}/handoff.html">复算</a></p></section>'
        b.write_text(s[:p]+y+s[p:])
if __name__=='__main__':
    if sys.argv[1]=='records':records()
    else:register(Path(sys.argv[1]))
