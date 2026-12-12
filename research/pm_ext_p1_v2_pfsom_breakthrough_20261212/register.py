"""Add the v2 operators and lessons once in the existing handbook and index."""
from pathlib import Path
import csv,sys
SLUG=Path(__file__).resolve().parent.name
STEM='research/'+SLUG+'/'
MARKER='<!-- PM_P1V2_20261212 -->'
def register(root):
    h=root/'research/experiment_handbook'
    ops=[
        ('pfsom_v2_cavity_20261212','physical.fit / Interface','Colab CPU',
         '6³ 两种夹具，原带噪 20 码同波，互易材料界面补偿、原生与有界活动集',
         '单臂单线程每件 12 s，原 45 评估与 450 保护上限分开，含越时前缀','cavity/physical.py'),
        ('pfsom_v2_ternary_20261212','third_state / optimal_code','CPU',
         '两态网络歧义的材料提升，三态增量谱，均匀锚和全部 6561 个名义负载',
         '对自建端点作同驻留热噪声判别，不计作重建或新实物','cavity/third_state.py'),
        ('pfsom_v2_multifreq_20261212','make_penalty / active_solve','Colab CUDA + CPU',
         '四频 16 口 24 码，原 12³/24³ 与 εr 峰值 6、9 压力组，TRF 与活动集',
         '逐频延拓、原波付费验收，前缀每臂全额，48 s、300 s 与完整停机','transfer.py'),
        ('pfsom_v2_fresnel_20261212','Root / fit','Colab T4',
         '两件 Institut Fresnel 3D 实物固定接收，DCT 低频补偿与原 LM',
         '210 s 主合同、20 s 留源留角专项，原状态验收与 48³ 独立读出','fresnel/profile_metric.py')]
    path=h/'OPERATORS.csv'
    with path.open() as src:old={r['operator'] for r in csv.DictReader(src)}
    with path.open('a',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        for k,entry,device,load,cost,p in ops:
            if k not in old:w.writerow([k,entry,device,load,cost,STEM+p,STEM+p])
    refs=f'[报告](../{SLUG}/index.html) · [推导与界限](../{SLUG}/theory.html) · [复现](../{SLUG}/handoff.html)'
    for file,title,s in [
        ('README.md','P1-v2　端口能分辨什么材料界面','复用 pmjac10_216、pm_highres3d_20261211、P2-v2 高对比三族、Fresnel 固定天线与角度留出。'),
        ('OPERATORS_ZH.md','材料界面与本构可行电流','用两次带约束的最小代价之差估计单格和相邻跳变的分辨率。原 Maxwell 场重算后才可进入候选池。查 pfsom_v2_cavity_20261212、pfsom_v2_ternary_20261212、pfsom_v2_multifreq_20261212 和 pfsom_v2_fresnel_20261212。'),
        ('BASELINES_AND_ERRATA_ZH.md','材料惩罚、活动集和计算上限分开比较',
        '3 GHz 闭腔六件同机 12 秒且至多 45 次评估，原生弱量 0.1433，单换根号罚 0.1830，同惩罚配活动集 0.0753。放宽评估数仍给 12 秒，原生降至 0.0942。分组常值对照也有收益，不能据此认定逐位置增益是必要机制。另将两态网络等波族提升到材料。原 82.31% 弱误差中只有 12.77% 投在第 1、3 档二态转三态新增的 16 维内，限定在这个固定空间的最优修正有独立下界。四频时钟曾将预算字典键传入时间查找，导致末点冒充前缀。封存前用数值秒数和逐步时间复算，补做 37 个短档与 3 个长档读出。保留原结果和校正清单。四频活动集根号臂在 18 个原停止条件上都降低训练差波，弱平方只改善 2 个。峰值 9 原生误差的可检占比中位数达 84.1%。两件固定天线实物未见主试验收益。')]:
        p=h/file
        if MARKER not in p.read_text():
            with p.open('a') as f:f.write(f'\n\n{MARKER}\n\n## {title}\n\n{s}{refs}\n')
    p=root/'research/index.html'
    if p.exists() and MARKER not in p.read_text():
        src=p.read_text()
        pos=src.index('<main>')+len('<main>')
        card=MARKER+f'''
<section class="card"><h2>P1-v2 · 材料界面与端口可辨性</h2>
<p>闭腔的弱方向误差降到多少？分开检验材料先验、活动集与寄生端口。含高对比和两件实物复验。</p>
<p><a href="{SLUG}/">中文报告</a> · <a href="{SLUG}/theory.html">证明和反例</a> · <a href="{SLUG}/handoff.html">复现交接</a></p></section>
'''
        p.write_text(src[:pos]+card+src[pos:])
if __name__=='__main__': register(Path(sys.argv[1]))

