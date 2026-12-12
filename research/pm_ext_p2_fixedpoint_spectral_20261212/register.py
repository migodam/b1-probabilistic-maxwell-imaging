"""Add only this study's rows to an existing B1 research handbook."""
import csv,sys,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
NAME=HERE.name
PATH=f'research/{NAME}'
FAMILY='pm_p2_3d_20261212'
MODAL='pm_p2_modal_20261212'
TAG='pm-p2-spectral-20261212'
URL='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/'+TAG
MARK='<!-- PM_P2_SPECTRAL_20261212 -->'
def add(p,items,col=0):
    with p.open(encoding='utf8',newline='') as f:
        old=list(csv.reader(f))
    known={r[col] for r in old if r}
    with p.open('a',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n')
        for row in items:
            assert len(row)==len(old[0])
            if row[col] not in known:
                w.writerow(row)
                known.add(row[col])
def run(root,html=False):
    hb=root/'research'/'experiment_handbook'
    add(hb/'COHORTS.csv',[
        (FAMILY,'母 pm_highres3d 两套冻结观测及本轮高对比扩展','三维全矢量仿真','六个几何族，八个材料，24³/32³ 配对',
        '16 端口，4 主动，四频 24 码 70 dB，24³ 训练，32³ 网格检查','公开复算包',
        'acquisition/legal 中 design.npz、coded_70、热噪尺度','开路与匹配参考，反演配对，留出封存后计分',
        '.artifacts/'+NAME+'/acquisition',PATH+'/acquisition','FREEZE_ZH.md','vault/*.npz 与 ref32/vault/*.npz，H1 新探头，H2 4.60 GHz',URL),
        (MODAL,'本轮四维互易窄带解析模型','算子诊断','亮模、暗模、双模耦合，五个 Q，十个均匀对比度',
         '外加体源和多码参考还原；网格及行列式验证','公开代码及标量数据','modal.py 中无量纲频率、背景与驱动',
         '精确谱、被动加载反例、PR、DR 与单参数内迭代审计',PATH,PATH,'DESIGN_ZH.md','results/ 中全谱及逐步原方程误差',URL)])
    with (HERE/'acquisition/observations.csv').open() as f:entries=list(csv.DictReader(f))
    assert len(entries)==48 and len({r['observation'] for r in entries})==48
    observations=[(FAMILY,r['material'],r['observation'],r['role'],r['path'],r['source_id']) for r in entries]
    observations.extend((MODAL,m,f'{MODAL}_{m}_q{q}','exact-grid','results/modal_spectrum.csv',
                         'χ、参考、负载为配对条件') for m in ('bright','dark','mixed') for q in (5,20,100,500,2000))
    add(hb/'OBSERVATIONS.csv',observations,2)
    spec=[
        ('spectral','modal.py / critical.py','精确全谱、非正规双模和暗模、参考还原','按固定材料残差步数与 GN 内步分列','modal.py'),
        ('block3d','arnoldi','独立 24³ 和 32³ Galerkin 采集，18 列联合块求解','原全格残差、有效 MVP、重启及退场分列','acquisition/block.py'),
        ('cie_dr','Reference / Solve','12³ 反演，50 Ω 参考、FFT-CIE-I 或 Cayley-DR、DBIM-LM','12 s 付费审计，补充固定 CPU 与固定步，原码复核','synthetic/invert.py'),
        ('fresnel','fit / Restricted','24³ 训练 PP 支撑，精确原域和八步内场切线，直接 PS-CIE-I 掩码配对','210 s 墙钟，含公用预处理，留出预测另计','fresnel/run.py'),
        ('certificate','upper / all_bounds','已封存 CIE-I 材料的有限窗 Fourier 范数上界','逐频与原 T4 计时分离','verify_bound.py')]
    add(hb/'OPERATORS.csv',[('pm_p2_'+a+'_20261212',b,'Apple M4 单线程 CPU',c,d,PATH+'/'+f,PATH+'/'+f) for a,b,c,d,f in spec])
    for name,txt in [('README.md','用 pm_p2_3d_20261212 查八件三维材料，pm_p2_modal_20261212 查亮暗模。复用 fresnel3d_iop2009_pp13_tp5_20261208 的 TwoCubes 与 CubeSpheres 官方处理版。'),
                     ('OPERATORS_ZH.md','pm_p2_cie_dr_20261212 与 pm_p2_fresnel_20261212 将参考加载、有限步内场和原物理审计分开。pm_p2_block3d_20261212 为共享 18 个右端的细网采集。'),
                     ('BASELINES_AND_ERRATA_ZH.md','母 T4 的两件官方 3D FFT-CIE-I 在第 10 步的原频审计已迟到，预算内最佳为第 5 步。阶段逾期不证明固定材料迭代发散。附原 24³ 材料的独立谱界和同支撑、共同步数的 PS-CIE-I 重放。')]:
        f=hb/name
        if MARK not in f.read_text():
            with f.open('a',encoding='utf8') as fp:
                fp.write(f'\n\n{MARK}\n## 端口加载与固定点收敛\n\n{txt} [研究报告](../{NAME}/index.html) · [证明](../{NAME}/theory.html) · [复算](../{NAME}/handoff.html)\n')
    if html:
        site=root/'research/index.html'
        src=site.read_text()
        pivot='<!-- PM_HIGHRES_3D_20261211 -->'
        if MARK not in src:
            assert pivot in src
            card=MARK+f'<section class="card"><h2>端口负载何时能让迭代收敛</h2><p>亮模、暗模与耦合极点的精确界。八件三维材料与两件 Fresnel 实物的配对检验。</p><p><a href="{NAME}/">中文报告</a> · <a href="{NAME}/theory.html">定理与反例</a> · <a href="{NAME}/handoff.html">复算入口</a></p></section>'
            site.write_text(src.replace(pivot,card+pivot,1))
        h=importlib.util.spec_from_file_location('handbook_site',hb/'render_site.py')
        r=importlib.util.module_from_spec(h);h.loader.exec_module(r)
        r.main()
if __name__=='__main__':run(Path(sys.argv[1]),'--site' in sys.argv)
