"""Register only the two new independent populations and their measurement records."""
import csv,sys
from pathlib import Path
U=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(U))
from register import add
G='pm_p5v2_seam_panel_20261213'
CAV='pm_p5_v2_closed_localfield_confirmation_20261213'
ROOT='research/'+U.name
SRC='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-localfield-20261213'
TAG='<!-- PM_P5V2_LOCALFIELD_20261213 -->'
def apply(root):
    b=root/'research/experiment_handbook'
    add(b/'COHORTS.csv',[(G,'Inv_SLAM P5-v2，Zheng Huijie 开路设计，Sol 独立造波','三分量 VIE 仿真','6 件连续材料，各 70/80 dB 同件配对',
        '24³ 场，16 口，四频 24 码，H1 两新端口，H2 4.60 GHz','增量复算包',
        'seam_panel/legal/seamNN.npz 同档 coded 及标准差，公共名义设计',
        '一次生成，独立确认。整批预测封存并评分后均已曝光，禁止训练与选参',
        '.artifacts/'+U.name,ROOT,'seam_panel/PROTOCOL_ZH.md','localfield/evaluate.py，先封存后离线评分',SRC),
        (CAV,'Inv_SLAM P5-v2，Sol 按独立种子生成','PEC 闭腔三维仿真','6 件连续介质，方法与读出均属配对条件',
        '3 GHz 二十码、12³ 材料、两新站、3.36 GHz 八新码','增量复算包',
        'cavity_localfield/confirmation/legal.npz#y 及标称设计',
        '与闭腔母组同时复演，封存评分后均已曝光，不用于选择',
        '.artifacts/'+U.name,ROOT,'cavity_localfield/FREEZE_ZH.md','cavity_localfield/grade.py',SRC)])
    obs=[]
    with (U/'seam_panel/observations.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['group']==G
            obs.append([G,r['material'],r['observation'],'confirmation','seam_panel/'+r['path'],
                        f"{r['snr']} dB，共用标准噪声，不跨档合并"])
            for h in ('h1','h2'):
                obs.append([G,r['material'],r['observation']+'_'+h,'sealed-holdout',
                    f"seam_panel/vault/{r['material']}.npz#{h}_{r['snr']}",
                    '四频两隐藏探头 768 项' if h=='h1' else '4.60 GHz，240 项上三角'])
        for i in range(6):
            n=f'seam{i:02d}'
            for k in ('coded','h1','h2'):
                obs.append([G,n,'p5v2_'+n+'_replacement_'+k,'sealed-counterfactual',f'seam_panel/vault/{n}.npz#cf_{k}_clean',
                           '相同装配的干净替代态，只限封存后已知位置的离线审计，不新增材料'])
    assert len(obs)==54
    with (U/'cavity_localfield/observations.csv').open() as f:
        for r in csv.DictReader(f):
            if r['family']!=CAV:continue
            obs.append([CAV,r['object_id'],r['observation_id'],'confirmation' if r['condition'].startswith('p4_') else 'sealed-holdout',
                 r['path'].split(U.name+'/')[-1]+'#'+r['key']+'['+r['index']+']',r['legal']+'，'+r['frequency_GHz']+' GHz，'+r['complex_count']+' 个复数'])
    assert len(obs)==72
    add(b/'OBSERVATIONS.csv',obs,2)
    ops=[('gather','assemble_rows / gather','Colab L4 与 T4','互易导数乘稀疏延拓雅可比，逐输出固定顺序归约','不计重复码为独立场，保留原稀疏乘重放','localfield/fast.py'),
         ('polar_step','refine','Colab L4 与 T4','当前受理场在局域极化率坐标的近端','完整入带非线性复波下降，修复仍在原坐标','localfield/online.py'),
         ('delete','one','Colab CUDA','预测体单体素删除与受限补偿，完全不读取测量','单独报告冷复算和未见波，不能用于选主解','localfield/probe_wave.py'),
         ('replacement','fit_case / hidden_case','M4 MPS','已知装配及真实局部替换的配对全波分辨率检验','真实几何辅助的离线反证，不计盲反演','seam_audit/run.py'),
         ('local_cavity','polish','Colab CPU','闭腔静态极化率场，在原 χ 上守恒和审核','210 秒包括全部装配和两波读出','cavity_localfield/solver.py'),
         ('local_tp','polar / contrast','Colab CPU','先验在静态极化率拟合后反变换，在原 χ 上过滤','双实例反序，210 秒含三频 TP 写出','fresnel_localfield/localfield.py')]
    add(b/'OPERATORS.csv',[(f'pm_p5v2_{k}_20261213',entry,device,desc,t,ROOT+'/'+p,ROOT+'/'+p) for k,entry,device,desc,t,p in ops])
    for file,text in [('README.md',f'{G} 及 {CAV} 各新增六件。开域每件的气隙或夹层另有一套替代态，不作为额外样本。'),
        ('OPERATORS_ZH.md','P5 第五轮使用 p=3χ/(3+χ) 作正则坐标。原 χ 盒和原波审核仍适用。公开固定阵列载入和装配、BPS、训练和逐物冷进程分账。'),
        ('BASELINES_AND_ERRATA_ZH.md','两条路径即使输入和粗网完全相同，稀疏转置乘的求和顺序也可在细网引入约 1e−12 级差别并放大。保留同机首次运行及排序归约重放，不能把同输入的轨迹差归因于前端校准。')]:
        path=b/file
        if TAG not in path.read_text():
            with path.open('a') as f:f.write(f'\n{TAG}\n\n## 局域场与细节可辨性\n\n{text} [报告](../{U.name}/localfield/index.html) · [交接](../{U.name}/localfield/handoff.html)\n')
    index=root/'research/index.html'
    if index.exists() and TAG not in index.read_text():
        s=index.read_text()
        old='<!-- PM_P5V2_VISIBLE_PRIOR_20261212 -->'
        if old not in s:return
        pos=s.index(old)
        index.write_text(s[:pos]+TAG+f'<section class="card"><h2>盲波过线能排除孔洞吗</h2><p>用同机复算比较极化率近端与原材料坐标。六件材料另有仅改变夹层或微缝的对照，另附实物与高 Q 闭腔。</p><p><a href="{U.name}/localfield/">中文报告</a> · <a href="{U.name}/localfield/gallery.html">切面与逐码复波</a> · <a href="{U.name}/localfield/handoff.html">交接</a></p></section>'+s[pos:])
if __name__=='__main__':apply(Path(sys.argv[1]).resolve())
