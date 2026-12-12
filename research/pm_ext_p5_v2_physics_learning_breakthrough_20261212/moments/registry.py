"""Register only the independent seventh-round open and closed-cavity confirmations and their measurement records."""
import csv,sys
from pathlib import Path
U=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(U))
from register import add
G='pm_p5v2_moment_panel_20261213'
CAV='pm_p5_v2_closed_moments_confirmation_20261213'
ROOT='research/'+U.name
SRC='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-moments-20261213'
TAG='<!-- PM_P5V2_MOMENTS_20261213 -->'
def apply(root):
    b=root/'research/experiment_handbook'
    add(b/'COHORTS.csv',[(G,'Inv_SLAM P5-v2，Zheng Huijie 开路设计，Sol 独立造波','三分量 VIE 仿真','6 件连续材料，各 70/80 dB 同件配对',
        '24³ 场，16 口，四频 24 码，H1 两新端口，H2 4.60 GHz','增量复算包',
        'moment_panel/legal/momentNN.npz 同档 coded 及标准差，公共名义设计',
        '一次生成，独立确认。整批预测封存并评分后均已曝光，禁止训练与选参',
        '.artifacts/'+U.name,ROOT,'moment_panel/PROTOCOL_ZH.md','moments/evaluate.py，先封存后离线评分',SRC),
        (CAV,'Inv_SLAM P5-v2，Sol 按独立种子生成','PEC 闭腔三维仿真','6 件连续介质，方法与读出均属配对条件',
        '3 GHz 二十码、12³ 材料、两新站、3.36 GHz 八新码','增量复算包',
        'cavity_moments/confirmation/legal.npz#y 及标称设计',
        '与闭腔母组同时复演，封存评分后均已曝光，不用于选择',
        '.artifacts/'+U.name,ROOT,'cavity_moments/FREEZE_ZH.md','cavity_moments/grade.py',SRC)])
    obs=[]
    with (U/'moment_panel/observations.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['group']==G
            obs.append([G,r['material'],r['observation'],'confirmation','moment_panel/'+r['path'],
                        f"{r['snr']} dB，共用标准噪声，不跨档合并"])
            for h in ('h1','h2'):
                obs.append([G,r['material'],r['observation']+'_'+h,'sealed-holdout',
                    f"moment_panel/vault/{r['material']}.npz#{h}_{r['snr']}",
                    '四频两隐藏探头 768 项' if h=='h1' else '4.60 GHz，240 项上三角'])
    assert len(obs)==36
    with (U/'cavity_moments/observations.csv').open() as f:
        for r in csv.DictReader(f):
            if r['family']!=CAV:continue
            obs.append([CAV,r['object_id'],r['observation_id'],'confirmation' if r['condition'].startswith('p4_') else 'sealed-holdout',
                 r['path'].split(U.name+'/')[-1]+'#'+r['key']+'['+r['index']+']',r['legal']+'，'+r['frequency_GHz']+' GHz，'+r['complex_count']+' 个复数'])
    assert len(obs)==54
    add(b/'OBSERVATIONS.csv',obs,2)
    ops=[('degree_resolve','resolve','Colab L4 与 T4','按先验尺度白化从互易导数计算 8 个块内方向的正则分辨率','每块按次数取平均或只保留总迹','moments/resolution.py'),
         ('degree_prior','Corrector / infer','Colab T4','两步保均值后计算受约束试探与分辨率，分阶合成网络输出','200 个训练体，15 开发，立方群 48 视图','moments/innovation.py'),
         ('weak_alert','discrepancy / derivative','Colab L4 与 T4','带内残差信号滤波，使用自身模拟的带外开路场传播差值','诊断单列，禁止按告警重选','moments/risk.py'),
         ('dipole_cavity','first / dipole_box','Colab CPU','零样本坐标场，固定块均值并限制三轴斜率','210 秒含装配和两组留出波','cavity_moments/solver.py'),
         ('ten_tp','rows / project','Colab CPU','质心与二阶原点矩约束的有界体积分数投影','双实例反序，210 秒含三频交叉极化写出','fresnel_moments/polybox.py')]
    add(b/'OPERATORS.csv',[(f'pm_p5v2_{k}_20261213',entry,device,desc,t,ROOT+'/'+p,ROOT+'/'+p) for k,entry,device,desc,t,p in ops])
    for file,text in [('README.md',f'{G} 及 {CAV} 各新增六件。开域分别三件异形内腔、三件不同厚度高核，每件跨两档噪声配对，闭腔每件配对四臂。'),
        ('OPERATORS_ZH.md','P5-v2 第七轮用原始训练波构造四个分阶投影和白化后的分辨率。新增三轴斜率闭腔求解及固定前十矩的实测神经提议。'),
        ('BASELINES_AND_ERRATA_ZH.md','第七轮 X 只抹去分阶分辨率差异，仍然读取试探。V 是第六轮主法原样重放。正则分辨率、未加权切线能量和实际端口预测错误要分列。保矩先验在滤波和裁切后要重新检查矩偏差。')]:
        path=b/file
        if TAG not in path.read_text():
            with path.open('a') as f:f.write(f'\n{TAG}\n\n## 体素内可辨性与复波外推\n\n{text} [报告](../{U.name}/moments/index.html) · [交接](../{U.name}/moments/handoff.html)\n')
    index=root/'research/index.html'
    if index.exists() and TAG not in index.read_text():
        s=index.read_text()
        old='<!-- PM_P5V2_TRAJECTORY_20261213 -->'
        if old not in s:return
        pos=s.index(old)
        index.write_text(s[:pos]+TAG+f'<section class="card"><h2>三维材料的哪些细节能被端口看到</h2><p>分阶分辨率、4.60 GHz 盲测前告警和同机计时。另用两件实物测保矩提议、十二件闭腔测三轴斜率。</p><p><a href="{U.name}/moments/">中文报告</a> · <a href="{U.name}/moments/gallery.html">切面与逐码复波</a> · <a href="{U.name}/moments/handoff.html">交接</a></p></section>'+s[pos:])
if __name__=='__main__':apply(Path(sys.argv[1]).resolve())
