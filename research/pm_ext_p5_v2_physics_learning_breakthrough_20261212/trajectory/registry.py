"""Register only the independent high-contrast open and closed-cavity confirmations and their measurement records."""
import csv,sys
from pathlib import Path
U=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(U))
from register import add
G='pm_p5v2_contrast_panel_20261213'
CAV='pm_p5_v2_closed_trajectory_confirmation_20261213'
ROOT='research/'+U.name
SRC='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-trajectory-20261213'
TAG='<!-- PM_P5V2_TRAJECTORY_20261213 -->'
def apply(root):
    b=root/'research/experiment_handbook'
    add(b/'COHORTS.csv',[(G,'Inv_SLAM P5-v2，Zheng Huijie 开路设计，Sol 独立造波','三分量 VIE 仿真','6 件连续材料，各 70/80 dB 同件配对',
        '24³ 场，16 口，四频 24 码，H1 两新端口，H2 4.60 GHz','增量复算包',
        'contrast_panel/legal/strongNN.npz 同档 coded 及标准差，公共名义设计',
        '一次生成，独立确认。整批预测封存并评分后均已曝光，禁止训练与选参',
        '.artifacts/'+U.name,ROOT,'contrast_panel/PROTOCOL_ZH.md','trajectory/evaluate.py，先封存后离线评分',SRC),
        (CAV,'Inv_SLAM P5-v2，Sol 按独立种子生成','PEC 闭腔三维仿真','6 件连续介质，方法与读出均属配对条件',
        '3 GHz 二十码、12³ 材料、两新站、3.36 GHz 八新码','增量复算包',
        'cavity_trajectory/confirmation/legal.npz#y 及标称设计',
        '与闭腔母组同时复演，封存评分后均已曝光，不用于选择',
        '.artifacts/'+U.name,ROOT,'cavity_trajectory/FREEZE_ZH.md','cavity_trajectory/grade.py',SRC)])
    obs=[]
    with (U/'contrast_panel/observations.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['group']==G
            obs.append([G,r['material'],r['observation'],'confirmation','contrast_panel/'+r['path'],
                        f"{r['snr']} dB，共用标准噪声，不跨档合并"])
            for h in ('h1','h2'):
                obs.append([G,r['material'],r['observation']+'_'+h,'sealed-holdout',
                    f"contrast_panel/vault/{r['material']}.npz#{h}_{r['snr']}",
                    '四频两隐藏探头 768 项' if h=='h1' else '4.60 GHz，240 项上三角'])
    assert len(obs)==36
    with (U/'cavity_trajectory/observations.csv').open() as f:
        for r in csv.DictReader(f):
            if r['family']!=CAV:continue
            obs.append([CAV,r['object_id'],r['observation_id'],'confirmation' if r['condition'].startswith('p4_') else 'sealed-holdout',
                 r['path'].split(U.name+'/')[-1]+'#'+r['key']+'['+r['index']+']',r['legal']+'，'+r['frequency_GHz']+' GHz，'+r['complex_count']+' 个复数'])
    assert len(obs)==54
    add(b/'OBSERVATIONS.csv',obs,2)
    ops=[('unroll_trial','last7','Colab L4 与 T4','在受理场上计算极化率盒试探并给材料近端作为第三路输入','两臂同算试探，原波审核后受理','trajectory/reconstruct7.py'),
         ('trajectory_correct','Corrector / infer','Colab T4','200 个真实反演轨迹监督，立方群 48 视图','A 与 X 独立训练，保持同一初始化与数据日程','trajectory/innovation.py'),
         ('joint_cavity','weight_rows / joint_box','Colab CPU','高 Q 闭腔历史切线余项加权及细格联合更新','210 秒含装配和两组留出波','cavity_trajectory/solver.py'),
         ('fraction_tp','cell_average / constrained','Colab CPU','体平均坐标场，有界等总量投影','双实例反序，210 秒含三频交叉极化写出','fresnel_trajectory/trajectory.py')]
    add(b/'OPERATORS.csv',[(f'pm_p5v2_{k}_20261213',entry,device,desc,t,ROOT+'/'+p,ROOT+'/'+p) for k,entry,device,desc,t,p in ops])
    for file,text in [('README.md',f'{G} 及 {CAV} 各新增六件。开域分别三件含大腔、三件含强夹杂，每件跨两档噪声配对，闭腔每件配对五臂。'),
        ('OPERATORS_ZH.md','P5-v2 第六轮在训练材料上重放九次原波反演，用极化率受约束试探作为神经修正输入。记录实际训练、状态更新、预测和冷进程。'),
        ('BASELINES_AND_ERRATA_ZH.md','极化率坐标仅用于计算候选，必须复算原复波。第六轮的 X 隐藏物理试探，与第五轮改用原 χ 坐标的 X 含义不同。非互易去嵌需全矩阵，病态传递阵会破坏浮点下的逐位一致。')]:
        path=b/file
        if TAG not in path.read_text():
            with path.open('a') as f:f.write(f'\n{TAG}\n\n## 反演轨迹与体素内细节\n\n{text} [报告](../{U.name}/trajectory/index.html) · [交接](../{U.name}/trajectory/handoff.html)\n')
    index=root/'research/index.html'
    if index.exists() and TAG not in index.read_text():
        s=index.read_text()
        old='<!-- PM_P5V2_LOCALFIELD_20261213 -->'
        if old not in s:return
        pos=s.index(old)
        index.write_text(s[:pos]+TAG+f'<section class="card"><h2>全波试探能给图像网络增加什么</h2><p>把 200 件训练体的真实反演误差用于监督，另取六件厚壁空腔与高核材料确认。含实物、闭腔、盲波与冷启动计时。</p><p><a href="{U.name}/trajectory/">中文报告</a> · <a href="{U.name}/trajectory/gallery.html">切面与逐码复波</a> · <a href="{U.name}/trajectory/handoff.html">交接</a></p></section>'+s[pos:])
if __name__=='__main__':apply(Path(sys.argv[1]).resolve())
