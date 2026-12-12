"""Register only the independent eighth-round open and closed-cavity confirmations and their measurement records."""
import csv,sys
from pathlib import Path
U=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(U))
from register import add
G='pm_p5v2_transfer_panel_20261213'
CAV='pm_p5_v2_closed_transfer_confirmation_20261213'
ROOT='research/'+U.name
SRC='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-transfer-20261213'
TAG='<!-- PM_P5V2_TRANSFER_20261213 -->'
def apply(root):
    b=root/'research/experiment_handbook'
    add(b/'COHORTS.csv',[(G,'Inv_SLAM P5-v2，Zheng Huijie 开路设计，Sol 独立造波','三分量 VIE 仿真','6 件连续材料，各 70/80 dB 同件配对',
        '24³ 场，16 口，四频 24 码，H1 两新端口，H2 4.60 GHz','增量复算包',
        'transfer_panel/legal/transNN.npz 同档 coded 及标准差，公共名义设计',
        '一次生成，独立确认。整批预测封存并评分后均已曝光，禁止训练与选参',
        '.artifacts/'+U.name,ROOT,'transfer_panel/PROTOCOL_ZH.md','transfer/evaluate.py，先封存后离线评分',SRC),
        (CAV,'Inv_SLAM P5-v2，Sol 按独立种子生成','PEC 闭腔三维仿真','6 件连续介质，方法与读出均属配对条件',
        '3 GHz 二十码、12³ 材料、两新站、3.36 GHz 八新码','增量复算包',
        'cavity_transfer/confirmation/legal.npz#y 及标称设计',
        '与闭腔母组同时复演，封存评分后均已曝光，不用于选择',
        '.artifacts/'+U.name,ROOT,'cavity_transfer/FREEZE_ZH.md','cavity_transfer/grade.py',SRC)])
    obs=[]
    with (U/'transfer_panel/observations.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['group']==G
            obs.append([G,r['material'],r['observation'],'confirmation','transfer_panel/'+r['path'],
                        f"{r['snr']} dB，共用标准噪声，不跨档合并"])
            for h in ('h1','h2'):
                obs.append([G,r['material'],r['observation']+'_'+h,'sealed-holdout',
                    f"transfer_panel/vault/{r['material']}.npz#{h}_{r['snr']}",
                    '四频两隐藏探头 768 项' if h=='h1' else '4.60 GHz，240 项上三角'])
    assert len(obs)==36
    with (U/'cavity_transfer/observations.csv').open() as f:
        for r in csv.DictReader(f):
            if r['family']!=CAV:continue
            obs.append([CAV,r['object_id'],r['observation_id'],'confirmation' if r['condition'].startswith('p4_') else 'sealed-holdout',
                 r['path'].split(U.name+'/')[-1]+'#'+r['key']+'['+r['index']+']',r['legal']+'，'+r['frequency_GHz']+' GHz，'+r['complex_count']+' 个复数'])
    assert len(obs)==54
    add(b/'OBSERVATIONS.csv',obs,2)
    ops=[('training_transfer','build / recalc','Colab T4','在 200 个训练态由开路导数构造第四频与低三频校正后的第四频算子','只用训练材料和四个拟合频率','transfer/metric.py'),
         ('transfer_train','train','Colab T4','原图像、第四频和校正后第四频损失的配对训练','第六轮权重，200 个训练体，各 1200 步，15 个独立开发体','transfer/learn.py'),
         ('wave_trial','last7','Colab L4 与 T4','冻结网络提议与真实复波受理','三步保均值后加三步自由，V 固定两步，告警禁止用于选解','transfer/reconstruct9.py'),
         ('transfer_diagnosis','forecast / project','Colab GPU','原始建议与第二步的无标签全波，随后在独立目录计算材料误差的线性传递','仅分析，提议先封存','transfer/offline_kernel.py'),
         ('coherent_cavity','TransferPrior.fit','Colab CPU','保均值零样本神经场的全相干或分块七方向导数度量','210 秒含装配、受理和留出波','cavity_transfer/metric.py'),
         ('coherent_tp','gram / evaluate','Colab CPU','同极化波导数约束的坐标神经场','双实例反序，210 秒含三频交叉极化写出','fresnel_transfer/coherent.py')]
    add(b/'OPERATORS.csv',[(f'pm_p5v2_{k}_20261213',entry,device,desc,t,ROOT+'/'+p,ROOT+'/'+p) for k,entry,device,desc,t,p in ops])
    for file,text in [('README.md',f'{G} 和 {CAV} 各新增六件。开域三件分支或折弯腔及三件复合高核，各有两档噪声。闭腔每件有五种配对方法。均已曝光。'),
        ('OPERATORS_ZH.md','P5-v2 第八轮在带内三个低频和第四频间传递材料误差。闭腔与暗室另检验合法拟合波的非局部导数如何影响零样本坐标场。'),
        ('BASELINES_AND_ERRATA_ZH.md','第八轮的 4.20 GHz 属于训练与拟合，真正外推是 4.60 GHz。V 保持旧两步，A 的开发选择为三步，另读共同两步。实测 PP 下的相干正则并不保证未见 TP 原波改善。')]:
        path=b/file
        if TAG not in path.read_text():
            with path.open('a') as f:f.write(f'\n{TAG}\n\n## 跨频训练与零样本相干导数\n\n{text} [报告](../{U.name}/transfer/index.html) · [交接](../{U.name}/transfer/handoff.html)\n')
    index=root/'research/index.html'
    if index.exists() and TAG not in index.read_text():
        s=index.read_text()
        old='<!-- PM_P5V2_MOMENTS_20261213 -->'
        if old not in s:return
        pos=s.index(old)
        index.write_text(s[:pos]+TAG+f'<section class="card"><h2>先校正低频误差，能否换来更准的带外复波</h2><p>四种训练条件在相同三维试探上的全波读出。暗室与闭腔另检验神经场能否利用非局部导数。</p><p><a href="{U.name}/transfer/">中文报告</a> · <a href="{U.name}/transfer/gallery.html">切面与逐码复波</a> · <a href="{U.name}/transfer/handoff.html">交接</a></p></section>'+s[pos:])
if __name__=='__main__':apply(Path(sys.argv[1]).resolve())
