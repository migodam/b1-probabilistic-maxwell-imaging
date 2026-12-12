"""Register only the two new independent populations and their measurement records."""
import csv,sys
from pathlib import Path
U=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(U))
from register import add
G='pm_p5v2_shift_panel_20261212'
CAV='pm_p5_v2_closed_contrast_confirmation_20261212'
ROOT='research/'+U.name
SRC='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-visible-prior-20261212'
TAG='<!-- PM_P5V2_VISIBLE_PRIOR_20261212 -->'
def apply(root):
    b=root/'research/experiment_handbook'
    add(b/'COHORTS.csv',[(G,'Inv_SLAM P5-v2，Zheng Huijie 开路设计，Sol 独立造波','三分量 VIE 仿真','6 件连续材料，各 70/80 dB 同件配对',
        '24³ 场，16 口，四频 24 码，H1 两新端口，H2 4.60 GHz','增量复算包',
        'shift_panel/legal/shiftNN.npz 同档 coded 及标准差，公共名义设计',
        '一次生成，独立确认。整批预测封存并评分后均已曝光，禁止训练与选参',
        '.artifacts/'+U.name,ROOT,'shift_panel/PROTOCOL_ZH.md','denoise/assess_panel.py，先封存后离线评分',SRC),
        (CAV,'Inv_SLAM P5-v2，Sol 按独立种子生成','PEC 闭腔三维仿真','6 件连续介质，方法与读出均属配对条件',
        '3 GHz 二十码、12³ 材料、两新站、3.36 GHz 八新码','增量复算包',
        'cavity_contrast/confirmation/legal.npz#y 及标称设计',
        '与闭腔母组同时复演，封存评分后均已曝光，不用于选择',
        '.artifacts/'+U.name,ROOT,'cavity_contrast/FREEZE_ZH.md','cavity_contrast/grade.py',SRC)])
    obs=[]
    with (U/'shift_panel/observations.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['group']==G
            obs.append([G,r['material'],r['observation'],'confirmation','shift_panel/'+r['path'],
                        f"{r['snr']} dB，共用标准噪声，不跨档合并"])
            for h in ('h1','h2'):
                obs.append([G,r['material'],r['observation']+'_'+h,'sealed-holdout',
                    f"shift_panel/vault/{r['material']}.npz#{h}_{r['snr']}",
                    '四频两隐藏探头 768 项' if h=='h1' else '4.60 GHz，240 项上三角'])
    assert len(obs)==36
    with (U/'cavity_contrast/observations.csv').open() as f:
        for r in csv.DictReader(f):
            if r['family']!=CAV:continue
            obs.append([CAV,r['object_id'],r['observation_id'],'confirmation' if r['condition'].startswith('p4_') else 'sealed-holdout',
                 r['path'].split(U.name+'/')[-1]+'#'+r['key']+'['+r['index']+']',r['legal']+'，'+r['frequency_GHz']+' GHz，'+r['complex_count']+' 个复数'])
    assert len(obs)==54
    add(b/'OBSERVATIONS.csv',obs,2)
    ops=[('replay_l4','reconstruct.fit / extend_one','Colab L4','母法入带四频长预算在共同 GPU 求场后端上重放','保留原优化器、读出、冷时钟和停止回执，历时须在同件同机比较','denoise/parent_gpu/execute.py'),
         ('train_visible','samples / air_jacobian','Colab T4','空气切线压制强可见材料扰动与几何对照','计算空气与岭、材料退化、独立训练和快照选择分别记录','visible_prior/train.py'),
         ('anchor','anchor_steps','Colab CUDA','固定三维锚点、当前全波对偶校正和一次候选场修复','主路径、同起点分支和未校正锚点的读出分开','denoise/anchor.py'),
         ('switch_cov','Whitening / response_matrix','Colab CPU','闭腔开关公差跨码传播和残差白化','计入相同 210 秒预算，留出不参与协方差估计','cavity_contrast/tolerance.py'),
         ('clock_replay','replay','Colab CPU','两实物按相反顺序独立重演同一严格时钟','210 秒含预测写出，事后额外预测不充作主端点','fresnel_clock/replay.py')]
    add(b/'OPERATORS.csv',[(f'pm_p5v2_{k}_20261212',entry,device,desc,t,ROOT+'/'+p,ROOT+'/'+p) for k,entry,device,desc,t,p in ops])
    for file,text in [('README.md',f'{G} 和 {CAV} 各六件，另有三个已曝光开域组与一个母闭腔组。实物两实例仍为两件，重复计时不能增加样本数。'),
        ('OPERATORS_ZH.md','材料训练端的空气场岭算子与在线估计材料的实切线不同。盒投影会重新引入可见误差。保留近端原建议的独立波和最终受理体的波。'),
        ('BASELINES_AND_ERRATA_ZH.md','训练端相同扰动经岭算子后强度也可能改变。两套训练成绩只能在同一输入上比较。210 秒的在线输出需在截止前完整预测，额外补算的历史状态只用作事后对照。')]:
        path=b/file
        if TAG not in path.read_text():
            with path.open('a') as f:f.write(f'\n{TAG}\n\n## 材料退化、开关公差和实物计时\n\n{text} [结果](../{U.name}/denoise/index.html) · [复算](../{U.name}/denoise/handoff.html)\n')
    index=root/'research/index.html'
    if index.exists() and TAG not in index.read_text():
        s=index.read_text()
        old='<!-- PM_P5V2_NATIVE_20261212 -->'
        if old not in s:return
        pos=s.index(old)
        index.write_text(s[:pos]+TAG+f'<section class="card"><h2>端口学习能修复哪些材料细节</h2><p>同一批训练材料、两种误差模型。在 24 件开域材料上逐件比较隐藏端口、带外复波和三维形状。附 12 件闭腔与两件实物跨实例复演。</p><p><a href="{U.name}/denoise/">中文报告</a> · <a href="{U.name}/denoise/gallery.html">切面与逐码复波</a> · <a href="{U.name}/denoise/handoff.html">交接</a></p></section>'+s[pos:])
if __name__=='__main__':apply(Path(sys.argv[1]).resolve())
