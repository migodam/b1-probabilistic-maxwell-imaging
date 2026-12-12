"""Register the additional independent panel, exact port operators and caveats."""
import csv,sys
from pathlib import Path
U=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(U))
from register import add
G='pm_p5v2_offset_panel_20261212'
ROOT='research/'+U.name
SRC='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-overlapping-20261212'
TAG='<!-- PM_P5V2_NATIVE_20261212 -->'
def apply(root):
    b=root/'research/experiment_handbook'
    add(b/'COHORTS.csv',[(G,'Inv_SLAM P5-v2 跨块界面，Zheng Huijie 端口设计，Sol 造波','三分量 VIE 仿真','6 件独立连续几何，70/80 dB 同件配对',
        '24³ 场，16 口，4 频 24 码，H1 两隐藏口，H2 4.60 GHz','复算包',
        'offset_panel/legal/offsetNN.npz 当前档 coded 测量及实分量标准差，公共名义设计',
        '几何冻结后一次造波。禁止用于训练、调参及跨档输入。首次封存评分后已曝光',
        '.artifacts/'+U.name,ROOT,'offset_panel/PROTOCOL_ZH.md','native/score_panel.py 先核对封存后离线计分',SRC)])
    obs=[]
    with (U/'offset_panel/observations.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['group']==G
            obs.append([G,r['material'],r['observation'],'confirmation','offset_panel/'+r['path'],
            f"{r['snr']} dB。两档共享标准噪声。配套独立 H1/H2 只在整批封存后开放"])
            for h in ('h1','h2'):
                obs.append([G,r['material'],r['observation']+'_'+h,'sealed-holdout',
                    f"offset_panel/vault/{r['material']}.npz#{h}_{r['snr']}",
                    '四频两隐藏探头 768 项' if h=='h1' else '4.60 GHz，240 项上三角'])
    assert len(obs)==36
    add(b/'OBSERVATIONS.csv',obs,2)
    ops=[('projective_five','recover','CPU','完整入射出射子空间的五标准校准，含普通 LFT 极点与扰动证书','仅小矩阵代数检验，仪表需能读取相应波对','native/frames.py'),
         ('phase','make','CPU','23³ 完整重叠块，八格点相位平均的盒约束先验','读取冻结子格权重，单一相位、只留斜率及恒等对照','phase_prior/guide.py'),
         ('fine_dual','compressed / dual / refine','Colab CUDA','13,824 个实变量，开路互易切线和 1,088 维对偶，完整波验收',
          '共同前段及终端读出全额计费，另计同进程条件分支、冷进程和训练','native/physical.py'),
         ('pec_response','Response.polish','Colab CPU','高 Q 闭腔拟合波引导的均值及块内细节响应',
          '强物理直接起点重算，210 秒含名义装配与双留出读出','cavity_response/response.py'),
         ('tp_margin','analyse / run','CPU','实测 6,561 键 TP 两预测排序到打平边界的最小扰动',
          '固定已封存端点的离线诊断，不能据此修正增益或换端点','native/fresnel_margin/margins.py')]
    add(b/'OPERATORS.csv',[(f'pm_p5v2_{k}_20261212',entry,device,desc,t,ROOT+'/'+p,ROOT+'/'+p) for k,entry,device,desc,t,p in ops])
    for file,text in [('README.md',f'{G} 六件首次检验，原高分组与此前确认组仅作复演。独立计数按材料，70 与 80 dB 属于配对条件。'),
         ('OPERATORS_ZH.md','相同的四频 16 口装置，无论开关码数多少，互易开路量至多有 1,088 个独立实坐标。薄 QR 去掉的是当前切线正交分量。受理与计分必须保留所有原始复读数。'),
         ('BASELINES_AND_ERRATA_ZH.md','母合同 12³ 体平均误差、粗格重复 IoU 与真实 24³ 材料误差、原生 IoU 分列。既有 native4 用粗格误差与细格 IoU，本轮另以 fine4 记录两项均在细格计算。高 Q 闭腔须对比直接均值和确定性三线性细化。实测共相位翻转角是参考波扰动边界，不能当作测得的仪器漂移。')]:
        path=b/file
        if TAG not in path.read_text():
            with path.open('a') as f:f.write(f'\n{TAG}\n\n## 全域细网材料与端口可辨识性\n\n{text} [结果](../{U.name}/native/index.html) · [复算](../{U.name}/native/handoff.html)\n')
    index=root/'research/index.html'
    if index.exists() and TAG not in index.read_text():
        s=index.read_text()
        old='<!-- PM_P5V2_SUBCELL_20261212 -->'
        if old not in s:return
        pos=s.index(old)
        index.write_text(s[:pos]+TAG+f'<section class="card"><h2>三维材料细化与端口可辨识性</h2><p>开放 24³ 材料自由度，用 18 件材料逐件检查内部结构、隐藏接收和带外复波。附实物排序稳定性、闭腔反例及全材料盒的可辨识性证明。</p><p><a href="{U.name}/native/">中文报告</a> · <a href="{U.name}/native/gallery.html">三维切面和逐码复波</a> · <a href="{U.name}/native/handoff.html">复算</a></p></section>'+s[pos:])
if __name__=='__main__':apply(Path(sys.argv[1]).resolve())
