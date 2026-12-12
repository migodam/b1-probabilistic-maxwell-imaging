"""Register only this follow-up and preserve manually maintained handbook sections."""
from register import NAME,PATH,HERE,read,add
from pathlib import Path
import importlib.util,sys
FAMILY='pm_p2_v2_resonance_20261212'
MARK='<!-- PM_P2_V2_RESONANCE_20261212 -->'
URL='https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p2-v2-resonant-20261212'
def update(root,web):
    hb=root/'research/experiment_handbook'
    rows=read('resonance/observations.csv')
    assert len(rows)==len({r['observation_id'] for r in rows})==186
    add(hb/'COHORTS.csv',[(FAMILY,'Inv_SLAM PEC 矢量模态，新增几何由 Sol 生成','Q=500，16 模态端口，114 模',
        '9 个已曝光条件，独立 12 件混合形状与单独 10 件高对比空心体',
        '六频有噪，32³ 主参考，24³ 重积分，16×16 完整端口','公开复算包',
        'legal/tXX.npz 中唯一 data，均匀起步，不传几何标识','三族先验，逐次原波复核，H1 两探针，H2 4.23 GHz',
        '.artifacts/'+NAME+'/resonance',PATH+'/resonance','OBS_ZH.md','各批 offline，32³ 与 24³ 分列',URL)])
    add(hb/'OBSERVATIONS.csv',[list(r.values()) for r in rows],2)
    spec=[('moments','Cosine','CPU','PEC 模态积与连续余弦矩','114 模只使用 681 个余弦积分，精确常值体元与伴随','resonance/moments.py'),
          ('shape','run_surface','Colab CPU','高对比三族盲形状精修','同一三族，原波选点，允许保留体素','resonance/surface.py'),
          ('bright','witness','CPU','软约束端口材料下降界','只适用于直接全可见亮块，隐模另测','resonance/bright.py'),
          ('null','proof','CPU','两件不交高对比材料的等响应证书','24³、32³ 和连续矩分别相等','resonance/invisible.py'),
          ('open','Waves','Colab L4','独立 22³ 开域全波与材料界面','匹配网格读出单列，不进入估计选择','synthetic2/wave.py'),
          ('real','Adaptive','Colab GPU','实测软电流消元与源组信赖项','两件实物，训练 PP 与带外 TP 分开','fresnel2/prior2.py')]
    add(hb/'OPERATORS.csv',[('pm_p2_v2_resonance_'+a+'_20261212',b,c,d,e,PATH+'/'+f,PATH+'/'+f) for a,b,c,d,e,f in spec])
    for name,txt in [('README.md',f'用 {FAMILY} 复算 114 模强散射的联合门。三批不要混池，固定几何有曝光史。开域和 Fresnel 沿用旧观测，同一物体跨轮不增加独立样本。'),
                    ('OPERATORS_ZH.md','114 模材料矩经过有限余弦积分。更换虚拟阻尼能改变非线性轨迹，无法打破模态矩完全相同的材料对。实测以同一物理场复核，开域的独立网与匹配网读出分列。'),
                    ('BASELINES_AND_ERRATA_ZH.md','硬电流 CIE 在闭腔和开域应用不同内核。固定预测跨两个真值同时低于相对误差 t，要求真值波差严格小于 t 乘两个扣空场范数之和。实测 TwoCubes 原生 LM 后续降低 PP 仍可损害带外 TP，不能用已见 TP 反选较早一步。')]:
        p=hb/name
        if MARK not in p.read_text():
            with p.open('a',encoding='utf8') as f:
                f.write(f'\n\n{MARK}\n## 114 模闭腔的盲测与端口可见性\n\n{txt} [报告](../{NAME}/resonance/index.html) · [定理](../{NAME}/resonance/theory.html) · [切片](../{NAME}/resonance/viewer.html)\n')
    if web:
        home=root/'research/index.html'
        s=home.read_text()
        if MARK not in s:
            pivot='<!-- PM_P2_V2_20261212 -->'
            assert pivot in s
            card=MARK+f'<section class="card"><h2>高对比反演的收敛条件和不可见材料</h2><p>114 模闭腔、独立新形状和高对比空心体。端口耗散、软电流、连续界面与真实 Fresnel 带外复验。</p><p><a href="{NAME}/resonance/">中文报告</a> · <a href="{NAME}/resonance/theory.html">证明</a> · <a href="{NAME}/resonance/viewer.html">三维对照</a> · <a href="{NAME}/handoff.html">复现</a> · <a href="{URL}">归档</a></p></section>'
            home.write_text(s.replace(pivot,card+'\n'+pivot,1))
        mod=importlib.util.spec_from_file_location('handbook_site',hb/'render_site.py')
        r=importlib.util.module_from_spec(mod);mod.loader.exec_module(r)
        generated={}
        r.write_page=lambda page,title,body,source:generated.update({page:body})
        r.main()
        for key in ('index.html','operators.html','errata.html','catalog.html'):
            page=hb/key
            original=page.read_text()
            if MARK in original:continue
            if key=='catalog.html':
                group=[row for row in generated[key].splitlines() if row.startswith('<article data-entry><h3><code>pm_p2_v2_resonance_')]
                assert len(group)==1+len(spec)
                for pivot,entries in [('<h2>算子与实现入口</h2>',group[:1]),('<script>const rows=',group[1:])]:
                    assert pivot in original
                    original=original.replace(pivot,MARK+'\n'+'\n'.join(entries)+'\n'+pivot,1)
            else:
                body=generated[key].split(MARK,1)[1].strip().split('</p>',1)[0]+'</p>'
                assert body.startswith('<h2') and NAME in body and '</main>' in original
                original=original.replace('</main>',MARK+'\n'+body+'\n</main>',1)
            page.write_text(original)
    print('resonance',len(rows),'observation identifiers registered')
if __name__=='__main__':update(Path(sys.argv[1]),'--site' in sys.argv)

