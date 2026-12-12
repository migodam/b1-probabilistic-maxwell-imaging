"""Append P1 entries to the existing handbook. No historical rows are replaced."""
from pathlib import Path
import argparse
import csv
HERE=Path(__file__).resolve().parent
SLUG=HERE.name
STEM='research/'+SLUG
MARKER='<!-- PM_P1_PFSOM_20261212 -->'
TAG='pm-ext-p1-pfsom-20261212'
REPO='https://github.com/migodam/b1-probabilistic-maxwell-imaging'
SITE='https://migodam.github.io/b1-probabilistic-maxwell-imaging/'+STEM+'/'
FAMILY='pfsom_fresnel_angles_20261212'

def register(root):
    hb=root/'research'/'experiment_handbook'
    def rows(file,key,values):
        path=hb/file
        with path.open(newline='') as stream:
            reader=csv.DictReader(stream)
            old={r[key] for r in reader}
            idx=reader.fieldnames.index(key)
            size=len(reader.fieldnames)
        with path.open('a',newline='') as stream:
            out=csv.writer(stream,lineterminator='\n')
            for val in values:
                assert len(val)==size
                if val[idx] not in old:
                    out.writerow(val)
    def note(file,title,body):
        path=hb/file
        if MARKER not in path.read_text():
            with path.open('a') as out:
                out.write('\n\n'+MARKER+'\n\n## '+title+'\n\n'+body+'\n')
    rows('COHORTS.csv','dataset',[[FAMILY,'Institut Fresnel，Geffrin 与 Sabouroux。由 Inv_SLAM 对已曝光官方实测 PP 划分角度',
           '开放域三维实测的角度留出','TwoCubes 和 CubeSpheres 两件，沿用原数据',
           '4 GHz PP，Tx 方位 0°，Rx 方位为 60° 的整数倍，另计交集；24³',
           REPO+'/releases/tag/'+TAG,'原 PP 掩码扣除整源整接收并集；标尺独立',
           '额外角度诊断，原 13 频主合同保持',STEM,STEM,'fresnel/FREEZE_ZH.md','fresnel/score.py',SITE]])
    views=[]
    for obj,idx in [('TwoCubes','01'),('CubeSpheres','03')]:
        for part in ('train','receiver','source','both'):
            views.append([FAMILY,obj,'fresnel3d_'+obj+'_iop_processed/pfsom/4000/'+part,
                          '4 GHz PP/'+part,'online_verified/iop_processed/target-'+idx+'_fit.npz',
                          '父族 fresnel3d_iop2009_pp13_tp5_20261208，按 fresnel/contract.py 的 angle_mask 从实际行选取。'])
    rows('OBSERVATIONS.csv','observation_id',views)
    ops=[
      ('pfsom_highres_20261212','Band / optimize','四频匹配波共同电流，逐码 SOM 和 FFT-TSOM，原无源 Fisher 及原波重跑',
       '48 s 采集与 48 s 在线独立记账，网络、试步及原 VIE 复验计时','highres/current_a.py'),
      ('pfsom_cavity_20261212','PF / Coded / current_fit','216 体素闭腔和开域 20 码，辅助电流和弱非零材料分解',
       '12 s 和 45 次，逐材料重解，留出另记','cavity/current.py'),
      ('pfsom_fresnel_20261212','CurrentBlock / fit_current','无开关实测 13 频逐源接收谱与 Fourier 补空间，24³→48³',
       'M4 210 s，原状态验收，额外 4 GHz 角度诊断','fresnel/fit.py')]
    rows('OPERATORS.csv','operator',[[name,item,'Apple M4 CPU',detail,pay,STEM+'/'+path,STEM+'/'+path] for name,item,detail,pay,path in ops])
    rows('OPERATORS.csv','operator',[
      ['pfsom_fresnel_gpu_20261212','table / solve / run','Colab Tesla T4 / CuPy',
       '按原键对两件实物三个封存材料端点独立复算 48³ 带外 TP，同一核、FP64 批量求解',
       '组间共享入射与核装配，独立留出读出实际费用另列',
       STEM+'/fresnel/t4_readout.py',STEM+'/fresnel/check_t4.py']])
    links=f'[中文报告](../{SLUG}/index.html) · [理论](../{SLUG}/theory.html) · [复算](../{SLUG}/handoff.html)'
    note('README.md','P1　开关寄生口与共同电流反演',
         '六件多频、六件开闭腔和两件 Fresnel 实物。依次查找 pm_highres3d_20261211、pmjac10_216、'
         'fresnel3d_iop2009_pp13_tp5_20261208 和补充角度视图 '+FAMILY+'。'+links)
    note('OPERATORS_ZH.md','PF-SOM 多码电流坐标',
         '由匹配波共同电流重算加载切线，按实际码和掩码锁定局部谱，余部以本构方程消差。'
         '消除主动方向后的条件秩单独报告。查 pfsom_highres_20261212、pfsom_cavity_20261212、pfsom_fresnel_20261212。'+links)
    note('BASELINES_AND_ERRATA_ZH.md','端口盲电流与材料弱方向',
         '寄生增量空间须先投影到主动空间的正交补。复互易反馈在盲输入上消失，输出落在共轭空间。'
         '3 GHz 闭腔的 82.3% 指真锚材料切线的旧终点误差份额。检验压制须同时看弱方向平方误差除整件真材平方范数、内部与未见复波。'+links)
    index=root/'research/index.html'
    if index.exists() and MARKER not in index.read_text():
        src=index.read_text()
        pos=src.index('<main>')+len('<main>')
        card=MARKER+f'\n<section class="card"><h2>PF-SOM · 三态端口与电流可辨性</h2><p>多码能分辨多少寄生方向？在三维多频、闭腔和开放域实测中核算材料误差、隐藏接收和带外复波。</p><p><a href="{SLUG}/">中文报告</a> · <a href="{SLUG}/theory.html">推导与反例</a> · <a href="{SLUG}/handoff.html">数据与复现</a></p></section>\n'
        index.write_text(src[:pos]+card+src[pos:])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    register(p.parse_args().root)
