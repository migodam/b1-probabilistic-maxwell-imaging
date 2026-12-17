"""Produce the three registry fragments for this study. Never change an old archive."""
from pb_ops import *
group='pb_tap_final_20261217'
d=HERE.relative_to(REPO).as_posix();a='.artifacts/'+HERE.name
source='https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/'+d+'/Paper_B_Gemini.pdf'
def register():
    cohort=[dict(dataset=group,origin='Huijie Zheng 与 Inv_SLAM，原几何和材料已曝光，本轮重算',
        kind='RWG–VSIE、边元、局部材料谱和逐码扫频',population='一个标定球及其有损版本，扫频复用已揭盲的目标 1，旧评分十件',
        contract='固定馈带三档网格、原 1968 边冻结计划、四频共 120 装配列、复材料和 101 点扫频',
        access='https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/research/paper_b_tap_final_audit_20261217',
        online_fields='仅标称激励、场微分及两项标定功率。目标 1 仅限离线机制诊断',
        role='离线数值证书、初始方向机制和失败边界。没有新盲样本',workspace_dir=d,repo_dir=d,
        reference='RESULTS_FOR_PAPER_B_ZH.md',offline_scoring='verify_csv.py',source=source)]
    entries=[]
    def add(obj,tail,ver,path,note):
        entries.append(dict(dataset=group,object_id=obj,observation_id='pb17/'+obj+'/'+tail,
                            version=ver,path=path,parent_or_note=note))
    for p in sorted((OUT/'fields').glob('*.npz')):
        tag,n,f=p.stem.split('_',1)[0],p.stem.split('_',1)[1].rsplit('_',1)[0],p.stem.rsplit('_',1)[1]
        with np.load(p) as z:
            for bg,key in [('empty','z'),('sphere','z8'),('sphere16','z16')]:
                if key not in z:continue
                obj='pb_reference_'+('empty' if bg=='empty' else 'sphere')
                add(obj,f'{n}/{tag}/{f}/{bg}/ports','virtual chamber '+tag,a+'/fields/'+p.name,
                   ('有损球 1.5-j0.3，' if tag=='LOSS' and key=='z8' else '')+'已曝光数值标定，读取 '+key)
    for n in ('G3','S2'):
        for bg,obj in [('empty','pb_reference_empty'),('sphere','pb_reference_sphere'),('target1','pb16_target_01')]:
            add(obj,f'{n}/plan/nominal/2700-3000-3150-3400to3600by2/{bg}/ports','e5scan',a+'/e5/'+n+'.npz','旧几何与材料，事后无噪诊断，20 码共同扫频')
    assert len(entries)==len(set(x['observation_id']for x in entries))
    write('OBSERVATIONS.csv',entries);write('COHORTS.csv',cohort)
    op=[('gap','gapfield.py','run','CPU','实体条带固定宽度均匀印加场，空腔和含损耗球','主网格和反向剖分场量分别计费'),
        ('echo','joint.py','pair','CPU','20 码最小驻留的支持函数与双回波构造','同时处理四种布局与网格组合'),
        ('bound','bounds.py','run','CPU','共享装配回归、全码本投影尾上界','每证人四频共 26244 态，切点 0 至 144'),
        ('spec','pb_ops.py','sv','CPU','实和复对比度材料微分及装配投影','四频一次联合消元，另计奇子空间'),
        ('scan','e5scan.py','process','T4','3.4 至 3.6 GHz 复阻抗重解','逐布局记录节点、求解、直接核对及峰值显存'),
        ('phase','e5analysis.py','main','CPU','逐码共分母拟合与扣空方向角','离线，已知目标，不计入成像')]
    write('OPERATORS.csv',[dict(operator='pb17_'+k,entry=entry,device='Colab '+dev if k!='phase' else dev,
        workload=work,accounting=bill,workspace_file=d+'/'+file,repo_file=d+'/'+file) for k,file,entry,dev,work,bill in op])
    old=csvrows(ABC/'data/B_observations.csv')
    for n,f,bg in product(LABEL,TONES,['empty','sphere']):
        obj='pb_reference_'+bg
        old.append(dict(dataset='pb_absolute_20261216',object_id=obj,observation_id=f'{obj}/{n}/F3/{f}/{bg}/ports',
          version='field model F3',path=f'.artifacts/{ABS.name}/fem/{n}_F3_{f}_{bg}.npz',
          parent_or_note='固定几何，局部真空反应。8³ 与 16³ 为同一参考球。'))
    write('existing_observations.csv',old)
    print(len(entries),'new observation identifiers')
if __name__=='__main__':register()

