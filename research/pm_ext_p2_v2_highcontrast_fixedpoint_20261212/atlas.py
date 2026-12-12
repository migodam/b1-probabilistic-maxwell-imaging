"""Standalone volume explorer using sealed derived contrasts. No waveforms embedded."""
from pathlib import Path
import base64,json,csv
import numpy as np
D=Path(__file__).resolve().parent
A=D.parents[1]/'.artifacts'/D.name
def read(p):return list(csv.DictReader(p.open()))
def material(a):
    x=np.asarray(a,dtype='<f4').ravel()
    n=round(x.size**(1/3))
    assert n**3==x.size and np.isfinite(x).all()
    return {'n':n,'data':base64.b64encode(x.tobytes()).decode()}
def metric(r,keys):
    return [float(r[k]) for k in keys]
def panes():
    db={}
    def add(family,desc,labels,defa,defb,limit,src):
        db[family]=dict(desc=desc,labels=labels,defaults=[defa,defb],limit=limit,src=src,cases={})
        return db[family]['cases']
    names={'shell':'偏心核壳','hollow':'空心立方体','gap':'强耦合双球'}
    def case_title(name):
        s,e=name.split('_e')
        return names[s]+'　εᵣ = '+str(int(e))
    lists=[s+'_e'+e for s in names for e in ('09','06','12')]
    E=D/'cavity/evidence'
    columns=['连续材料误差','体积 IoU','H1 隐藏端口','H2 带外频率']
    if (D/'synthetic/formal/scores24.csv').exists():
        t=read(D/'synthetic/formal/scores24.csv')
        cases=add('开放体 · 12³','24³ 独立测量，12³ 反演。180 秒内的原波选点。H1、H2 为扣空场相对误差。Shape 系列共享双超椭球字典。',columns,
            'DBIM-LM','Port-Wave',12,'synthetic/index.html')
        for name in lists:
            methods={}
            ref=np.load(A/'acquisition/vault'/(name+'.npz'))['x_projected']
            for r in t:
                if r['target']!=name or r['budget']!='wall180':continue
                m=r['method']
                x=np.load(A/'synthetic/formal/predictions/wall180'/(name+'_'+m+'.npz'))['x']
                methods[m]=material(x)|{'metrics':metric(r,['rel_l2','iou_30','h1_contrast_relative','h2_contrast_relative'])}
            assert len(methods)==8
            cases[case_title(name)]=dict(ref=material(ref),refname='24³ 投影',methods=methods)
    for label,pre,dflt,left,desc in [
        ('完整端口闭腔 · 6³','','Port','Bare','26 模 PEC 闭腔，24³ 参考。H1、H2 为清洁扣空场波。Bare 和 Port 仅改变虚拟阻尼路径。'),
        ('提高截止闭腔 · 6³','order_','SoftPort','Mismatch','34 模观测，32³ 参考。Mismatch 用 26 模求逆。此组为模型失效的追加诊断。'),
        ('端口对覆盖 · 6³','cover_','Global','Local','每次只测四个主动口。20 组覆盖端口对，另加四组重复测量。Local 在每个四口上加耗，Global 对拼接出的完整网络加耗。'),
        ('闭腔细化 · 12³','refined_','PortWind','BarePhys','同一 26 模闭腔，在已有起点上使用 12³ 材料和 TV。Phys 为原波路径，Wind 为虚拟耗散续推。')]:
        if not (E/(pre+'scores.csv')).exists():continue
        t=read(E/(pre+'scores.csv'))
        refgrid='32_cut' if pre=='order_' else '24'
        fields=np.load(E/('endpoints.npz' if not pre else pre+'estimates.npz'))
        cases=add(label,desc,columns,left,dflt,12,'cavity/index.html')
        for name in lists:
            methods={}
            if pre=='refined_':ref=fields[name+'_ref24']
            else:ref=np.load(A/'cavity'/refgrid/'vault'/(name+'.npz'))['x']
            for r in t:
                if r['case']!=name or r['reference']!=refgrid or r.get('point','end')!='end':continue
                m=r['method'];prefix='Cover_' if pre=='cover_' else ''
                x=fields[prefix+name+'_'+m]
                methods[m]=material(x)|{'metrics':metric(r,['rel','iou','H1','H2'])}
            cases[case_title(name)]=dict(ref=material(ref),refname=refgrid[:2]+'³ 投影',methods=methods)
    for cohort,desc,base,load,name,fitdir,grid,flag in [
        ('独立随机闭腔 · 6³','18 个预先固定的随机几何。24³ 合成波，四口覆盖。Decode 与 Global 共用同一份拼接网络。','Decode','Global','transfer','transfer/Cover/24/offline','24','Cover_'),
        ('闭腔 70 模 · 6³','32³ 合成波，70 模重拟合。这里的误差均在同阶留出数据上评估。','Bare','Port','depth','depth/n32_k70/offline','n32_k70_pred70','')]:
        if not (E/(name+'_scores.csv')).exists():continue
        cases=add(cohort,desc,columns,base,load,12,'cavity/index.html')
        z=np.load(E/(name+'_estimates.npz'))
        tab=read(E/(name+'_scores.csv'))
        for s in read(E/(name+'_systems.csv')):
            if name=='transfer' and s['n']!='24':continue
            if name=='depth' and (s['n']!='32' or s['k']!='70'):continue
            key=s['case']
            caption=('随机材料 '+key[-2:]+'　εᵣ = '+s['eps'] if name=='transfer' else case_title(key))
            ref=np.load(A/'cavity'/fitdir/(key+'.npz'))['x']
            meth={}
            for r in tab:
                if r['case']!=key or r['reference']!=grid:continue
                m=r['method']
                meth[m]=material(z[flag+key+'_'+m])|{'metrics':metric(r,['rel','iou','H1','H2'])}
            cases[caption]=dict(ref=material(ref),refname=s['n']+'³ 投影',methods=meth)
    if (E/'large_scores.csv').exists():
        z=np.load(E/'large_estimates.npz')
        tab=read(E/'large_scores.csv')
        for k in ('70','114'):
            cases=add('闭腔 '+k+' 模 · 12³','32³ 独立测量。12³ 直接 TV 反演，Bare 和 Port 从同一均匀初值出发。Warm 使用同阶 6³ 端口法的估计。',columns,'Bare','Port',12,'cavity/index.html')
            for key in lists[::3]:
                methods={}
                for r in tab:
                    if r['case']!=key or r['reference']!='32' or r['k']!=k:continue
                    m=r['method']
                    methods[m]=material(z[key+'_'+k+'_'+m])|{'metrics':metric(r,['rel','iou','H1','H2'])}
                cases[case_title(key)]=dict(ref=material(z[key+'_ref32']),refname='32³ 投影',methods=methods)
    if (E/'replication_scores.csv').exists():
        z=np.load(E/'replication_estimates.npz')
        tab=read(E/'replication_scores.csv')
        for cohort,group in [('replica','独立确认'),('random','旧组重拟合')]:
            cases=add('端口对覆盖 · 12³ · '+group,
                '26 模，四口拼接，共同 TV 先验。参考显示 24³ 的体积平均以便逐格比较。数值按未投影的 24³ 真材和原码留出计算。',
                ['细格相对误差','细格体积 IoU','H1 隐藏端口','H2 带外频率'],'Bare','Port',12,'cavity/index.html')
            for name in sorted(set(r['case'] for r in tab if r['cohort']==cohort)):
                methods={}
                for r in tab:
                    if r['case']!=name or r['reference']!='24':continue
                    label=name+'　εᵣ = '+r['eps']
                    m=r['method']
                    methods[m]=material(z[name+'_'+m])|{'metrics':metric(r,['fine_rel','fine_iou','H1','H2'])}
                assert len(methods)==4
                cases[label]=dict(ref=material(z[name+'_ref24']),refname='24³ 投影',methods=methods)
    E=D/'fresnel/evidence'
    if (E/'summary.csv').exists() and (E/'materials.npz').exists():
        cases=add('Institut Fresnel · 24³','标称材料由公开几何和介电常数构造。两项波误差均为 7.50–8.00 GHz 的相对误差。H¹ 标记附加梯度先验。',['标称材料误差','体积 IoU','带外 PP','带外 TP'],
            'LM','Port-Cayley',7,'fresnel/index.html')
        z=np.load(E/'materials.npz')
        for name,key in [('TwoCubes','target-01'),('CubeSpheres','target-03')]:
            methods={}
            for r in read(E/'summary.csv'):
                if r['target']!=name:continue
                label=('H¹ ' if r['phase']=='h1' else '')+r['arm']
                x=z[f"{key}_{r['phase']}_{r['arm']}"]
                methods[label]=material(x)|{'metrics':metric(r,['real_contrast_relative_l2','iou_in_box','out_pp_rel','out_tp_rel'])}
            cases[name]=dict(ref=material(z[key+'_ref']),refname='名义几何',methods=methods)
    for study in db.values():
        for v in study['cases'].values():
            assert set(study['defaults'])<=set(v['methods'])
            assert all(v['ref']['n']==m['n'] for m in v['methods'].values())
    return db
if __name__=='__main__':
    db=panes()
    template=(D/'atlas_template.in').read_text()
    (D/'atlas.html').write_text(template.replace('/*ARCHIVE*/{}',json.dumps(db,ensure_ascii=False,separators=(',',':'),allow_nan=False)))
    print('atlas',len(db),sum(len(s['cases']) for s in db.values()))

