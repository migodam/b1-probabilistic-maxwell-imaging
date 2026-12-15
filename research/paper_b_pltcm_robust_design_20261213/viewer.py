"""A portable comparison of all frozen primary estimates. No interpolation."""
from common_b import *
import base64,acquire
from fit_b import fitpath
from matplotlib.colors import LinearSegmentedColormap,to_hex
from collections import defaultdict
proj=Path(os.getenv('PB_PROJ_DATA',HERE/'projection/data'))
cmap=LinearSegmentedColormap.from_list('material',['#14283c','#26658c','#15968a','#77be8b','#ebe186','#ff994b','#f35431'])
db={'lut':[to_hex(cmap(i/255)) for i in range(256)],'sets':{}}
def rec(x,r=None):
    x=np.asarray(x)
    q=np.clip(np.round(255*x/4),0,255)
    q=np.where(x>=.3,np.maximum(q,20),np.minimum(q,19)).astype('uint8')
    obj=dict(n=len(x),x=base64.b64encode(q.tobytes()).decode())
    if r:obj['m']=[round(float(r[k]),7) for k in ['rel','IoU','inside','bg_rms','volume','H','O']]
    return obj
def add(key,title,rows,note,pre,aux=False):
    x,ids=acquire.truth('confirm' if key in ('confirm','ref8','lot8') else 'new')
    if key not in ('new','confirm') and not aux:x=[d.resample(a,8) for a in x]
    data=dict(truth=[rec(a) for a in x]);labels={};ids=list(map(str,ids))
    methods={'E':'直接扣空','S':'标定球软权','G':'残差门控','A':'初解软权','H':'标定球硬投影'}
    design={'S1':'基准','S2':'原非对称阵列','Flat':'S2 平顶','G013':'D · TCM · PL','G019':'消元 D','R003':'随机错高','R006':'随机错高','R007':'最远间距','G024':'低频 E','B031':'原候选单频 H','G031':'粗筛 D','M030':'粗筛 E','M008':'细网 TCM'}
    for r in rows:
        j=ids.index(r['id']);a=r['arm'];n=a
        if aux:
            m=r['method'];n=a+m;labels[n]=a+'  '+methods[m]
            p=proj/'fits'/f"{a}_{key}_{r.get('chosen',m)}_{j+1:02d}.npz"
        else:
            labels[n]=n+'  '+design.get(n,'');p=fitpath(n,key,j)
        x0=np.load(p)['x'].reshape((8,)*3)
        data.setdefault(n,[None]*8)[j]=rec(x0,r)
    assert all(all(v) and len(v)==8 for v in data.values()) and all(q in labels for q in pre)
    db['sets'][key]=dict(name=title,ids=ids,names=sorted(labels.items()),pre=pre,note=note,data=data)
def run(path):
    a=defaultdict(list);b=defaultdict(list)
    for r in csvread(OUT/'samples.csv'):a[r['key']].append(r)
    for v0 in [proj/'samples.csv',proj/'lots'/'samples.csv']:
        for r in csvread(v0):b[r['env']].append(r)
    for key,lbl in [('new','首批'),('confirm','确认批')]:
        add(key,'等回波 · '+lbl,a[key],'所有布局重新选码双配平。B031 和首批 M008 为补充。',['S1','G013'])
    for k,t in [('lot8','八台独立模拟装配'),('ref8','确认批标称'),('tol100','首批联合偏差'),('main','首批标称'),('tol50','首批半量程'),('fine','细金属失配')]:
        add(k,'原码本 · '+t,b[k],'母研究原码。门控只用主动残差。',['S2E','S2G' if k in ('lot8','ref8') else 'S2S'],True)
    for k,t in [('nom8','无扰动'),('elec8','电路'),('tilt8','倾角及电路'),('place30','仅位移 0.30 mm'),('m05','联合 0.05 mm'),('m10','联合 0.10 mm'),('m30','联合 0.30 mm'),('m50','联合 0.50 mm')]:
        add(k,'工差同格 · '+t,a[k],'8³ 配对试验，真装配扣空，标称阵列反演。',['G013','G019'])
    from cross_fit import path as weighted
    ext=csvread(OUT/'cross/samples.csv')
    for k,label in [('m30','联合 ±0.30 mm'),('nom8','同格无扰动'),('new','首批跨格')]:
        old=db['sets'][k]
        group=dict(old,name='软权交叉 · '+label,note='原始主动波相同，门控由白化残差决定。',names=[],pre=['G013_E','G013_S'],data=dict(truth=old['data']['truth']))
        for r in ext:
            if r['key']!=k:continue
            tag=r['arm'];n,m=tag.split('_');j=group['ids'].index(r['id'])
            t={'E':'直接扣空','S':'标定球软权','G':'残差门控'}[m]
            if tag not in group['data']:
                group['names'].append([tag,n+'  '+t])
                group['data'][tag]=[None]*8
            f=(weighted if r['chosen']=='S' else fitpath)(n,k,j)
            group['data'][tag][j]=rec(np.load(f)['x'].reshape((8,)*3),r)
        assert all(all(q) for q in group['data'].values())
        db['sets']['cross_'+k]=group
    from start_fit import path as sphere_start
    from transfer_fit import path as holds
    for k,title in [('new','首批'),('confirm','第二批'),('nom8','同格'),('lot16','跨网格装配')]:
        islot=k=='lot16'
        prior=db['sets']['confirm' if islot else k]
        block=dict(prior,name=('标定球软权 · ' if islot else '初值对照 · ')+title,note='追加的配对重放，未用真值或端口留出选解。',names=[],pre=(['G013_S','G024_S'] if islot else [n+'_'+q for n in (['G013'] if k=='confirm' else ['G019']) for q in ['zero','sphere']]),data=dict(truth=prior['data']['truth']))
        for r in csvread(OUT/('transfer' if islot else 'starts')/'samples.csv'):
            if r['key']!=k:continue
            tag=r['arm'];n,m=tag.split('_');j=block['ids'].index(r['id'])
            label={'zero':'全零初值','sphere':'标定球初值','E':'直接扣空','S':'标定球软权','G':'残差门控'}[m]
            if tag not in block['data']:
                block['names'].append([tag,n+'  '+label])
                block['data'][tag]=[None]*8
            f=holds(n,r['chosen'],j) if islot else (sphere_start if m=='sphere' else fitpath)(n,k,j)
            block['data'][tag][j]=rec(np.load(f)['x'].reshape((8,)*3),r)
        assert all(all(q) for q in block['data'].values())
        db['sets']['extra_'+k]=block
    tpl=(HERE/'viewer_template.html').read_text()
    path.write_text(tpl.replace('__DATA__',json.dumps(db,separators=(',',':'),ensure_ascii=False,allow_nan=False)))
    print(len(db['sets']),'paired settings',sum(len(q['names'])*8 for q in db['sets'].values()),'estimates')
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'explore.html')
