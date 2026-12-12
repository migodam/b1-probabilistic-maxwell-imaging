"""Offline interactive readers for the two disjoint cohorts."""
from grade import verify,Z
from prefix import *
from offline import getcsv
from atlas import encode
import importlib.util
names=dict(conf00='新 · 三叶偏心核',conf01='新 · 四叶扭壳',conf02='新 · 螺旋管',conf03='新 · 异质开缝环',
           conf04='新 · 连续渐变体',conf05='新 · 双介质曲面',eccentric_core_shell='旧 · 偏心核壳',
           hollow_cube='旧 · 空心立方体',four_cubes='旧 · 四立方体',two_cubes='旧 · 双立方体',
           crossed_bars='旧 · 交叉棒',graded_shell='旧 · 渐变壳')
def view_center(n,x):
    if n in ('eccentric_core_shell','conf00'):return np.rint(np.argwhere(x>3.9).mean(0)).astype(int).tolist()
    if n in ('four_cubes','two_cubes','crossed_bars','graded_shell'):
        return dict(four_cubes=[6,17,7],two_cubes=[7,10,13],crossed_bars=[12,11,15],graded_shell=[13,12,12])[n]
    if n.startswith('conf'):return np.rint(np.argwhere(x>=.3).mean(0)).astype(int).tolist()
    return [12,12,12]
def value(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def build():
    verify()
    spec=importlib.util.spec_from_file_location('volume_color',U/'fresnel/figures.py')
    tools=importlib.util.module_from_spec(spec);spec.loader.exec_module(tools)
    lut=(tools.CMAP(np.linspace(0,1,256))[:,:3]*255).round().astype(int).tolist()
    rows=getcsv(Z/'scores.csv')
    past=[r for r in getcsv(E/'scores.csv') if (r['arm'],r['stage']) in (('PM','full'),('Fisher','full'),('A','fine'))]
    for r in past:
        r.update(group='old')
        if r['arm']=='A':r['arm']='V2'
    looks={};store={}
    for n in names:
        g='new' if n.startswith('conf') else 'old'
        with np.load((SRC if g=='old' else J/'confirmation')/'vault'/f'{n}.npz') as t:
            obj=store[n]=dict(truth=encode(t['x_fine']),waves={})
            looks[n]=view_center(n,t['x_fine'])
            for db in ('70','80'):
                def trace(h1,h2):
                    a=(h1-t['h1_blank'])[:,:,0,0]/(np.sqrt(2)*float(t['h1_sigma_'+db]))
                    b=(h2-t['h2_blank'])[:,0,1]/(np.sqrt(2)*float(t['h2_sigma_'+db]))
                    z=np.vstack((a,b))
                    return np.stack((z.real,z.imag),axis=1).round(6).tolist()
                obj['waves'][db]=trace(t['h1_'+db],t['h2_'+db])
                for r in rows+past:
                    if (r['target'],r['snr'])!=(n,db):continue
                    a,stage=r['arm'],r['stage']
                    if a in ('Fisher','V2'):continue
                    if a in ('RAW','CAL') and stage!='n5':continue
                    key=f'{db}_{a}_{stage}'
                    if a=='PM':
                        with np.load(SRC/'predictions'/f'{n}_{db}_pm_one_stage.npz') as data:
                            x,h1,h2=[data[k][1] for k in ('x','h1','h2')]
                    else:
                        with np.load(K/'results'/g/f'{n}_{db}_{a}.npz') as data:
                            x,h1,h2=[data[stage+'_'+k] for k in ('material','h1','h2')]
                    obj[key]=[encode(x),*[float(r[k]) for k in ('rel_l2','iou_30','h1_sigma','h2_sigma','native_iou','charged_s')]]
                    obj['waves'][key]=trace(h1,h2)
    out=(here/'atlas.template.html').read_text().replace('__LUT__',value(lut)).replace('__DATA__',value(store))
    out=out.replace('__NAMES__',value(names)).replace('__LOOKS__',value(looks))
    (here/'atlas.html').write_text(out)
    points=[]
    for g in ('new','old'):
        for db in ('70','80'):
            for n in [g,*[k for k in names if k.startswith('conf')==(g=='new')]]:
                ok=[r for r in rows+past if g==r['group'] and db==r['snr'] and (n==g or n==r['target'])]
                for a,stage in sorted({(r['arm'],r['stage']) for r in ok}):
                    sub=[r for r in ok if (r['arm'],r['stage'])==(a,stage)]
                    assert len(sub)==(6 if g==n else 1)
                    def median(k):return round(float(np.median([float(v[k]) for v in sub])),7)
                    vals={k:median(k) for k in ('charged_s','rel_l2','iou_30','native_iou','h1_sigma','h2_sigma')}
                    points.append(dict(s=int(db),n=n,a=a,t=stage,count=sum(int(r['joint4']) for r in sub),**vals))
    opts=dict(new='新组 · 六件中位',old='旧组 · 六件中位',**names)
    f=(here/'frontier.template.html').read_text().replace('__POINTS__',value(points)).replace('__NAMES__',value(opts))
    f=f.replace("get('case').value==='all'", "['new','old'].includes(get('case').value)")
    f=f.replace("d.n==='all'", "['new','old'].includes(d.n)")
    (here/'frontier.html').write_text(f)
    print(len(points),'operating points /',len(store),'objects')
if __name__=='__main__':build()
