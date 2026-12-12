"""Create an offline, post-seal 3-D material and Walsh resolution viewer."""
from gallery import *
import base64
def pack(a,cap):
    y=np.asarray(a,dtype=np.float64)
    b=np.rint(y*(65535./cap)).clip(0,65535).astype('<u2')
    assert np.isfinite(y).all() and np.max(abs(y-b.astype('f8')*cap/65535.))<=.50001*cap/65535.
    return base64.b64encode(b.tobytes()).decode('ascii')
def render():
    verify()
    cases=[];cost=timer()
    material=records('scores')
    for group in ('moment','old'):
        for i,(n,title) in enumerate(GROUPS[group]):
            with np.load(truthfile(group,n)) as z:gt=z['x_fine']
            orig=gt.reshape(12,2,12,2,12,2).var((1,3,5))
            center=np.array(np.unravel_index(orig.argmax(),orig.shape),int)
            case=dict(key=n,title=title,sample=group,center=center.tolist(),truth=pack(gt,5.5))
            for db in (70,80):
                v={}
                for a in ('A','X'):
                    with np.load(Y/f'results/{group}/{group}{i:02}_{db}_{a}.npz') as p:
                        if a=='A':
                            v['lev']=pack(-np.log10(p['lev'].clip(1.e-12,1)),12.)
                            for k in ('frozen','proposal','base_material'):v[k]=pack(p[k],5.5)
                        for k in ('end_material','learned'):v[a+'_'+k]=pack(p[k],5.5)
                        row=unique(material,group=group,arm=a,snr=db,target=n)
                        v[a+'_metrics']=[float(row[key]) for key in ['native_l2','native_iou','h1_sigma','h2_sigma']]
                case[str(db)]=v
                cost()
            cases.append(case)
    tpl=(D/'blocks.template.html').read_text()
    assert len(cases)==12 and tpl.count('__PANELS__')==1
    target=D/'blocks.html'
    target.write_text(tpl.replace('__PANELS__',json.dumps(cases,ensure_ascii=False,separators=(',',':'))))
    print('blocks',len(cases),target.stat().st_size)
if __name__=='__main__':render()
