"""Offline viewer of the projected materials and the two held wave residuals."""
import json
import numpy as np
from a_score import OUT,HERE,read,TARGETS,store,prefix,METHOD,verify,WORK
from a_figures import SHADES
def pack(x):return np.round(x.ravel(),5).tolist()
def per_code(w,v,k):
    e=(w-v[k+'_70'])/(np.sqrt(2)*v[k+'_sigma_70'])
    if k=='h1':values=np.mean(abs(e)**2,axis=(0,2,3))
    else:
        a,b=np.triu_indices(4)
        values=np.mean(abs(e[:,a,b])**2,axis=-1)
    return np.sqrt(values)
def generate():
    verify()
    rows=read(OUT/'a_endpoints.csv')
    labels=['四立方体','偏心芯壳','空心立方体','双立方体','交叉条','渐变壳']
    cases={}
    for n in [16,12]:
        for i,t in enumerate(TARGETS):
            with np.load(store(n)/'vault'/f'{t}.npz') as truth:
                x=truth['x_projected']
                obj={'truth':pack(x),'center':[int(np.argmax((x**2).sum(tuple(j for j in range(3) if j!=k)))) for k in range(3)]}
                for view,m in METHOD.items():
                    item=[]
                    for u in ['v8_full','L2','scalar','BAE']:
                        row=next(r for r in rows if (r['n'],r['target'],r['view'],r['arm'])==(str(n),t,view,u))
                        d={key:float(row[key]) for key in ['rel_l2','fine_rel_l2','target_interior_rel_l2','background_rms','volume_ratio','h1_sigma','h2_sigma','train_rms','extra_s','nfev']}
                        if u=='v8_full':
                            with np.load(store(n)/'predictions'/f'{t}_70_{m}.npz') as p:
                                a={k:p[k][-1] for k in ('h1','h2','x')}
                        else:
                            with np.load(WORK/'a'/f'{prefix(n,t,view)}_{u}.npz') as p:
                                a={k:p[k] for k in ('h1','h2','x')}
                        d['x']=pack(a['x'])
                        for h in ['h1','h2']:
                            rms=per_code(a[h],truth,h)
                            np.testing.assert_allclose(np.sqrt(np.mean(rms**2)),d[h+'_sigma'],rtol=1.e-9)
                            d[h]=np.round(rms,5).tolist()
                        item.append(d)
                    obj[view]=item
                cases[f'{n}-{i}']=obj
    body=(HERE/'viewer_template.txt').read_text()
    data=json.dumps(dict(labels=labels,colors=SHADES,cases=cases),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    (HERE/'viewer.html').write_text(body.replace('_DATA_P4_',data))
    print('viewer cases',len(cases),'held code RMS and material maps',len(cases)*8)
if __name__=='__main__':generate()
