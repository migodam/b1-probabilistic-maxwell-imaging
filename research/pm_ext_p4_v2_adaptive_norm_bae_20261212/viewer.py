"""Stand-alone inspection of projected materials, volume and the actual held waves."""
from plots import *
from score_images import loc,MEAS
def pack(x):return np.round(x.ravel(),5).tolist()
def per_code(w,v,k):
    e=(w-v[k+'_70'])/(np.sqrt(2)*v[k+'_sigma_70'])
    if k=='h1':values=np.mean(abs(e)**2,axis=(0,2,3))
    else:
        a,b=np.triu_indices(4)
        values=np.mean(abs(e[:,a,b])**2,axis=-1)
    return np.sqrt(values)
def row(p,r,n,ref):
    d={k:float(r[k]) for k in MEAS}
    d['x']=pack(move(p['x'],n))
    for k in ['h1','h2']:
        values=per_code(p[k],ref,k)
        np.testing.assert_allclose(np.sqrt(np.mean(values**2)),d[k+'_sigma'],rtol=1.e-9)
        d[k]=np.round(values,5).tolist()
    d['max_h2']=float(values.max())
    return d
def generate():
    for g in 'ac':assert (OUT/f'image_{g}_seal.json').exists()
    cases={}
    labels=['四立方体','偏心芯壳','空心立方体','双立方体','交叉条','渐变壳']
    a=read(RESULTS/'images.csv');f=read(RESULTS/'faults.csv')
    exa=read(RESULTS/"refine_A.csv");exc=read(RESULTS/"refine_C.csv")
    b=extract(read(RESULTS/'fixed.csv'),readout='original')
    full=read(RESULTS/'budget_endpoints.csv')
    for n in (16,12):
        for i,t in enumerate(TARGETS):
            ref=vault(n,t);x=ref['x_projected']
            z={'truth':pack(x),'center':[int(np.argmax((x**2).sum(tuple(j for j in range(3) if j!=k)))) for k in range(3)]}
            for v in METHOD:
                key,d=raw(n,t,v);tag=dict(n=n,target=t,view=v)
                z[v]=[row(d[m],extract(b,arm=m,**tag)[0],n,ref) for m in ('x','BAE')]
                z[v].extend(row(arrays(loc(key,'base',m)),extract(a,arm=m,**tag)[0],n,ref) for m in ('mid','fine'))
                for m in ('repeat','adapt'):
                    meta=extract(exa,arm=m,**tag)[0]
                    z[v].append(row(arrays(loc(key,'base',m)),meta,n,ref)|dict(trigger=int(meta['trigger']),m=int(meta['m'])))
            if n==12:
                for k in range(5):
                    rolls=extract(f,target=t,k=k,mode='parent');key=rolls[0]['key']
                    z['c'+str(k)]=[row(arrays(loc(key,m,u)),extract(rolls,arm=u,method=m)[0],n,ref)
                          for m,u in [('base','heat'),('base','mid'),('auto','cool'),('auto','mid')]]
                    for m in ('base','auto'):
                        meta=extract(exc,method=m,key=key)[0]
                        z['c'+str(k)].append(row(arrays(loc(key,m,'adapt')),meta,n,ref)|dict(trigger=int(meta['trigger']),m=int(meta['m'])))
                    for m in ('base','auto'):
                        meta=extract(full,method=m,key=key,arm='fixed23')[0]
                        z['c'+str(k)].append(row(arrays(loc(key,m,'fixed23')),meta,n,ref))
            cases[f'{n}-{i}']=z
    fresh=read(RESULTS/'fresh.csv')
    for i in range(200,206):
        u=f'u{i}';j=OUT/'fresh';ref=arrays(j/'vault'/(u+'.npz'))
        x=ref['x_projected'];labels.append('新件 '+str(i))
        z={'truth':pack(x),'center':[int(np.argmax((x**2).sum(tuple(j for j in range(3) if j!=k)))) for k in range(3)]}
        for v in METHOD:
            z[v]=[]
            for m in ('cool','mid','repeat','adapt'):
                f,=(j/'image').glob(f'{u}_{v}_*_{m}.npz')
                meta=extract(fresh,target=u,view=v,arm=m)[0]
                z[v].append(row(arrays(f),meta,12,ref)|dict(trigger=int(meta['trigger']),m=int(meta['m'])))
        cases['12-'+str(i-194)]=z
    four=read(RESULTS/'four_choices.csv')
    for i in range(300,306):
        j=OUT/'four';ref=arrays(j/'vault'/f'u{i}.npz');x=ref['x_projected'];labels.append('四码新件 '+str(i))
        z={'truth':pack(x),'center':[int(np.argmax((x**2).sum(tuple(h for h in range(3) if h!=k)))) for k in range(3)],'c4':[]}
        for name in ('heat','correct','plain23','correct23','gate','alert_gate'):
            meta=extract(four,target=f'u{i}',route=name)[0]
            p=arrays(j/'image'/f"c{i}_{meta['method']}_{meta['arm']}.npz")
            z['c4'].append(row(p,meta,12,ref)|dict(m=int(meta['m'])))
        cases['12-'+str(i-288)]=z
    body=(HERE/'viewer_template.txt').read_text()
    data=json.dumps(dict(labels=labels,colors=SHADES,cases=cases),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    (HERE/'viewer.html').write_text(body.replace('_DATA_P4_',data))
    print('Viewer contains',sum(len(v)-2 for v in cases.values()),'paired comparisons')
if __name__=='__main__':generate()
