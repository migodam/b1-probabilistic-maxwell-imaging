"""Signed path contributions to finite prediction loss, retaining the quadrature remainder."""
from assess import *
def contributions(q,n,t,v):
    key,p=raw(n,t,v);ref=vault(n,t)
    s=arrays(OUT/'spectra'/(key+'.npz'));a=arrays(OUT/'paths'/f'{key}_{q}.npz')
    rows=[]
    for h in ('h1','h2'):
        e=unit(h,p['x'][h]-ref[h+'_70'],ref)
        delta=unit(h,p['BAE'][h]-p['x'][h],ref)
        def add(z):return np.concatenate([z,(delta-z.sum(0))[None]])
        chunks=add(unit(h,a['d'+h],ref))
        local=add(unit(h,s['d'+h][5:-1],ref))
        def parts(m):return np.mean((m.conj()*(2*e+delta)).real,axis=tuple(range(1,len(m.shape))))
        vals=parts(chunks);first=parts(local)
        actual=sq(e+delta)-sq(e)
        assert abs(vals.sum()-actual)<1.e-6
        for i,(u,y) in enumerate(zip(chunks,local)):
            rows.append(dict(n=n,target=t,view=v,held=h,q=q,band=i,wall=float(a['wall']),defect=a['cost'][3],device=str(a['device']),
                       actual=actual,contribution=vals[i],local_mixed=first[i],rms=np.sqrt(sq(u)),linear_rms=np.sqrt(sq(y))))
    return rows
def score():
    f=[];redo=[];d=[]
    for n in (12,16):
        for j,t in enumerate(TARGETS):
            for i,v in enumerate(METHOD):
                block=contributions(8,n,t,v);f.extend(block)
                if max(r['rms'] for r in block if r['band']==5)>.05:
                    redo.append(f'{n},16,{j*2+i}')
                    if (OUT/'paths'/f'n{n}_{j}_{v}_16.npz').exists():
                        f.extend(contributions(16,n,t,v))
                    else:d.append(redo[-1])
    csvout('paths',f)
    groups=group(f,['n','view','held','q','band'],['actual','contribution','rms','linear_rms','wall'])
    for row in groups:
        x=[p for p in f if all(row[k]==p[k] for k in ('n','view','held','q','band'))]
        for k in ('contribution','actual','rms','linear_rms'):row['mean_'+k]=np.mean([p[k] for p in x])
        row['max_rms']=max(p['rms'] for p in x)
    csvout('paths_summary',groups)
    (OUT/'more.txt').write_text(' '.join(redo)+'\n')
    print('Paths',len(f),'supplement required',len(redo),'pending',' '.join(d))
    if d:sys.exit(3)
if __name__=='__main__':score()
