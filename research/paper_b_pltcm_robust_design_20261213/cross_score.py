"""Frozen comparison of direct, calibrated and conditional solves."""
from common_b import *
from cross_fit import root,path,envs,names
from score_b import evaluate,aggregate,compare
from fit_b import fitpath
methods='ESG'
def get_choices():
    raw=csvread(OUT/'samples.csv')
    return {(r['key'],r['arm'],r['id']):r for r in raw}
def run():
    assert all(path(n,k,j).exists() for k in envs for n in names() for j in range(8))
    raw=get_choices()
    data=[];more=[];by=[]
    for k in envs:
        for n in names():
            hs=[];oo=[]
            for j in range(8):
                s,h1,o1=evaluate(n,k,j,48,path)
                if s['stop']=='limit':more.append(evaluate(n,k,j,144,path)[0])
                hs.append(h1);oo.append(o1)
                r=raw[(k,n,s['id'])]
                use=float(r['training'])>1.25
                for m,u in zip(methods,(r,s,s if use else r)):
                    row={z:(v0 if z in ('id','stop','arm','key') else float(v0)) for z,v0 in u.items()}
                    row.update(arm=n+'_'+m,chosen='S' if u is s else 'E')
                    if m=='G' and use:
                        for col in ('sec','cpu','setup','nfev'):row[col]+=float(r[col])
                    data.append(row)
            safe(root/f'reads_{k}_{n}.npz',H=hs,O=oo)
            by.append(dict(key=k,arm=n,uses=sum(q['chosen']=='S' for q in data[-24:] if q['arm']==n+'_G')))
    for name,rs in [('samples',data),('summary',aggregate(data)),('paired',compare(data)),('gate',by),('continued',more)]:
        if rs:d.table(root/(name+'.csv'),rs)
def verify():
    tab=csvread(root/'samples.csv')
    assert len(tab)==432
    items={(r['key'],r['arm'],r['id']):r for r in tab}
    err=[]
    for n in names():
        q=np.load(root/f'{n}.npz')
        assert q['checks'].max()<1.e-7
        B=q['B']
        for k in envs:
            ids=[r['id'] for r in tab if r['key']==k and r['arm']==n+'_S']
            assert len(ids)==8
            for j,i in enumerate(ids):
                r,s,g=[items[(k,n+'_'+m,i)] for m in methods]
                assert g['chosen']==('S' if float(r['training'])>1.25 else 'E')
                pick=items[(k,n+'_'+g['chosen'],i)]
                for col in ('rel','IoU','H','O','training','volume','inside','bg_rms'):
                    assert abs(float(pick[col])-float(g[col]))<1e-10
                x=np.load(path(n,k,j))
                if str(x['stop'])=='limit':assert path(n,k,j,144).is_file()
                raw=d.real(x['raw'].ravel())
                # Reconstruct the weighted objective using the nuisance normal equation.
                theta=la.solve(B.T@B+3*np.eye(B.shape[1]),B.T@raw,assume_a='pos')
                expected=.5*(la.norm(raw-B@theta)**2+3*la.norm(theta)**2)+v.penalty(x['x'],'primary')[0]
                err.append(abs(expected-float(x['cost']))/expected)
                u,h1,o1=evaluate(n,k,j,48,path)
                for col in ('rel','IoU','H','O','training','volume','inside','bg_rms'):
                    assert abs(float(s[col])-float(u[col]))<1e-6
                with np.load(root/f'reads_{k}_{n}.npz') as hh:
                    assert la.norm(hh['H'][j]-h1)+la.norm(hh['O'][j]-o1)<1.e-6
    print('Conditional comparisons',len(tab),'max objective difference',max(err))
    assert max(err)<1.e-7
if __name__=='__main__':
    if '--check' in sys.argv:verify()
    else:run()
