"""Offline test of causes of zero-start failure. Never feeds data to start_fit."""
from start_fit import *
from score_b import evaluate,aggregate,compare
from acquisition import noise
import acquire
def evaldiagnose(n):
    ts=d.clock();a,c=modelset(n)
    cal=v.Raw(a,c,dict(y=np.zeros((1,4,20,10),complex)),0,'empty',n)
    J=cal.evaluate(np.zeros(512))[0]
    weights=np.sqrt(np.array([q[2] for q in c]))[:,:,None]/h.SIG
    rows=[]
    for k,ns in groups().items():
        if n not in ns:continue
        cohort='confirm' if k=='confirm' else 'new'
        X,ids=acquire.truth(cohort)
        for j,i in enumerate(ids):
            x=d.resample(X[j],8).ravel()
            y=d.real((loady(n,k,j)*weights).ravel())
            clean=y-d.real(noise(cohort)[j].ravel())/h.SIG
            ms=cal.evaluate(x)[1]
            zero=np.load(fitpath(n,k,j));warm=np.load(path(n,k,j))
            obj=.5*la.norm(y-ms)**2+v.penalty(x,'primary')[0]
            # Positive inner product corresponds to a descending data term.
            rows.append(dict(arm=n,key=k,id=i,cos_data=cosine(J@x,clean),cos8=cosine(J@x,ms),
                delta=la.norm(clean-ms)/40,at_proj=la.norm(y-ms)/40,at_zero=la.norm(y)/40,
                zero_start=la.norm(zero['raw'])/40,ball_start=la.norm(warm['raw'])/40,
                cost_proj=obj,cost_zero=float(zero['cost']),cost_ball=float(warm['cost']),
                better=float(warm['cost'])<float(zero['cost']),cheaper_proj=obj<float(zero['cost']),
                projection=d.geometry(x.reshape((8,)*3),X[j])['rel']))
    return rows,dict(arm=n,**d.runtime(ts))
def run():
    assert all(path(n,k,j).exists() for k,ns in groups().items() for n in ns for j in range(8))
    raw={(r['arm'],r['key'],r['id']):r for r in csvread(OUT/'samples.csv')}
    results=[];more=[];by=[];cost=[]
    for n in groups()['new']:
        u,t=evaldiagnose(n)
        by.extend(u);cost.append(t)
    for k,ns in groups().items():
        for n in ns:
            hs=[];oo=[]
            for j in range(8):
                s,h0,o0=evaluate(n,k,j,48,path)
                if s['stop']=='limit':more.append(evaluate(n,k,j,144,path)[0])
                hs.append(h0);oo.append(o0)
                r=raw[(n,k,s['id'])]
                for m,q in zip(('zero','sphere'),[r,s]):
                    row={z:(v0 if z in ('id','stop','arm','key') else float(v0)) for z,v0 in q.items()}
                    row.update(arm=n+'_'+m);results.append(row)
            safe(root/f'reads_{k}_{n}.npz',H=hs,O=oo)
    paired=[q for q in compare(results) if q['arm'].endswith('_sphere') and q['arm'].split('_')[0]==q['other'].split('_')[0]]
    for label,rows in [('diagnosis',by),('diagnosis_time',cost),('samples',results),('summary',aggregate(results)),('paired',paired),('continued',more)]:
        if rows:d.table(root/(label+'.csv'),rows)
def verify():
    rows=csvread(root/'samples.csv')
    assert len(rows)==368
    err=0.
    for r in rows:
        n,m=r['arm'].split('_')
        if m=='zero':continue
        k=r['key'];j=int(r['id'].split('_')[-1])-1
        q,u,w=evaluate(n,k,j,48,path)
        assert r['id']==q['id']
        with np.load(root/f'reads_{k}_{n}.npz') as p:
            err=max(err,la.norm(p['H'][j]-u),la.norm(p['O'][j]-w))
        for col in ('rel','IoU','H','O','inside','bg_rms','training','volume'):err=max(err,abs(float(q[col])-float(r[col])))
        if q['stop']=='limit':assert path(n,k,j,144).exists()
    print('Sphere starts',len(rows)//2,'max difference',err)
    assert err<1.e-6
if __name__=='__main__':
    if '--check' in sys.argv:verify()
    else:run()
