"""Physical replay for the promoted set and the original Eq. (17) finalists."""
from common_b import *
from fast import FastBox
import codesign
from types import SimpleNamespace
from promote import base
def check(name):
    st=d.clock();p=base(name);plan=read(p/'plan.json') if (p/'plan.json').exists() else None
    empty=[];ball=[];powers=[];dw=0.;lencheck=0;mx=0.;outside=False
    for f in h.FS:
        path=p/f'{f}.npz'
        if not path.exists():continue
        raw=np.load(path);a=assembled(name,f)
        powers_all=h.powers(raw['z'],raw['zb'],f,h.CODES)
        if first_margin(powers_all,f)<=0:
            outside=True
            assert not plan
            break
        old=codesign.model
        codesign.model=SimpleNamespace(model=lambda *args:a)
        try:cf,row=codesign.select('S1',f,powers_all,target[f],np.random.default_rng(1213000+round(f*100)))
        except AssertionError:
            assert not plan
            lencheck+=1;break
        finally:codesign.model=old
        if plan is None:continue
        for k in cf:dw=max(dw,float(np.max(np.abs(cf[k]-np.asarray(plan[str(f)][k])))))
        cfg=config(plan,f)
        w=cfg[2]
        assert w.min()>=.035-1e-7 and w.max()<=10.000001 and abs(w.sum()-20)<1e-7
        c=np.array(plan[str(f)]['codes'])
        assert len(set(map(tuple,c)))==20
        z,zb=raw['z'],raw['zb']
        off=h.first(z,f,c)
        dp=h.upper(h.drive(zb,*cfg[:2])[0]-h.drive(z,*cfg[:2])[0])
        pcheck=w@np.stack([np.mean(abs(off)**2,axis=(1,2)),np.mean(abs(dp)**2,axis=1)],1)/20
        powers.append((10*np.log10(pcheck/target[f])).tolist())
        mx=max(mx,d.rel(z,a[0]))
        for mats,x in [(empty,np.zeros(512)),(ball,d.ball(8))]:mats.append(block(a,f,cfg,x)[0])
    ans=dict(id=name,valid=bool(plan),outside=outside,failed=lencheck,delta=dw,imp_err=mx,echo=0.,Efull=0.,s_last=0.,s_next=0.)
    if plan:
        assert dw<1e-7 and mx<1e-8
        ref=read(p/'metrics.json')
        s=la.svdvals(np.vstack(empty))*np.sqrt(5.12);r=sum(s>=1)
        sb=la.svdvals(np.vstack(ball))*np.sqrt(5.12)
        assert r==ref['empty'] and sum(sb>=1)==ref['rank']
        ans.update(echo=np.max(abs(np.array(powers))),Efull=sb[-1],s_last=s[r-1],s_next=s[r])
        safe(p/'verify.npz',empty=s,ball=sb,db=powers)
    else:assert outside or lencheck
    ans.update(**d.runtime(st));print(name,dw,round(ans['sec'],1),flush=True)
    return ans
def historic():
    old=csvread(d.DATA/'selection.csv')
    geo=read(d.DATA/'auxiliary.json')
    result=[]
    for r in old:
        name=r['name'];ts=d.clock();A=[];H=[]
        for f in h.FS:
            if name in ('S1','B010'):a=assembled('S1' if name=='S1' else 'S2',f)
            else:
                b=FastBox(geo[name],f);a=(*b.fields(8,True),b.q);del b
            j,k,_,_=block(a,f,basecfg(f),d.ball(8));A.append(j);H.append(k)
        out=metric(np.vstack(A),H,8)
        p=dict(id=name,paper3=out['PL3'],code4=out['PL4'],original=float(r['score']),delta=abs(out['PL4']-float(r['score'])),**d.runtime(ts))
        assert p['delta']<1e-4
        result.append(p);print(p,flush=True)
        d.table(OUT/'legacy.csv',result)
def chol(M):
    L=np.linalg.cholesky(M)
    return 1,2*np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)
if __name__=='__main__':
    if 'old' in sys.argv:historic()
    if 'check' in sys.argv:
        orig=np.linalg.slogdet
        try:
            np.linalg.slogdet=chol
            rows=[]
            for r in csvread(OUT/'trials.csv'):
                rows.append(check(r['id']))
                d.table(OUT/'recheck.csv',rows)
        finally:np.linalg.slogdet=orig
