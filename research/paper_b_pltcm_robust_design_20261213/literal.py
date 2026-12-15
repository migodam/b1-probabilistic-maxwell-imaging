"""Post-review replay of the winning layout under the literal 3 GHz definition.
The 16³ target, 8³ sphere and common seed match the new screening experiment.
No target under test is used here.
"""
from common_b import *
from fast import FastBox
import codesign,fine,screen
from types import SimpleNamespace
def calc():
    selected=max(csvread(OUT/'legacy.csv'),key=lambda r:float(r['paper3']))['id']
    g=read(d.DATA/'auxiliary.json')[selected]
    out=OUT/'literal';out.mkdir(exist_ok=True)
    ms=[];plans={};info=[];done=[];m=[];hb=[]
    for f in h.FS:
        st=d.clock();b=FastBox(g,f)
        z=b.zp;zb,r=fine.one(b,d.ball(16).reshape((16,)*3))
        assert r<1e-9
        p=h.powers(z,zb,f,h.CODES)
        cal=np.load(d.DATA/'calibration'/f'S1_main_{round(f*1000)}.npz')
        pt=h.powers(cal['z'],cal['zb'],f,h.CODES)
        ps=p*h.GAIN**4 if f==3 else h.powers(z,zb,f,h.CODES,np.arange(len(h.CODES))%16,h.GAIN)
        center,gap=screen.hull([pt,p,ps])
        margin=first_margin(p,f)
        safe(out/f'{f}.npz',z=z,zb=zb,center=center)
        row=dict(id=selected,f=f,legacy_margin=gap,fixed_margin=margin,balanced=0,err_db='',eq=r)
        if margin>0:
            a=(*b.fields(8,True),b.q)
            def chol(M):
                C=np.linalg.cholesky(M)
                return 1,2*np.log(np.diagonal(C,axis1=-2,axis2=-1)).sum(-1)
            old=codesign.model;od=np.linalg.slogdet
            try:
                codesign.model=SimpleNamespace(model=lambda *args:a);np.linalg.slogdet=chol
                cf,echo=codesign.select('S1',f,p,target[f],np.random.default_rng(1213000+round(f*100)))
            except AssertionError:cf=None
            finally:codesign.model=old;np.linalg.slogdet=od
            if cf:
                plans[str(f)]=cf
                row.update(balanced=1,err_db=echo['err_db'])
                cfg=config(plans,f)
                m.append(block(a,f,cfg,np.zeros(512))[0])
                j,hh,_,_=block(a,f,cfg,d.ball(8));done.append(j);hb.append(hh)
            del a
        row.update(d.runtime(st));info.append(row);del b
        d.table(out/'test.csv',info)
    if len(done)==4:
        v0=metric(np.vstack(m),hb,8)
        d.dump(out/'metrics.json',dict(id=selected,empty=v0['rank'],empty_odd=v0['odd'],**metric(np.vstack(done),hb,8)))
        d.dump(out/'plan.json',plans)
    print(info,flush=True)
if __name__=='__main__':calc()
