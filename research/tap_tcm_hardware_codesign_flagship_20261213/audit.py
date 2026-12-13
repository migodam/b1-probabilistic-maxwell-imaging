"""Independent replay of dwell constraints, current, derivative, nominal saved active fits."""
import hardware as h,design as d,model,stage,instrument as ins,invert as v
from design import np,la
import json
def verify():
    out=[]
    mats=json.loads((d.DATA/'frozen_layout.json').read_text())
    for name in ['S1','S2','S3']:
        for f in h.FS:
            st=d.clock();c,r,w=h.plan(name,f);cfg=h.config(name,f);l,ix,_,t=cfg
            z,b=stage.cal('S1' if name=='S1' else mats['chosen'],f)
            assert len(np.unique(np.c_[r,c],axis=0))==20 and min(w)>=.01 and abs(w.sum()-20)<1.e-8
            if f==3:assert not r.any()
            # Eliminate the passive port set by Schur reduction instead of a 12x12 inverse.
            J=[];ret=[]
            for a,zz in enumerate([z,b]):
                sols=[]
                for k,ia in enumerate(ix):
                    ib=h.OTHERS[r[k]];B=zz[np.ix_(ia,ib)]
                    M=zz[np.ix_(ia,ia)]+np.diag(l[k,ia])
                    C=zz[np.ix_(ib,ib)]
                    T=la.solve(C+np.diag(l[k,ib]),B.T)
                    i=np.empty((12,4),complex)
                    i[ia]=2*np.sqrt(50)*la.inv(M-B@T);i[ib]=-T@i[ia]
                    sols.append(np.eye(4)-np.sqrt(50)*i[ia])
                    if a==0:
                        J.append(t*i)
                        N=la.inv(C+(50+1j*h.tune(f).imag)*np.eye(8))
                        Sab=100*la.solve(M-B@N@B.T,B@N)
                        u=l[k,ib]-1j*h.tune(f).imag
                        ret.append(t*t*Sab@np.diag((u-50)/(u+50))@Sab.T)
                if a==0:S=np.array(sols)*t*t
                else:DS=h.upper(np.array(sols)*t*t-S)
            pred,j=h.block(z,cfg)
            rec=max(d.rel(pred,h.upper(S)),d.rel(j,np.stack(J)),d.rel(DS,h.block(b,cfg)[0]-pred))
            p=np.array([w@np.mean(abs(np.array(ret))**2,(1,2)),w@np.mean(abs(DS)**2,1)])/20
            db=max(abs(10*np.log10(p/np.array(mats['targets'][str(f)]['point']))))
            A=model.model(ins.metal(name),f)
            x=np.full(512,.45);u=np.random.default_rng(8821).standard_normal(512)
            zp,E=d.material(A,x)
            der=d.jac(E,h.block(zp,cfg)[1],A[-1])@u
            eps=1.e-4
            fp,fm=[h.block(d.material(A,x+e*u)[0],cfg)[0] for e in [eps,-eps]]
            fd=d.rel(der,((fp-fm)/(2*eps)).ravel())
            norm=max(la.svdvals(s)[0] for s in S)
            assert rec<1.e-11 and fd<2.e-5 and db<1.e-5 and norm<=1+1.e-11
            out.append(dict(arm=name,f=f,schur=rec,central=fd,db=db,norm=norm,**d.runtime(st)))
            del A
    return out
def refit():
    out=[]
    for name in ['S1','S2','S3','VV']:
        m,c=v.build(name)
        for group in ('new','confirm'):
            p=dict(np.load(ins.runpath(name,'main',group)))
            for j in range(8):
                st=d.clock()
                pr=v.Raw(m,c,p,j,'empty',name);fit=np.load(v.fitpath(name,'main',group,'primary','empty',j))
                B,r,z,raw,res=pr.evaluate(fit['x'])
                err=max(d.rel(z,fit['z']),d.rel(raw,fit['raw']))
                cost=.5*r@r+v.penalty(fit['x'],'primary')[0]
                assert err<1.e-6 and abs(cost/fit['cost']-1)<1.e-5
                out.append(dict(arm=name,cohort=group,n=j+1,waves=err,objective=abs(cost/fit['cost']-1),res=res,**d.runtime(st)))
    return out
def detcheck():
    import codesign,split
    # Cross-check each log determinant via Cholesky. Same greedy path on this machine.
    def checked(M):
        L=np.linalg.cholesky(M)
        return 1,2*np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)
    orig=np.linalg.slogdet
    layout=json.loads((d.DATA/'frozen_layout.json').read_text())
    rows=[]
    try:
        np.linalg.slogdet=checked
        for alt in (False,True):
            rng=np.random.default_rng(131219 if alt else 20261213)
            for f in (h.FS if alt else [3.,2.7,3.15,3.5]):
                st=d.clock()
                pool=[split.pool(n,f) for n in ('S1','S2','S3')] if alt else stage.pool(layout['chosen'],f)
                target=split.screen.hull(pool)[0] if alt else np.array(layout['targets'][str(f)]['point'])
                for arm,P in zip(('S1','S2','S3'),pool):
                    a,row=codesign.select(arm,f,P,target,rng,(split.actual,split.gain(arm,f)) if alt else None)
                    stored=json.loads((split.DB if alt else d.DATA/'plans.json').read_text())[arm][str(f)]
                    dev=max(float(np.max(abs(a[k]-np.asarray(stored[k])))) for k in a)
                    rows.append(dict(split=alt,arm=arm,f=f,delta=dev,**d.runtime(st)));st=d.clock()
    finally:np.linalg.slogdet=orig
    return rows
if __name__=='__main__':
    for name,func in [('physics',verify),('active',refit),('cholesky',detcheck)]:
        tab=func();d.table(d.DATA/('audit_'+name+'.csv'),tab)
        print(name,len(tab),tab[-1],flush=True)

