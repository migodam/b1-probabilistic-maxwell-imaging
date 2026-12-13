"""Independent replay of the on-band prediction from each sealed 8³ estimate.
No updates to estimates. Confirm the saved proxy history cannot win without a raw score."""
from run import *
def verify(arm,cohort,out):
    start=d.clock()
    a,c,packet=inputs(arm,cohort)
    w=np.sqrt([u[2] for u in c])[:,:,None]/h.SIG
    tag=f'{arm}_{cohort}'
    rows=[]
    for j,y in enumerate(packet['y']):
        t=d.clock()
        with np.load(out/tag/f'{j+1:02d}.npz') as f:r=dict(f)
        assert all(np.isfinite(v).all() for v in r.values() if v.dtype.kind!='U')
        assert r['x'].shape==(8,8,8) and r['x16'].shape==(16,16,16) and r['s'].shape==(4,20,10)
        assert r['all_x'].shape==(13,512) and r['all_s'].shape==(13,4,20,10)
        assert r['x16'].min()>=0 and r['x16'].max()<=4
        win=int(r['winner'])
        x=r['x'].ravel()
        assert win==np.argmin(r['score']) and np.array_equal(r['all_x'][win],x)
        assert np.array_equal(r['s'],r['all_s'][win])
        with np.load(inv.fitpath(arm,'main',cohort,'primary','empty',j)) as f:x0=f['x'].ravel()
        assert np.array_equal(r['all_x'][0],x0)
        chi=((abs((r['all_s']-y)*w))**2).sum((1,2,3))
        errors=dict(score_rel=np.max(abs(.5*chi+r['complexity']-r['score'])/(1.+r['score'])),
                    chi_rel=np.max(abs(chi-r['chi'])/(1.+chi)),
                    avg_abs=np.max(abs(coarse(r['x16'])-x)))
        err=0.
        for k,kind in enumerate(r['kinds']):
            if kind=='free':
                xk=x0;fine=repeated(x0)
            else:
                n={'single':1,'pair':2,'shell':2,'triple':3}[kind]
                xk,_,fine=point((kind,r['frame'][k,:n],r['theta'][k,:11*n]))
            err=max(err,np.max(abs(r['all_x'][k]-xk)))
            if k==win:err=max(err,np.max(abs(fine-r['x16'])))
        errors['geom_abs']=err
        signed=[];residual=0.
        for model,cfg in zip(a,c):
            z,_,eta=inv.wave(model,x)
            signed.append(h.block(z,cfg)[0]-h.block(model[0],cfg)[0])
            residual=max(residual,float(eta))
        errors['s_abs']=np.max(abs(np.array(signed)-r['s']))
        assert max(errors.values())<1.e-11 and residual<1.e-8
        rows.append(dict(arm=arm,cohort=cohort,j=j+1,**errors,residual=residual,**d.runtime(t)))
    table(out/f'verify_{tag}.csv',rows)
    cost=d.runtime(start)
    sums=dict(arm=arm,cohort=cohort,n=len(rows),**{k:max(r[k] for r in rows) for k in [*errors,'residual']},**cost)
    table(out/f'audit_{tag}.csv',[sums])
    print(sums,flush=True)
if __name__=='__main__':
    args=arguments()
    for arm in args.arms:verify(arm,args.cohort,args.out)

