"""Manufactured optima with active coordinate and mean bounds and a nonzero data multiplier."""
from metric import *
def run():
    rng=np.random.default_rng(19241184)
    out=[]
    for tau in (8.,64.):
        m=rng.uniform(.01,3.95,216);m[0]=.35;m[2::11]=0.;m[5::13]=4.
        lo,hi=interval(m)
        u=full(m)
        means=np.where(np.arange(216)%3==0,lo,np.where(np.arange(216)%3==1,hi,m))
        q=project(rng.normal(2.,2.,size=(216,8)),means)
        target=q.ravel()[REV]
        sign=np.where(means==lo,1.,np.where(means==hi,-1.,0.))
        normal=sign[:,None]*rng.uniform(.1,1.,(216,1))+((q==0).astype(float)-(q==4))*rng.uniform(.2,1.,q.shape)
        guide=project(rng.normal(size=q.shape),m).ravel()[REV]
        damp=2.
        force=PENALTY*(target-guide)+(tau-PENALTY)*full(means-m)+damp*(target-u)
        desired=(normal.ravel()[REV]-force)
        J=rng.normal(size=(400,len(u)))/20.
        J[0]=desired/80.
        r=-J@(target-u);r[0]+=80.
        y,info=response_qp(m,u,J,r,guide,tau,damp)
        delta=float(abs(y-target).max())
        assert delta<1e-7 and info['kkt']<1e-7
        raw=rng.normal(2.,1.2,(216,8))
        active=(m>0.)&(m<4.)
        raw=raw[active];ma=m[active]
        eta=(tau-PENALTY)/(PENALTY+damp)
        z=metric_project(raw,ma,eta)
        mask,scale=tangent_factor(z,ma,eta)
        def root(v):
            v=mask*v
            return v-mask*(v.sum(1)*scale)[:,None]
        vector=rng.normal(size=z.shape)
        true=root(root(vector))
        epsilon=1e-6
        diff=(metric_project(raw+epsilon*vector,ma,eta)-metric_project(raw-epsilon*vector,ma,eta))/(2*epsilon)
        gap=float(np.linalg.norm(diff-true)/np.linalg.norm(true))
        assert gap<1e-6
        a,b=filter_guide(m,J,guide,.25)
        row=dict(**info,max_difference=delta,derivative_relative=gap,visible_gap=b['dual_filter_gap'],
                 active_lower=int((q==0).sum()),active_upper=int((q==4).sum()),blocks=len(means),
                 active_mean=int(((lo==means)|(hi==means)).sum()))
        print(row,flush=True)
        out.append(row)
    write_json(BASE/'manufactured.json',as_json(out))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
