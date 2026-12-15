"""Only imports the nominal Maxwell model, calibration sphere and legal y."""
from tangent import *
class Weighted(inv.Raw):
    def __init__(self,models,cfg,packet,j,arm,method,u,s):
        super().__init__(models,cfg,packet,j,'empty',arm)
        self.method=method
        if method!='E':
            self.u=u
            self.v=u*factors(s,method)[None,:]
    def evaluate(self,x):
        J,r,z,v,err=super().evaluate(x)
        if self.method!='E':
            J-=self.v@(self.u.T@J)
            r-=self.v@(self.u.T@r)
        return J,r,z,v,err
def inspect(A,B,u,s):
    rng=np.random.default_rng(125550)
    r=rng.standard_normal(len(A))
    proj=apply(u,s,'H',r)
    soft=apply(u,s,'S',r)
    w=apply(u,s,'S',soft)
    invcheck=d.rel(w+B@(B.T@w)/3,r)
    idem=d.rel(apply(u,s,'H',proj),proj)
    assert max(invcheck,idem)<1.e-7
    info=dict(B_rank=int(sum(s>s[0]*1.e-6)),B_max=float(s[0]),B_min=float(s[-1]),
              idempotence=idem,matrix_check=invcheck)
    spectra={'B':s}
    for method in ('E','H','S'):
        J=apply(u,s,method,A)
        t=J.reshape(len(J),-1,8)
        odd=((t[:,:,:4]-t[:,:,7:3:-1])/np.sqrt(2)).reshape(len(J),-1)
        for name,M in ((method,J),(method+'_odd',odd)):
            x=la.svdvals(M)*.1*np.sqrt(A.shape[-1])
            info[name+'_rank']=int(sum(x>=1))
            spectra[name]=x
        info[method+'_power']=float(np.sum(J*J)/np.sum(A*A))
    return info,spectra
def init_sphere(arm,models):
    st=d.clock()
    A,B=make_tangent(arm,models,d.ball(8))
    u,s=split(B)
    info,spec=inspect(A,B,u,s)
    np.savez_compressed(DATA/f'sphere_{arm}.npz',matrix=B,**spec)
    info.update(d.runtime(st))
    d.dump(DATA/f'sphere_{arm}.json',info)
    print(arm,info,flush=True)
    return u,s
def fit(arm,models,cfg,packet,j,env,method,u,s,long=False):
    path=fitpath(arm,env,method,j,long)
    if path.exists():return
    pre=d.clock()
    if method=='A':
        base=fitpath(arm,env,'E',j)
        x=np.load(base)['x']
        _,B=make_tangent(arm,models,x)
        u,s=split(B)
        np.savez(SCR/f'adapt_{arm}_{env}_{j+1:02d}.npz',matrix=B)
    st=d.clock()
    problem=Weighted(models,cfg,packet,j,arm,method,u,s)
    limit=144 if long else 48
    result=inv.solve(problem,'primary',limit)
    cost=d.runtime(st)
    full=d.runtime(pre)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**result,s=s,**cost,wall_all=full['sec'],cpu_all=full['cpu'],limit=limit)
    tmp.replace(path)
    print('fit',arm,env,method,j+1,result['stop'],len(result['hist']),round(cost['sec'],3),
          round(full['sec'],3),round(cost['MiB']),flush=True)
def run(arm):
    assert all((prefix(arm,f)/'assembly_v2.json').exists() for f in h.FS)
    fd=json.loads((DATA/f'fd_{arm}.json').read_text())
    assert max(fd[k] for k in ('geom','el','mat','all'))<5.e-5
    st=d.clock()
    models,cfg=inv.build(arm)
    prep=d.runtime(st)
    d.dump(DATA/f'load_{arm}.json',prep)
    u,s=init_sphere(arm,models)
    for env in ENVS:
        packet=read_y(arm,env)
        for method in METHODS:
            for j in range(len(packet['y'])):
                fit(arm,models,cfg,packet,j,env,method,u,s)
                if np.load(fitpath(arm,env,method,j))['stop']=='limit':
                    fit(arm,models,cfg,packet,j,env,method,u,s,True)
if __name__=='__main__':
    for arm in ARMS: run(arm)
