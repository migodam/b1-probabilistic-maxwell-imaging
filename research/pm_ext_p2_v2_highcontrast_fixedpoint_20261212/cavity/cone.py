"""Post-seal diagnostics. No inverse routine may import this module."""
from model import *
def run():
    rows=[]
    for p in sorted((BASE/'formal').glob('*_Port.npz')):
        name=p.stem.rsplit('_',1)[0]
        with np.load(BASE/'24/vault'/(name+'.npz')) as a:xt=a['x']
        with np.load(BASE/'24/legal'/(name+'.npz')) as a:op=Fit(a['data'])
        states=np.load(p)['xs']
        trace=list(csv.DictReader(p.with_suffix('.csv').open()))
        plans=[(int(r['stage']),int(r['index']),int(r['nf']),float(r['h'])) for r in trace if r['reason']=='start']
        plans+=[(0,0,6,h) for h in [2.55,1.,.65,.27,.09]]
        for stage,index,nf,target in plans:
            x=states[index];f=FREQ[:nf]
            mat=lambda z:(z@op.v).reshape(op.k,op.k)
            for h in np.unique([H0,target]):
                T,U=evaluate(f,op.lam,mat(x),h)
                Ts,Us=evaluate(f,op.lam,mat(xt),h)
                delta=Ts-T
                dx=(1+.002j*3/f)[:,None,None]*mat(xt-x)
                deriv=U.swapaxes(1,2)@dx@U
                obs=virtual(op.true[:nf],h)
                noise=obs-Ts
                # Hidden-state Schur complement. Its increment is independent of h.
                inv0=np.linalg.inv(T)
                inv1=np.linalg.inv(Ts)
                D=inv0-inv1
                lin=inv0@deriv@inv0
                e1=T@D@delta
                e2=T@(D-lin)@T
                check=norm(delta-deriv-e1-e2)/norm(delta)
                bound=norm(D,2,axis=(1,2)).max()/(h+1/Q)+norm(D-lin)/(h+1/Q)**2/norm(delta)
                eta=norm(delta-deriv)/norm(delta)
                nu=norm(noise)/norm(delta)
                cos=lambda a,b:np.vdot(a,b).real/(norm(a)*norm(b))
                assert eta<bound+1e-9 and check<1e-9
                rows.append(dict(case=name,stage=stage,idx=index,nf=nf,planned=target,h=h,
                  eta=eta,noise_ratio=nu,descent_cert=int(eta+nu*(1+eta)<1),
                  descent_measure=cos(obs-T,deriv),descent_model=cos(delta,deriv),
                  resolvent=norm(e1)/norm(delta),hidden=norm(e2)/norm(delta),bound=bound,
                  reciprocity=norm(T-T.swapaxes(1,2))/norm(T),check=check))
    save_csv(BASE/'formal'/'cone.csv',rows)
if __name__=='__main__':run()
