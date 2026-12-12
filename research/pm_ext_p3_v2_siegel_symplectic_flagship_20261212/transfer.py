"""Follow-up on exposed trials. Hypercube max-plus instead of dense transitions."""
from blind import *
from calibration import bm
import certify as old
from itertools import product
import contract as c
def fast(s,p,a,eta=.30):
    L,n=s.shape[:2]
    b=np.setdiff1d(np.arange(n),a)
    Z,i,j,prod=stages._sign_candidates(n,tuple(a))
    x=s[:,b][:,:,a];y=p[:,b][:,:,a]
    w=norm(x,axis=-1)*norm(y,axis=-1)
    corr=lambda u:np.sum(u[:-1].conj()*u[1:],axis=-1)
    edges=eta*(corr(x)*corr(y).conj()).real/np.maximum(np.sqrt(w[:-1]*w[1:]),1e-18)
    W=(s[:,i,j].conj()*p[:,i,j]).real
    values=W@prod.T
    paths=[];r=values[0].copy()
    idx=np.arange(len(Z))
    for l in range(L-1):
        prev=idx.copy()
        for k,gain in enumerate(edges[l]):
            ii=idx^(1<<k)
            retain=r+gain;other=r[ii]-gain
            swap=(other>retain)|((other==retain)&(prev[ii]<prev))
            prev=np.where(swap,prev[ii],prev);r=np.maximum(retain,other)
        paths.append(prev);r+=values[l+1]
    m=[r.argmax()]
    for path in paths[::-1]:m.append(path[m[-1]])
    return Z[m[::-1]],r.max()
def check8():
    out=[]
    for obj,db in jobs:
        f=stem(obj,db)
        def readp(k):return load(B/'pred'/k/f)
        truth=load(B/'vault'/f'{obj}.npz')['s'][:4,:12,:12]
        geo=flip(readp('net_chord')['s'],readp('graph_chord')['sg'])
        for arm in arms:
            z=readp('net_'+arm)['s']
            q=readp('graph_'+arm)
            for name,p in [('pilot',readp('pilot')['pred']),('direct',readp('direct')['pred']),('chord',geo)]:
                for eta in [0.,.30]:
                    t=times();sg,val=fast(z,p,A0,eta);dt=elapsed(t)
                    if name=='pilot':
                        assert np.all(sg==q['sg' if eta else 'none'])
                        if eta:assert abs(2*val-q['dp_value'])<1.e-10
                    dd=np.array([canonical(s,t,A0)[1] for s,t in zip(z,truth)])
                    out.append(dict(obj=obj,db=db,arm=arm,anchor=name,eta=eta,wall=dt[0],cpu=dt[1],
                        wrong_freq=int(np.sum(np.any(sg!=dd,axis=1))),wrong_port=int(np.sum(sg!=dd)),
                        signs='|'.join(mask(x) for x in sg)))
    write(E/'transfer8.csv',out)
def reanchor():
    # Reuse the upstream fitting network only. The file also contains sealed holdout wave predictions.
    st=O/'transfer'
    des=load(H/'legal/design.npz');result=[]
    for obj,db in product(c.TARGETS,[65,70,80]):
        sig=float(load(H/'legal'/f'{obj}.npz')[f'coded_sigma_{db}'])
        with np.load(H/'predictions'/f'{obj}_{db}_pm_one_stage.npz') as f:
            p=mirror(f['s_fit'][0])
            price={k:f[k][0].item() for k in ('seconds','cpu_seconds','prediction_seconds','budget')}
        for method in ['cayley','siegel']:
            path=H/'stage1'/f'{obj}_{db}_passive.npz' if method=='cayley' else P1/'network'/f'{obj}_{db}.npz'
            raw=load(path)['scattering']
            t=times();sg,val=fast(raw,p,c.ACTIVE);dt=elapsed(t)
            s=flip(raw,sg)
            for k in range(4):
                old_d=np.ones(16) if k<2 else load(P1/'choice'/f'{method}_{obj}_{db}.npz')[f'change_{k}']
                name=f'{method}_{obj}_{db}_{k}'
                if k>=2:
                    J=waves(s[k],c.ACTIVE,des['gamma'][k],True)[1]
                    vv,data=old.margins(s[k],p[k],J,sig,des['background_s'][k])
                    save(st/'features'/(name+'.npz'),**data,**{'val_'+key:r for key,r in vv.items()})
                result.append(dict(obj=obj,db=db,method=method,k=k,id=name,sign=mask(sg[k]),
                                   same=int(np.all(sg[k]==old_d)),wall_joint=dt[0],cpu_joint=dt[1],**price))
            save(st/'online'/f'{method}_{obj}_{db}.npz',s=s,sg=sg,p=p,objective=val)
    write(E/'transfer16_input.csv',result)
    for row in result:
        s=load(st/'online'/f"{row['method']}_{row['obj']}_{row['db']}.npz")['s'][row['k']]
        truth=mirror(load(H/'vault'/f"{row['obj']}.npz")['fine_s'][row['k'],:16,:16])
        _,d=canonical(s,truth,c.ACTIVE);row['miss']=mask(d);row['correct']=int(np.all(d>0))
    write(E/'transfer16.csv',result)
    old.out=st;old.E=E/'full_frequency';old.folds();old.score()
def highnoise():
    assert (B/'blind_seal.json').exists()
    d=data('B01',65);a=d['blank'][0];g=d['g'][0]
    u=load(B/'vault/B01.npz')['s'][0,:12,:12]
    raw=waves(u,A0,g);c0=cross(u);sd=design.time_budget(4,24,25)['thermal_sigma']
    rng=np.random.default_rng(200413);rows0=[];saveall=[]
    for k in range(129):
        if k==0:
            y=raw+sd*(d['y'][0]-raw)/d['sig']
            w=c0+sd*(load(B/'cross/B01_65.npz')['xobs'][0]-c0)/d['sig']
        else:
            y=raw+sd*design.wave_noise(rng,24,4)
            w=c0+sd*design.wave_noise(rng,15,4)
        s,h=fit(a,A0,g,y,sd,'chord',80);s,_=canonical(s,a,A0)
        sol,sign=canonical(s,u,A0)
        z,r=witness(s[None],w[None],sd);v=z[0]
        C=(s.conj()*u).real
        dif=[]
        for change in [[0],B0]:
            du=np.ones(12);du[change]=-1;ud=flip(u,du)
            dif.append(norm(waves(ud,A0,g)-y-(raw-y)))
        rows0.append(dict(k=k,blank=mask(sign),witness=mask(sign*v),orb=rel(sol,u),
                        cut=int(r['cut_lower'][0]>0),spec=int(r['lap_lower'][0]>0),
                        z=r['cut_lower'][0],lam=r['lap_lower'][0],identical=max(dif),
                        obj=h['loss'],n=h['n'],cpu=h['cpu'],wall=h['wall'],stop=h['stop']))
        saveall.append((s,y,w))
    save(O/'transfer/noise.npz',**dict(zip(['s','y','w'],map(np.array,zip(*saveall)))))
    write(E/'single25.csv',rows0)
if __name__=='__main__':
    for task in sys.argv[1:] or ['check8','reanchor','highnoise']:globals()[task]()
