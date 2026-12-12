"""Offline only. No parameter fitting. Check sign transport by re-evaluating original waves."""
from blind import *
from joint import K,i,j,G,bm,prod
from material import prepare,evaluate
def nettruth(z,truth):
    sg=np.array([canonical(s,t,A0)[1] for s,t in zip(z,truth)])
    return sg,flip(z,sg)
def evalnet(row,d,t,truth,readp):
    result=[];graphs=[];costs={};off=np.triu_indices(N,1)
    for arm in arms:
        z=readp('net_'+arm);q=readp('graph_'+arm);h=readp('witness_'+arm)
        T=np.r_[1.,q['sg'][:,B0].ravel()]
        margin=bm.verify_grounded(q['graph'],T,q['dual'])
        assert margin==q['gap'] and np.isclose(T@q['graph']@T,q['dp_value'])
        graphs.append(dict(**row,arm=arm,**{k:q[k].item() for k in ('strict','bm_steps','bm_match','bm_upper','dp_value','bm_cpu','wall','cpu','gap')}))
        s=z['s'];dl,aligned=nettruth(s,truth)
        assert np.array_equal(z['stale'],t['pol']) and np.all(q['pol']*z['stale']==q['sg'])
        sgX=h['sg']*z['stale']
        costs[arm]=dict(net=z,graph=q,cross=h)
        p=readp('pilot')['pred'];sh=flip(s,q['sg'])
        for k in range(4):
            w,J=waves(s[k],A0,d['g'][k],True)
            v,J1=waves(sh[k],A0,d['g'][k],True)
            u=q['sg'][k];scale=u[upper[0]]*u[upper[1]]
            S1=flip(s[k],sgX[k])
            Ct=(S1[off].conj()*truth[k][off]).real
            true_lam=float(np.linalg.eigvalsh((G*Ct)@G.T)[0])
            lead=K@Ct
            err=(sh[k][off].conj()*(p[k]-truth[k])[off]).real
            inc=(p[k][off]*sh[k][off].conj()).real
            denom=K@(abs(sh[k][off])**2)
            tau=(K@inc/denom).min()-q['old'][k]
            best=(K@err/denom).max()
            counts=dict(blank=dl[k],joint=dl[k]*q['sg'][k],unlinked=dl[k]*q['none'][k],
                        injected=z['stale'][k],correction=q['sg'][k],pol=dl[k]*z['stale'][k],
                        x=dl[k]*sgX[k],native=canonical(truth[k],d['blank'][k],A0)[1])
            result.append(dict(**row,arm=arm,k=k,rho=norm(truth[k],2),orb=rel(aligned[k],truth[k]),raw=rel(s[k],truth[k]),
                orient=rel(sh[k],truth[k]),polerr=rel(flip(s[k],z['stale'][k]),truth[k]),pilot=rel(p[k],truth[k]),
                wave=rms(w-d['y'][k])/float(d['sig'])/np.sqrt(2),transport=rel(J1,J*scale),cov_w=rel(w,v),
                old_score=q['old'][k],old=int(q['old'][k]>0),old_covered=int(best<=tau),old_false=int(q['old'][k]>0 and np.any(counts['joint']<0)),
                cut=int(h['cut_lower'][k]>0),spec=int(h['lap_lower'][k]>0),z_margin=h['cut_lower'][k],e_margin=h['lap_lower'][k],
                cut_true=lead.min(),e_true=true_lam,false_cut=int(h['cut_lower'][k]>0 and lead.min()<=0),
                false_spec=int(h['lap_lower'][k]>0 and true_lam<=0),
                **{key:int(np.count_nonzero(x<0)) for key,x in counts.items()},
                **{'sign_'+key:mask(x) for key,x in counts.items()},
                **{key:y[k].item() for key,y in z.items() if key.startswith('fit_')}))
    return result,graphs,costs
def lift(x):
    for k in range(3):x=x.repeat(2,axis=k)
    return x
def predict(x,phase,g):
    p=np.array([field(op(k),x)[0] for k in range(5)])
    ph=flip(p,np.exp(1j*phase))
    def port(v):
        w=np.array([waves(s[:12,:12],A0,h) for s,h in zip(v,g)])
        h=np.array([held(s,vv) for s,vv in zip(v[:4],g[:4])])
        return w,h
    return p,port(p),port(ph)
def metrics(x,t,db,sig,d):
    g=t['g'];truth=t['x'];co=reduce6(truth);fine=lift(x)
    p,(w,h),(wd,hd)=predict(x,t['phase'],g)
    ref=t['w'];a=truth>0.;rc=co>0.
    uppererr=packed(w[:4]-d['y']).ravel()
    return dict(rel6=rel(x,co),rel12=rel(fine,truth),inside=rel(fine[a],truth[a]),
        bg=norm(fine[~a])/norm(truth),bg_rms=rms(fine[~a]),mass=x.sum()/co.sum(),
        vol4=(x>4).sum()/216,true_vol4=(truth>4).sum()/1728,
        peak=x.max(),true_peak=truth.max(),nactive=int(np.sum(x>1.e-8)),
        full_s=rel(p[:4,:12,:12],t['s'][:4,:12,:12]),train=rel(w[:4],ref[:4]),
        train_sigma=rms(uppererr)/sig/np.sqrt(2),
        h1=rel(h,t['h']),h2=rel(w[4],ref[4]),h1_obs=rel(h,t[f'h1_{db}']),h2_obs=rel(w[4],t[f'h2_{db}']),
        h1_sigma=rms(h-t[f'h1_{db}'])/sig/np.sqrt(2),h2_sigma=rms(packed(w[4]-t[f'h2_{db}']))/sig/np.sqrt(2),
        h1_drift_oracle=rel(hd,t['h']),h2_drift_oracle=rel(wd[4],ref[4]))
def score():
    assert json.loads((B/'blind_seal.json').read_text())==[list(j) for j in jobs]
    ms=[];ns=[];gs=[];eqs=[];example=[]
    for obj,db in jobs:
        t=load(B/'vault'/(obj+'.npz'))
        truth=t['s'][:4,:12,:12];d=data(obj,db);sig=float(d['sig'])
        row=dict(obj=obj,db=db,shape=t['name'].item())
        def readp(label):return load(B/'pred'/label/stem(obj,db))
        nl,gl,costs=evalnet(row,d,t,truth,readp)
        ns+=nl;gs+=gl
        direct=readp('direct');pilot=readp('pilot')
        ch=costs['chord']['net'];sp=flip(ch['s'],ch['stale'])
        pre=prepare(d,'secant',sp)
        for name,x in [('initial',np.full(216,.55)),('direct',direct['x']),('pilot',pilot['x'])]:
            v,J,_=evaluate(x,d,'secant',pre);r,D,_=evaluate(x,d,'direct')
            q,_,_=evaluate(x,d,'local',pre,False)
            eqs.append(dict(**row,at=name,secant_residual=rel(v,r),secant_jac=rel(J,D),
                          tangent_residual=rel(q,r),secant_material=rel(readp('secant')['x'],direct['x'])))
        methods=['direct','pilot','orig_blank','orig_pol','orig_joint','cayley_joint','project_joint',
                 'chord_blank','chord_pol','chord_joint','secant','chord_cross','exchange','coarse_truth']
        for name in methods:
            dep=[]
            if name=='coarse_truth':
                a=dict(x=reduce6(t['x']),wall=0.,cpu=0.,stop='offline',steps=0,accepted=0,nev=0,njev=0,loss=0.)
            else:a=readp(name)
            if '_' in name and name!='coarse_truth':
                alg,how=name.split('_')
                dep.append(costs[alg]['net'])
                if how=='joint':dep.extend([pilot,costs[alg]['graph']])
                if how=='cross':dep.append(costs[alg]['cross'])
            if name=='secant':dep.append(ch)
            timing={'total_'+k:float(a[k])+sum(float(x[k]) for x in dep) for k in ('cpu','wall')}
            for k in ('nev','njev'):
                timing['total_'+k]=int(a[k])+(int(pilot[k]) if name.endswith('_joint') else 0)
            met=metrics(a['x'],t,db,sig,d)
            ms.append(dict(**row,method=name,**met,**timing,**{k:np.asarray(a[k]).item() for k in ('wall','cpu','steps','accepted','nev','njev','stop','loss')}))
        if obj==ids[0]:
            r=np.ones(12);r[B0[0]]=-1.;u=truth[0];v=flip(u,r)
            example.append(dict(**row,band=0,changed=int(B0[0]),wave=rel(waves(v,A0,d['g'][0]),waves(u,A0,d['g'][0])),
                         swapped=rel(cross(v),cross(u)),network=rel(v,u),phase=np.rad2deg(abs(t['phase'][0])).max(),
                         obs=rel(waves(v,A0,d['g'][0])-d['y'][0],waves(u,A0,d['g'][0])-d['y'][0])))
        print(obj,db,flush=True)
    for name,rows0 in [('blind_material',ms),('blind_nodes',ns),('blind_graph',gs),('secant',eqs),('single',example)]:
        write(E/(name+'.csv'),rows0)
    write(E/'acquisition.csv',read(B/'vault/states.csv'))
if __name__=='__main__':score()
