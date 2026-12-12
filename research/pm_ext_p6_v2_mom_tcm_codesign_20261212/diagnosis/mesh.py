"""Two separate mesh axes. Exact-zero support elimination saves the dense 12^3 Green array."""
from core import *


def nz_fields(c,n,X):
    p,h=e.grid(n)
    keep=np.flatnonzero(np.any(X!=0,axis=0))
    p=p[keep]
    f=e.rwg.field(c.m,e.K,p).reshape(-1,len(c.z))*h**1.5
    r=la.lu_solve(c.lu,f.T)
    g=e.dyad(p[:,None]-p[None])*h**3
    a=e.K*h*(3/(4*np.pi))**(1/3)
    g[np.arange(len(p)),np.arange(len(p))]=np.eye(3)*((2/3)*(np.cos(a)+a*np.sin(a))-1-1j*(e.K*h)**3/(6*np.pi))
    g=g.transpose(0,2,1,3).reshape(3*len(p),-1)
    g+=e.Q*(f@(r-c.j@(c.b.T@r)))
    return (c.zp,f@c.j,g),X[:,keep]


def solve_support(m,x):
    z,b,g=m
    xx=np.repeat(x.ravel(),3)
    k=np.flatnonzero(xx)
    h=xx[k]
    ec=la.solve(np.eye(len(k))-g[np.ix_(k,k)]*h[None,:],b[k],check_finite=False)
    return z-e.Q*b[k].T@(h[:,None]*ec)


def build():
    truth=parents()
    rows=[];store={};deltas=[]
    for geom in NAMES[:2]:
        for mesh in METAL:
            t=now()
            c=e.Chamber(D[geom]['g'],*METAL[mesh])
            X=truth['truth'].reshape(6,-1)
            if mesh=='main':
                X=np.vstack([X,[project(x,6) for x in truth['fine']]])
            m,sub=nz_fields(c,6,X)
            z=np.stack([solve_support(m,x) for x in sub])
            store[geom+'_'+mesh]=np.concatenate([c.zp[None],z[:6]])
            if mesh=='main':
                store[geom+'_p6']=z[6:]
                # Validate both support elimination and field assembly against the old dense kernel.
                ref=fixture(geom,6)
                errors=[rel(q,e.material(*ref,x)[0]) for q,x in zip(z,X)]
                deltas.extend(errors)
                assert max(errors)<1.e-11
            rows.append(dict(geom=geom,mesh=mesh,n=6,RWG=len(c.z),common_support=sub.shape[1],**cost(t)))
            print(rows[-1],flush=True)
            if mesh=='main':
                for n in (10,12):
                    t=now()
                    X=np.array([project(x,n) for x in truth['fine']])
                    if n==10:
                        X=np.vstack([X,[project(project(x).reshape((5,)*3),10) for x in truth['fine']]])
                    m,sub=nz_fields(c,n,X)
                    z=np.stack([solve_support(m,x) for x in sub])
                    store[geom+'_p'+str(n)]=z[:6]
                    if n==10: store[geom+'_lift5']=z[6:]
                    rows.append(dict(geom=geom,mesh=mesh,n=n,RWG=len(c.z),common_support=sub.shape[1],**cost(t)))
                    print(rows[-1],flush=True)
            del c,m
    tab('mesh_costs.csv',rows)
    np.savez_compressed(OUT/'mesh_impedance.npz',**store)
    return store,max(deltas)


def adjusted(name,z):
    a=z.copy()
    if name=='cal':
        p=D[name]['active']
        a[p,p]+=1j*CAL['d_active']
    return a


def compare(data):
    metal=[];bulk=[];archive={}
    for name in NAMES:
        legal,score,fit,n8=oldset(name)
        a=D[name]
        def read_wave(z):return waves(adjusted(name,z),a)
        def get(label):return data[physical(name)+'_'+label]
        for i,obj in enumerate(CASES):
            for mesh,ref in [('coarse','main'),('main','fine'),('coarse','fine')]:
                z=get(mesh);zf=get(ref)
                blank=[read_wave(v[0]) for v in [z,zf]]
                target=[read_wave(v[i+1]) for v in [z,zf]]
                corrected=read_wave(zf[0]+(z[i+1]-z[0]))
                for j,obs in enumerate(['A','H']):
                    b,bf=blank[0][j],blank[1][j]
                    w,wf=target[0][j],target[1][j]
                    u,v=w-b,wf-bf
                    h=corrected[j]-bf
                    metal.append(dict(arm=name,object=obj,readout=obs,mesh=mesh,ref=ref,blank_rel=rel(b,bf),
                        loaded_rel=rel(w,wf),signal=rms(v),target_rel=rel(u,v),target_abs=rms(u-v),
                        calibrated_rel=rel(h,v),calibrated_abs=rms(h-v)))
            z=get('main')
            waves6=read_wave(z[i+1])
            empty=read_wave(z[0])
            proj5=evaluate(fixture(name),a,project(parents()['fine'][i]))
            volume={k:read_wave(get(k)[i]) for k in ['p6','p10','p12','lift5']}
            for j,obs in enumerate(['A','H']):
                h0=empty[j]
                h5=proj5[j]
                h6=waves6[j]
                h8=n8[['target','held'][j]][i]
                np.testing.assert_allclose(h6,score[['target','held'][j]][i],atol=1e-11,rtol=1e-10)
                est=fit[['pred','held'][j]][i]
                p6,p10,p12,lift=[volume[k][j] for k in ['p6','p10','p12','lift5']]
                # Exact telescoping to the original target, same 5^3 inclusions subdivided on 10^3.
                terms=np.stack([h5-lift,lift-p10,p10-p6,p6-h6])
                total=h5-h6
                assert rel(terms.sum(0),total)<1.e-11
                labels=['field5','shape5','reference','generation']
                stats={}
                for k,t in zip(labels,terms):
                    stats[k]=la.norm(t)/la.norm(h6-h0)
                    stats[k+'_share']=np.vdot(t,total).real/la.norm(total)**2
                for label,test in [('original6',h6),('projection6',p6),('n8',h8),('n10',p10),('n12',p12)]:
                    stats['est_'+label]=rel(est-h0,test-h0)
                    stats['P5_'+label]=rel(h5-h0,test-h0)
                    stats['to12_'+label]=rel(test-h0,p12-h0)
                key=f'{name}_{i+1:02}_{obs}'
                archive[key]=np.stack([h0,h5,h6,h8,est,p6,p10,p12,lift])
                bulk.append(dict(arm=name,object=obj,readout=obs,key=key,**stats))
    tab('metal.csv',metal);tab('volume.csv',bulk)
    tab('metal_medians.csv',summary(metal,['arm','readout','mesh','ref'],list(metal[0])[5:]))
    tab('volume_medians.csv',summary(bulk,['arm','readout'],list(bulk[0])[4:]))
    np.savez_compressed(OUT/'volume_arrays.npz',**archive)


if __name__=='__main__':
    t=now()
    r,err=build()
    compare(r)
    receipt('mesh',t,max_dense_vs_support=err)
