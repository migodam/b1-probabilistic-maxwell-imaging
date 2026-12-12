"""Fixed-state convergence on the original VIE; support DR only. No hidden observations."""
from official import *
import endpoints as ep

SOURCES=(0,40,80)
METHODS=('Born','CIE','DR_support')
LIMIT=512
DIVERGED=1.e8

def histories(G,X,H,E0,Jref,amp,record):
    n=len(X)
    ident=cp.eye(n,dtype='D')
    beta=.6
    gamma=1.
    curr=cp.zeros((n,3),dtype='D')
    psi=cp.zeros(n,dtype='D')
    rhs=X*E0
    yref=H@Jref
    a=E0+1j*amp*(H.T@yref)
    V=G-1j*amp*(H.T@H)
    consistency=norm(Jref-X*(a+V@Jref))/norm(rhs)
    assert consistency<1.e-9
    S=(1+1j*gamma*X)/(1-1j*gamma*X)
    R=X/(1+beta*X)
    inv=cp.linalg.inv(V+1j*gamma*ident)
    probe=(V+1j*gamma*ident)@Jref
    back=norm(inv@probe-Jref)/norm(Jref)
    assert back<1.e-9
    norm0=cp.linalg.norm(rhs)
    norm1=cp.linalg.norm(Jref)
    norm2=cp.linalg.norm(yref)
    live=np.ones(3,bool)
    residual=np.full((3,LIMIT+1,3),np.nan)
    waves=np.full((3,LIMIT+1,len(H)),np.nan,dtype=np.complex128)
    endpoint=cp.zeros_like(curr)
    for k in range(LIMIT+1):
        field=G@curr
        output=H@curr
        values=host(cp.stack([cp.linalg.norm(curr-X[:,None]*field-rhs[:,None],axis=0)/norm0,
                              cp.linalg.norm(curr-Jref[:,None],axis=0)/norm1,
                              cp.linalg.norm(output-yref[:,None],axis=0)/norm2],axis=1))
        assert np.isfinite(values[live]).all()
        residual[live,k]=values[live]
        waves[live,k]=host(output.T)[live]
        stop=live&((values[:,0]>=DIVERGED)|(k==LIMIT))
        if np.any(stop):
            for z in np.flatnonzero(stop):endpoint[:,int(z)]=curr[:,int(z)]
            live[stop]=False
        if not live.any():break
        local=field+E0[:,None]-1j*amp*(H.T@(output-yref[:,None]))
        if live[0]:curr[:,0]=X*local[:,0]
        if live[1]:curr[:,1]=R*(local[:,1]+beta*curr[:,1])
        if live[2]:
            psi=.5*(psi+(S-1)*a+S*(psi-2j*gamma*curr[:,2]))
            curr[:,2]=inv@psi
    record.update(loaded_defect=consistency,DR_inverse_check=back)
    return residual,waves,host(endpoint.T)

def run():
    verify('official');verify('diagnostic');verify('forward')
    arm='Port-Cayley'
    base=OUT/'forward'
    for t in TARGETS:
        p,r=checked(t,arm)
        dpath=ep.ROOT/t/arm
        checkseal(dpath/'links_seal.json')
        checkseal(dpath/'diagnostic_seal.json')
        diag=json.loads((dpath/'diagnostic.json').read_text())
        assert diag['source_arm_hash']==digest(p/'sealed.npz')
        dest=base/t
        if (dest/'forward_seal.json').exists():
            checkseal(dest/'forward_seal.json')
            continue
        dest.mkdir(exist_ok=True,parents=True)
        start=clock()
        b=train(t,24,[7250])[0]
        k,_=fit_packet(t)
        k=k[np.argsort(k[:,0],kind='stable')]
        assert np.array_equal(k[k[:,0]==7250],b.k)
        with np.load(p/'sealed.npz') as z:
            x=cp.asarray(z['chi'].ravel(),'d')
            fit=z['fit_wave'][k[:,0]==7250]
        active_idx=active(x)
        voxel=host(active_idx)
        assert len(voxel)==diag['nonzero']
        sel=(3*active_idx[:,None]+cp.arange(3)).ravel()
        X=x[sel//3]
        G=b.green.matrix(active_idx)
        lhs=cp.eye(len(X),dtype='D')-X[:,None]*G
        group=np.unique(b.k[:,1:3],axis=0)
        data=dict(active=voxel)
        report=[]
        for src in SOURCES:
            az,po=group[src]
            ids=np.flatnonzero(host(b.ix[1])==src)
            row=host(b.ix[0])[ids]
            assert np.all(b.k[ids,1:3]==[az,po])
            assert np.array_equal(np.sort(row),np.flatnonzero(host(b.mask[:,src])))
            H=b.H[cp.asarray(row)][:,sel]
            E0=b.tx[src][sel]
            J=cp.linalg.solve(lhs,X*E0)
            exact=host(H@J)*b.scale
            check=ep.rel(exact,fit[ids])
            assert check<1.e-5
            original=norm(lhs@J-X*E0)/norm(X*E0)
            assert original<1.e-9
            tag='s'+str(src)
            data[tag+'_ref']=exact
            data[tag+'_fit_index']=ids
            data[tag+'_current']=host(J)
            for side,amp in [('open',0.),('loaded',diag['d'])]:
                sync();tic=clock()
                key=tag+'_'+side
                item=dict(key=key,src=src,az=int(az),polar=int(po),rx=len(ids),amp=amp,
                          original=original,fit_check=check)
                res,waves,jlast=histories(G,X,H,E0,J,amp,item)
                data[key+'_metrics']=res
                data[key+'_predictions']=waves*b.scale
                data[key+'_jlast']=jlast
                item['last']=[int(np.flatnonzero(np.isfinite(z[:,0]))[-1]) for z in res]
                item['seconds']=clock()-tic
                report.append(item)
                print(t,key,item['seconds'],item['last'],flush=True)
        np.savez_compressed(dest/'forward.npz',**data)
        save_json(dest/'forward.json',dict(target=t,material=digest(p/'sealed.npz'),spectrum=digest(dpath/'spectrum.npz'),
                  records=report,elapsed=clock()-start,methods=METHODS,max_steps=LIMIT,cutoff=DIVERGED))
        seal(dest,'forward_seal',['forward.npz','forward.json'])
        zip_file('forward_'+t,[dest])
        del b,G,lhs
        gc.collect();cp.get_default_memory_pool().free_all_blocks()
    zip_file('forward_done',[base])
    print('forward complete',flush=True)
if __name__=='__main__':run()

