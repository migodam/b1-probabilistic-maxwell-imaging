"""Read-only, post-campaign endpoint analysis on the same cloud resource."""
from official import *
import endpoints as ep
from threadpoolctl import threadpool_limits

def diagnostic():
    verify('diagnostic')
    verify('official')
    main=json.loads((OUT/'seals.json').read_text())
    arm='Port-Cayley'
    for t in TARGETS:
        for a in ARMS:
            p,r=checked(t,a)
            assert digest(p/'fit_seal.json')==main[t+'/'+a]
            checkseal(p/'readout_seal.json')
            if a in CORE:checkseal(OUT/'48'/t/a/'fine_seal.json')
        checkseal(OUT/'trace'/t/'trace_seal.json')
        checkseal(OUT/'pilot_replay'/t/'pilot_seal.json')
    with threadpool_limits(limits=1):
        for i,t in enumerate(TARGETS):
            start=clock()
            b=train(t,24,[7250])[0]
            p,r=checked(t,arm)
            dest=ep.ROOT/t/arm
            ep.verify(t,arm,b,20261212+2*i)
            checkseal(dest/'diagnostic_seal.json')
            if not (dest/'links_seal.json').exists():
                keys,_=fit_packet(t)
                ordered=keys[np.argsort(keys[:,0],kind='stable')]
                col=ordered[:,0]==7250
                assert np.array_equal(ordered[col],b.k)
                with np.load(p/'sealed.npz') as z:
                    x=cp.asarray(z['chi'].ravel(),'f')
                    fit=z['fit_wave'][col]
                idx=active(x)
                s=b.audit(x,idx,True)
                predicted=host(s.pred[b.ix])*b.scale
                replay=ep.rel(predicted,fit)
                assert replay<1e-5
                np.savez_compressed(dest/'active.npz',indices=host(idx),fit_index=np.flatnonzero(col),
                                    prediction=predicted,original_residuals=s.res)
                save_json(dest/'links.json',dict(selected=r['best']['id'],f=b.f,pp_keys=int(col.sum()),replay=replay,
                    residual_max=float(np.max(s.res)),reciprocity=s.reciprocal,seconds_total=clock()-start,
                    material=digest(p/'sealed.npz'),training=digest(p/'fit_seal.json'),
                    predictions=digest(p/'prediction.npz'),observation_code=t))
                seal(dest,'links_seal',['links.json','active.npz'])
            checkseal(dest/'links_seal.json')
            zip_file('diag_'+t,[dest])
            print('verified',t,clock()-start,flush=True)
            del b
            gc.collect();cp.get_default_memory_pool().free_all_blocks()
    zip_file('diagnostics',[ep.ROOT])
    print('diagnostics complete')
if __name__=='__main__':diagnostic()

