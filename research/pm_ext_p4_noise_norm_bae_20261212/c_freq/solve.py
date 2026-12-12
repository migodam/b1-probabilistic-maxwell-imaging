"""Build and close all estimates before any score reads. No synthetic truth input."""
from freq_paths import OUT, OBS, SAMPLES, METHODS, BANDS
from front import now
from inverse import Fit, I
import numpy as np
from datetime import datetime, timezone
import json

def run_sweep(front,raw,original):
    arrays = {}
    for method in METHODS:
        t0 = now()
        fit = Fit(front,raw,method)
        x, status, steps, obj, weights = fit.local()
        key = 'local_'+method
        if method == 'GLS':
            init = x.copy()
            init_time = now()-t0
        u = fit.unpack(x)
        dt = now()-t0
        pred = fit.predict_x(u)
        td = now()-t0-dt
        for label,v in dict(q=u,held=pred,objective=obj,weights=weights,status=status,steps=steps,pick=fit.pick,
                            time=dt,extra=td,shift=fit.shift).items():
            arrays[f'{key}_{label}'] = v
        if method == 'Phase':
            arrays['phi'] = x[:,-1]
        if original and method == 'GLS':
            assert np.array_equal(fit.pick,front['ref_pick']), 'B/C witness changed at baseline'
    if original:
        for method in BANDS:
            t0 = now()
            fit = Fit(front,raw,method)
            x, status, steps, obj, weights = fit.band(init)
            u = fit.unpack(x)
            dt = now()-t0
            pred = fit.predict_x(u)
            td = now()-t0-dt
            key = 'band_'+method
            for label,v in dict(q=u,held=pred,objective=obj,weights=weights,status=status,steps=steps,pick=fit.pick,
                                time=dt+init_time,extra=td,shift=0).items():
                arrays[f'{key}_{label}'] = v
        for mode in ['local','band']:
            u = front['ref_'+mode]
            dt = front['ref_local_time'] + (front['ref_band_time'] if mode=='band' else 0.)
            t0 = now()
            pred = fit.predict_x(u)
            td = now()-t0
            for label,v in dict(q=u,held=pred,pick=front['ref_pick'],time=dt,extra=td,shift=0).items():
                arrays[f'parent_{mode}_{label}'] = v
        arrays['parent_band_stop'] = front['ref_status']
        arrays['parent_band_steps'] = front['ref_steps']
    arrays['pre'] = front['frontend_time']
    arrays['failed'] = front['fail']
    arrays['roots'] = front['roots']
    arrays['valid'] = front['valid']
    for key,arr in arrays.items():
        if not key.endswith('_stop'):
            assert np.isfinite(arr).all(), key
    return arrays

def run():
    if (OUT/'closed.json').exists():
        raise RuntimeError('Already closed')
    count = 0
    for i in range(len(OBS)):
        data = np.load(OUT/'in'/f'{i}.npz',allow_pickle=False)['waves']
        assert all(np.array_equal(d[:-1],data[0,:-1]) for d in data[:4])
        front = None
        for j,raw in enumerate(data):
            dest = OUT/'pred'/f'{i}_{j}.npz'
            if not dest.exists():
                t0 = now()
                if front is None or j>3:
                    cj = 0 if j<4 else j
                    with np.load(OUT/'front'/f'{i}_{cj}.npz',allow_pickle=False) as cache:
                        front = dict(cache)
                results = run_sweep(front,raw,j==0)
                with dest.with_suffix('.part').open('wb') as f:
                    np.savez_compressed(f,**results)
                dest.with_suffix('.part').replace(dest)
                print(f'{i} {j} solve wall/cpu',now()-t0,flush=True)
            with np.load(dest,allow_pickle=False) as z:
                keys = [k for k in z.files if k.endswith('_q')]
                assert len(keys)==len(METHODS)+(len(BANDS)+2 if j==0 else 0)
                for key in keys:
                    assert z[key].shape[0]==len(I)
                    assert z[key[:-1]+'held'].shape==(3,*z[key].shape)
                count += len(keys)
    assert count == len(OBS)*(len(METHODS)*len(SAMPLES)+len(BANDS)+2)
    seal = dict(utc=datetime.now(timezone.utc).isoformat(),closed=count,loads=len(OBS),sweeps=len(SAMPLES))
    (OUT/'closed.json').write_text(json.dumps(seal, indent=2)+'\n')
    print(seal)

if __name__=='__main__':
    run()
