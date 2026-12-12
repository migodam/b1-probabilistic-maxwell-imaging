"""Optional upstream check. Rebuild the V6.1 continuum PEC modal sums with rows omitted.

The original modal solver is used via the installed release files as in extract.py.
Scope of the mock is the imported module in this process only. Its matching network
is explicitly frozen at its original value, without retuning to the deleted mode.
"""
import json
import platform
import resource
import sys
import time
from unittest.mock import patch
from extract import geometry as g, IN, np, threadpool_limits
import replay as r


def main():
    start = time.perf_counter(),time.process_time()
    name = 'closed_modal'
    packet = dict(np.load(IN/'fields.npz'))
    a = {k[len(name)+1:]:v for k,v in packet.items() if k.startswith(name+'_')}
    cfg = json.loads((IN/'configs.json').read_text())[name]['geometry']
    geometry = g.Geometry(**g.selection_parameters(cfg))
    gain = geometry.transformer_power
    support = np.repeat(a['dev']!=0,3)
    tuning = a['z_empty_coarse']-gain*g.closed_modal_radiation(geometry,1.)
    full_profiles = g._modal_aperture_profiles
    results = []
    for drop in [(m,) for m in r.MODES]+[r.MODES]:
        def reduced(*args):
            k,k2,q,pol = full_profiles(*args)
            mask = np.ones(len(k),dtype=bool)
            numbers = np.rint(k*geometry.lengths/np.pi).astype(int)
            for label in drop:
                mask &= np.any(numbers!=np.array(list(map(int,label))),axis=1)
            assert mask.sum()==len(k)-len(drop)
            return k[mask],k2[mask],q[mask],pol
        def fixed(geom, frequency, holdout):
            return tuning+gain*g.closed_modal_radiation(geom,frequency,holdout)
        with patch.object(g,'_modal_aperture_profiles',reduced),patch.object(g,'_modal_feed',fixed):
            model = g.build(geometry=geometry)
        b,gs = a['b'].copy(),a['g_support'].copy()
        for m in drop:
            c,u,v = r.one_mode(a,m,cfg)
            b -= c*np.outer(u,v)
            gs -= c*a['voxel']*np.outer(u,u[support])
        err = dict(feed=r.rel(model._feed,r.field_solve(a,cfg,False,drop)[0]),
                   incident=r.rel(np.sqrt(gain)*model._b,b),support_green=r.rel(model._g[:,support],gs))
        z,jz = model.forward(a['dev'],jac=True)
        z1,e = r.field_solve(a,cfg,True,drop)
        er = e.reshape(216,3,12)
        jz1 = -a['beta']*a['voxel']*np.einsum('mci,mcj->ijm',er,er)
        err.update(development_Z=r.rel(z,z1),development_JZ=r.rel(jz,jz1))
        if max(err.values())>1.e-10:
            raise ArithmeticError(err)
        print(drop,err,flush=True)
        results.append(dict(drop='+'.join(drop),relative=err))
    summary = dict(checks=results,host=platform.platform(),blas_threads=1,wall_s=time.perf_counter()-start[0],
        cpu_s=time.process_time()-start[1],peak_process_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/
                   (1048576 if sys.platform=='darwin' else 1024))
    r.OUT.mkdir(exist_ok=True)
    (r.OUT/'modal_validation.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
