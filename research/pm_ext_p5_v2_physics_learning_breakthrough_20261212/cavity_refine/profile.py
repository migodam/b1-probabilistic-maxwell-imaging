"""Non-benchmark smooth random fields. Checks accelerated LU against the original PEC implementation."""
from common import *
import resource,platform

def independent(n,size,seed):
    rng=np.random.default_rng(seed)
    v=gaussian_filter(rng.standard_normal((n,)*3),.95).ravel()
    p=np.argsort(v)[-size:]
    x=np.zeros(n**3)
    x[p]=.1+2.7*(v[p]-v[p].min())/np.ptp(v[p])
    return x

def run():
    record=dict(numpy=np.__version__,scipy=scipy.__version__,python=platform.python_version(),cpu=platform.machine(),cases=[])
    for n in (6,12):
        tic=clock()
        m=model(n)
        record[f'setup{n}_s']=clock()-tic
        print('setup',n,record[f'setup{n}_s'],m._g.shape,flush=True)
        for k in ((125,216) if n==6 else (366,622,944)):
            x=independent(n,k,992121+k)
            s,ds,info=state(m,x)
            row=dict(n=n,**info)
            if (n==6 and k==216) or k==366:
                tic=clock()
                z,dz=m.forward(x,jac=True,audit=True)
                t,dt=z_to_s(z,dz)
                row.update(ref_s=clock()-tic,wave_rel=np.linalg.norm(s-t)/np.linalg.norm(t),
                           jac_rel=np.linalg.norm(ds-dt)/np.linalg.norm(dt))
                assert max(row['wave_rel'],row['jac_rel'])<1e-8
            print('control',row,flush=True)
            record['cases'].append(row)
    print('maxrss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    record['maxrss']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(HERE/'profile.json',as_json(record))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
