"""Fit frozen legal data only. No scoring records or exact solutions here."""
from pathlib import Path
import argparse
import csv
import json
import platform
import resource
import sys
import time
import numpy as np
import scipy
from scipy.optimize import least_squares
from pmchwt import Surface
from volume import Family, bins


ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
LEGAL = ROOT/'archive'/'test'
LOW = np.array([.08,1.25,0.,-.17,-.17,-.17])
HIGH = np.array([.259,13.,.8,.17,.17,.17])
SEEDS = [3.,7.,11.]
L, N = 8, 16


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)


def write_table(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


class Cost:
    def __init__(self):
        self.start = time.perf_counter(),time.process_time()
    def read(self):
        return dict(wall_s=time.perf_counter()-self.start[0],cpu_s=time.process_time()-self.start[1],peak_mib=peak_mib())


def experiment(arm):
    t = Cost()
    all_paths = sorted(LEGAL.glob('mie_test_*_free.npz'))
    assert len(all_paths)==12
    geom = load(all_paths[0])
    summary=dict(arm=arm,host=platform.platform(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    surface = arm in ('pmchwt','quantized')
    continuous = arm=='pmchwt'
    shell_radii=bins(N)
    pre=Cost()
    if surface:
        model=Surface(geom,L)
        family=[model]*len(shell_radii)
    else:
        family=[Family(geom,r,N,order=100) for r in shell_radii]
        summary['basis']=[dict(dof=a.dof,order=a.order,fft_columns=a.total_fft) for a in family]
    summary['pre']=pre.read()
    print(arm, 'setup',summary['pre'], flush=True)
    runs, fits, arrays = [], [], {}
    for path in all_paths:
        stamp=Cost()
        z=load(path)
        assert all(np.array_equal(geom[key],z[key]) for key in ('k','tx','tx_pol','rx','rx_pol','rows','cols','side'))
        key=path.stem
        idx=z['rows'],z['cols']
        sigma=float(z['sigma'])
        y=z['y']
        best=None
        for radius,solver in zip(shell_radii,family):
            # The translation is exact. Only the centered response changes
            # when the material/radius changes in the finite differences.
            cache={}
            def unpack(u):
                return LOW+(HIGH-LOW)*(u if continuous else np.r_[(radius-LOW[0])/(HIGH[0]-LOW[0]),u])

            def residual(u):
                v=unpack(u)
                param=tuple(v[:3])
                if param not in cache:
                    a=solver.evaluate(np.r_[v[:3],0.,0.,0.])
                    cache[param]=a[idx]
                dr=(cache[param]*np.exp(solver.delta[idx]@v[3:])-y)/sigma
                return np.r_[dr.real,dr.imag]

            for real in SEEDS:
                tick=Cost()
                seed=np.r_[radius,real,.14,0.,0.,0.]
                start=(seed-LOW)/(HIGH-LOW)
                initial=solver.calls
                sol=least_squares(residual,start if continuous else start[1:],bounds=(0,1),max_nfev=65,
                                  ftol=1e-9,xtol=1e-9,gtol=1e-7)
                p=unpack(sol.x)
                if surface:
                    w,tr,check=solver.evaluate(p,full=True)
                    err=max(check[q] for q in ('system','interior','exterior'))
                else:
                    w,err=solver.audit(p)
                norm=float(np.linalg.norm(w[idx]-y)/sigma/np.sqrt(len(y)))
                result=dict(id=key, arm=arm, seed_r=radius, seed_eps=real, nfev=sol.nfev,
                            njev=sol.njev, nradial=solver.calls-initial, status=int(sol.status),
                            stop=sol.message, state_error=err, train_sigma=norm,
                            r=p[0],er=p[1],ei=p[2],cx=p[3],cy=p[4],cz=p[5],**tick.read())
                runs.append(result)
                if err <= 1e-7 and (best is None or norm<best['train_sigma']):
                    best=result.copy()
                    arrays[key+'_fitwave']=w
                    arrays[key+'_params']=p
            cache.clear()
        if best is None:
            raise ArithmeticError('All endpoints failed original-equation gate')
        best.update(stamp.read())
        fits.append(best)
        print(arm,key,best['train_sigma'],best['wall_s'],best['status'], flush=True)
        write_table(DATA/f'{arm}_trials.csv',runs)
        write_table(DATA/f'{arm}_fits.csv',fits)
        np.savez_compressed(DATA/f'{arm}_sealed.npz', **arrays)
    summary['total']=t.read()
    if not surface:
        summary['fft_columns_total']=sum(a.op.count for a in family)
    (DATA/f'{arm}_cost.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=('pmchwt','fft','quantized'))
    experiment(parser.parse_args().arm)
