"""Restrict the *same* full material Jacobian at the pulse projection to each basis."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import svdvals
from coarse import Coarse
from acquire import obs_id
from materials import (GRIDS, SHAPES, SIDE, K, Material, acquisition, fixed_haar,
                       moments, select_haar)


def summary(s,dim):
    rank=int(np.count_nonzero(s >= 1e-10*s[0]))
    effective=int(np.count_nonzero(s >= 1.))
    return dict(ambient_dim=dim,numeric_rank=rank,numeric_nullity=dim-rank,effective_rank=effective,
                smax=float(s[0]),smin_returned=float(s[-1]),
                visible_cond=float(s[0]/s[rank-1]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    out=args.run/'review'
    out.mkdir(exist_ok=True)
    theta,rx,rxp,txi,rxi=acquisition()
    wall,cpu=perf_counter(),process_time()
    rows=[]
    saved={}
    for n in GRIDS:
        for pol in ('TM','TE'):
            op=Coarse(pol,n,SIDE,K,theta[txi],rx[rxi],rxp[rxi],method='pulse')
            for shape in SHAPES:
                chi=moments(shape,n)['mean']
                case=obs_id(shape,pol)
                with np.load(args.run/'offline'/f'{case}.npz') as f:
                    noise=f['noise']
                # Estimate the frozen real-coordinate noise RMS directly from stored noise.
                sigma=np.sqrt(np.sum(noise.real**2+noise.imag**2)/(2*noise.size))
                mat=op.forward(chi,jac=True).jac.reshape(-1,n*n)
                jac=n/sigma * np.vstack((mat.real,mat.imag))
                supports=[('pulse',None),('fourier',None),('haar',fixed_haar(n)),
                          ('haar_oracle',select_haar(n,chi))]
                for kind,support in supports:
                    basis=Material(n,kind,support)
                    restricted=jac if basis.Q is None else jac@basis.Q
                    s=svdvals(restricted,check_finite=False)
                    key=f'{case}_n{n}_{kind}'
                    saved[key]=s
                    rows.append(dict(case=case,shape=shape,pol=pol,n=n,basis=kind,sigma_real=sigma,
                                     **summary(s,basis.dim)))
                print(case,n,flush=True)
    np.savez_compressed(out/'fixed_point_spectra.npz',**saved)
    (out/'fixed_point_spectra.json').write_text(json.dumps(
        dict(rows=rows,wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu),indent=2)+'\n')


if __name__=='__main__':
    main()
