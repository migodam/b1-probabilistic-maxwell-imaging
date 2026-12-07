"""Offline geometric projection of the true material into the fitted chart.

This evaluates a representation witness after all endpoints are sealed. It never
selects an online state or minimizes a held-out wave residual.
"""

import json

import numpy as np
from scipy.integrate import quad

from trace_maxwell import trace_grid, star_modes
from vector_data import IDENTITIES, OUT, polar_modes, port_map
from vector_fit import ARMS, read, trace_parametric
from vector_reference import geometry
from vector_score import candidate_continuous, rms


def projected_chart(truth):
    grid=trace_grid(5,28)
    basis,_=star_modes(grid.basis)
    B=np.c_[np.ones(len(basis)),basis[:,:6]]
    radii=[geometry(s,grid.basis.direction)[0] for s in truth['surfaces']]
    target=np.stack([np.log(r) for r in radii],axis=1)
    if len(radii)==2:
        # Shared shape, separate mean radii. Use the same directional volume measure.
        offset=np.average(target,axis=0,weights=grid.weight)
        target=(target-offset).mean(axis=1)
        shape=np.linalg.lstsq(B[:,1:]*np.sqrt(grid.weight)[:,None],target*np.sqrt(grid.weight),rcond=None)[0]
    else:
        coef=np.linalg.lstsq(B*np.sqrt(grid.weight)[:,None],target[:,0]*np.sqrt(grid.weight),rcond=None)[0]
        offset=[coef[0]]
        shape=coef[1:]
    radius=np.exp(offset)
    eps=np.asarray(truth['epsilon']).copy()
    if truth['kind']=='graded':
        a,b=radius[1],radius[0]
        weight=quad(lambda r:r*r*np.cos(.5*np.pi*(r-a)/(b-a))**2,a,b)[0]/((b**3-a**3)/3.)
        eps[0]=np.array([1.,0.])+weight*(eps[0]-np.array([1.,0.]))
    x=np.r_[truth['centre'],radius[0],eps[0],shape]
    if len(radius)==2:
        x=np.r_[x,radius[1]/radius[0],eps[1]]
    return x, [float(np.linalg.norm((r-radius[i]*np.exp(B[:,1:]@shape))*np.sqrt(grid.weight)) /
                     np.linalg.norm(r*np.sqrt(grid.weight))) for i,r in enumerate(radii)]


def main():
    missing=[f'{i}/{a}_{b}' for i in IDENTITIES for a,b in ARMS
             if not (OUT/'vector_fit'/i/f'{a}_{b}.json').exists()]
    if missing:
        raise FileNotFoundError('Incomplete freeze: '+','.join(missing))
    results=[]
    for name in IDENTITIES:
        packet=read(OUT/'vector_sealed'/f'{name}.npz')
        truth=json.loads(str(packet['truth']))
        x,geometry_error=projected_chart(truth)
        row=dict(identity=name,geometric_relative_rms=geometry_error,groups={})
        for h in ('base','port','freq'):
            ratio=float(packet[h+'_ratio'])
            mode,pol=polar_modes(packet[h+'_directions'])
            idx=np.triu_indices(len(mode))
            raw=port_map(trace_parametric(x,ratio,mode,pol,False)[0])[idx]
            smooth=port_map(candidate_continuous(x,ratio,mode,pol))[idx]
            clean=packet[h+'_clean']
            row['groups'][h]=dict(coarse=rms(raw-clean),continuous=rms(smooth-clean),transfer=rms(raw-smooth))
        results.append(row)
        print(row,flush=True)
    (OUT/'vector_geometry_projection.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
