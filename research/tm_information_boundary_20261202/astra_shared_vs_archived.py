"""Contrast constructed equal-norm common readings with the actual saved noise realization."""
from pathlib import Path
import csv
import numpy as np


def run():
    here=Path(__file__).resolve().parent
    artifact=here.parents[1]/'.artifacts/tm_information_boundary_20261202'
    rows=[]
    with np.load(here/'astra_equal_norm.npz') as exact:
        for k in sorted(x[:-3] for x in exact.files if x.endswith('_F0')):
            diameter,aperture,noise=k.split('_')
            d=float(diameter[1:]); ap=int(aperture[1:]); p=round(100*float(noise[1:]))
            case=f'tm01__d{d:.1f}'.replace('.','p')
            obs_id=f'{case}__a{ap}__n{p:02d}'
            with np.load(artifact/'online'/f'{obs_id}.npz') as obs, np.load(artifact/'truth'/f'{case}.npz') as truth:
                y,r=obs['Y'],obs['radius'].item()
                g=truth['Y_clean'][np.ix_(obs['tx_ids'],obs['rx_ids'])]
            f0,f1,shared=(exact[k+s] for s in ('_F0','_F1','_Y'))
            r_analytical=p/100*np.linalg.norm(f0)
            rows.append(dict(obs_id=obs_id,stored_truth_residual_over_radius=np.linalg.norm(y-g)/r,
                analytic_reference_error_over_clean=np.linalg.norm(f0-g)/np.linalg.norm(g),
                analytic_reference_on_archive_over_radius=np.linalg.norm(y-f0)/r,
                analytic_alternative_on_archive_over_radius=np.linalg.norm(y-f1)/r,
                analytical_radius_over_fixed=r_analytical/r,
                two_analytical_norm_ratio=np.linalg.norm(f1)/np.linalg.norm(f0),
                constructed_input_actual_distance_over_radius=np.linalg.norm(shared-y)/r,
                constructed_own_radius_fit0=np.linalg.norm(shared-f0)/r_analytical,
                constructed_own_radius_fit1=np.linalg.norm(shared-f1)/r_analytical))
    with (here/'astra_shared_vs_archived.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
if __name__=='__main__':
    run()
