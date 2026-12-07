"""Open sealed targets only after all recorded material candidates have been saved."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np

from acquire import packet_id, to_reference_plane
from fit import em_model
from geometry import (FREQUENCIES, HELD_FREQUENCY, INVERSION, LENGTHS, NAMES, N_FIT, ROI,
                      REFERENCE, REFINEMENT, basis_values, material)
from network import CONDITIONS, METHODS, Chart, calibration_metrics, receiver
from reference import RUN, reference_directory


def read(path):
    with np.load(path,allow_pickle=False) as arrays:
        return {k:arrays[k] for k in arrays.files}


def nominal_axis(d,n):
    return [(np.arange(n)+.5)*ell/n-ell/2 for ell in LENGTHS[d]]


@lru_cache(maxsize=3)
def points_in_roi(dim):
    size = 512 if dim == 2 else 192
    roi_slices = [x[np.abs(x)<ROI[dim]] for x in nominal_axis(dim,size)]
    return np.stack(np.meshgrid(*roi_slices,indexing='ij'),axis=-1),size**dim


@lru_cache(maxsize=12)
def true_region(dim,index):
    grid,count = points_in_roi(dim)
    truth = material(dim,index)(grid)
    return truth,truth>1e-12,count


def material_scores(dim,index,c):
    grid,_ = points_in_roi(dim)
    truth,mask,count = true_region(dim,index)
    predicted = basis_values(grid,c)
    delta = predicted-truth
    error = np.linalg.norm(delta.ravel())/np.linalg.norm(truth.ravel())
    inner = np.linalg.norm(delta[mask])/np.linalg.norm(truth[mask])
    background = np.linalg.norm(predicted[~mask])/np.sqrt(count-np.count_nonzero(mask))
    t, q = truth>=.8, predicted>=.8
    overlap = np.count_nonzero(t&q)/max(1,np.count_nonzero(t|q))
    return {'relative_l2':float(error),'target_inner_relative_l2':float(inner),
            'background_rms':float(background),'iou_at_point8':float(overlap),
            'estimated_peak':float(predicted.max()),'actual_peak':float(truth.max())}


def rms(values):
    return float(np.sqrt(np.mean(np.abs(values)**2)))


def fields_error(predicted,observed,truth,sigma,r,c,t):
    norm = rms((predicted-observed)[t][:,r,c])
    clean = rms((predicted-truth)[t][:,r,c])
    return {'absolute_rms':norm,'sigma_rms':norm/sigma,'clean_absolute_rms':clean,'count':int(len(r)*len(t))}


def wave_scores(predicted, sealed, n):
    observed, truth = sealed['held_wave'], sealed['clean_held_wave']
    sigma = float(sealed['held_sigma'])
    row,col = np.triu_indices(observed.shape[-1])
    hold = col>=n
    train = col<n
    both = row>=n
    cross = (row<n) & hold
    return {key: fields_error(predicted,observed,truth,sigma,row[m],col[m],b)
            for key,m,b in [('held_ports',hold,[0,1]),('held_cross_ports',cross,[0,1]),
                            ('held_new_ports',both,[0,1]),('held_frequency',train,[2]),
                            ('held_both',hold,[2])]}


def cross_sections(dim,index,c):
    limits = [np.linspace(-ROI[dim],ROI[dim],121)]*dim
    truth_func = material(dim,index)
    if dim == 2:
        points = np.stack(np.meshgrid(*limits,indexing='ij'),axis=-1)[None]
    else:
        points = []
        for i,j,k in ((0,1,2),(0,2,1),(1,2,0)):
            p = np.zeros((121,121,3))
            p[...,i],p[...,j] = np.meshgrid(limits[i],limits[j],indexing='ij')
            p[...,k] = 0.
            points.append(p)
        points = np.array(points)
    return truth_func(points),basis_values(points,c)


def score_one(job):
    file,run=job
    out=run/'scores'/file.parent.name/file.name
    if out.exists():
        return
    started=perf_counter()
    fit=read(file)
    rep=json.loads(str(fit['report']))
    dim,n=rep['dimension'],rep['grid']
    index=rep['index']
    ident=rep['id']
    sealed=read(run/'sealed'/'observations'/f'{ident}.npz')
    e,phi=em_model(dim,n,HELD_FREQUENCY)
    dz,_,state=e.solve((phi @ fit['coefficients']).reshape(e.grid.shape[:-1]))
    scale=sealed['scale'][2]
    z3=sealed['z_background'][2]+scale[:,None]*dz*scale[None,:]
    z=np.concatenate((fit['fit_z'],z3[None]),axis=0)
    pred=receiver(z)
    rep.update(material=material_scores(dim,index,fit['coefficients']),
               wave=wave_scores(pred,sealed,N_FIT[dim]),score_seconds=perf_counter()-started,
               held_field_residual=float(state['residual']))
    truth_slices,pred_slices=cross_sections(dim,index,fit['coefficients'])
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_suffix('.part.npz')
    np.savez_compressed(temp,report=json.dumps(rep,allow_nan=False),truth_slices=truth_slices,
                        estimated_slices=pred_slices,predicted_wave=pred,actual_wave=sealed['held_wave'],
                        clean_wave=sealed['clean_held_wave'],coefficients=fit['coefficients'])
    temp.replace(out)
    print(f'{ident} n{n} {rep["method"]} independent ports {rep["wave"]["held_ports"]["sigma_rms"]:.2f} sigma',flush=True)


def noise_audit(run):
    rows=[]
    for path in sorted((run/'legal').glob('pmad08*.npz')):
        p=read(path)
        s=read(run/'sealed'/'observations'/path.name)
        n=N_FIT[int(p['dimension'])]
        for fi,f in enumerate(FREQUENCIES[:2]):
            chart=Chart.from_matrix(s['target_charts'][fi])
            z=s['z_reference'][fi,:n,:n]
            reference=s['z_background'][fi,:n,:n]
            reports=json.loads(str(p['reports']))[fi]
            deviation=float(np.linalg.norm(z-reference)/np.linalg.norm(reference))
            pilot_deviation=float(np.linalg.norm(z-p['pilot_impedance'][fi])/np.linalg.norm(z))
            for i,name in enumerate(METHODS[:3]):
                sd=p['precise_sigma'][i]
                metrics=calibration_metrics(z,p['series'],p['compensation'][i,fi],p['bridge'],chart,
                                            p['actual_loads'],sd[0],sd[5:])
                rows.append({'id':path.stem,'dimension':int(p['dimension']),'index':int(p['index']),
                             'condition':str(p['condition']),'frequency':f,'method':name,
                             'electrical_deviation':deviation,'pilot_relative_error':pilot_deviation,
                             'pilot_fallback':reports['pilot_fallback'],**metrics})
    return rows


def meshes(run):
    rows=[]
    for d,names in NAMES.items():
        for i,name in enumerate(names):
            for fi,f in enumerate(FREQUENCIES):
                fine=reference_directory(run,d,REFINEMENT[d])/f'{i:02d}_{fi}.npz'
                coarse=reference_directory(run,d,REFERENCE[d])/fine.name
                if not fine.exists():
                    continue
                first,last=read(coarse),read(fine)
                delta=first['dz']-last['dz']
                old_empty=first['zb']
                from acquire import normalize_from_background
                scale,tune=normalize_from_background(old_empty)
                w0=receiver(to_reference_plane(first['z'],scale,tune))
                w1=receiver(to_reference_plane(old_empty+last['dz'],scale,tune))
                rows.append({'dimension':d,'index':i,'frequency':f,'material':name,
                             'dz_relative_change':float(np.linalg.norm(delta)/np.linalg.norm(last['dz'])),
                             'native_empty_relative_change':float(np.linalg.norm(old_empty-last['zb'])/
                                                                  np.linalg.norm(last['zb'])),
                             'matched_background_clean_wave_rms':rms((w0-w1)[np.triu_indices(len(w0))]),
                             'max_original_residual':float(max(first['residual'],last['residual'])),
                             'reference_seconds':float(first['seconds']),'refined_seconds':float(last['seconds'])})
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    required=[]
    for d,names in NAMES.items():
        for n in INVERSION[d]:
            for method in METHODS:
                for i in range(len(names)):
                    for condition in CONDITIONS:
                        required.append(args.run/'fit'/f'n{n}_{method}'/f'{packet_id(d,i,condition)}.npz')
    absent=[file for file in required if not file.exists()]
    if absent:
        raise FileNotFoundError(f'{len(absent)} fit outputs are still absent, first {absent[0]}')
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        for _ in executor.map(score_one,((path,args.run) for path in required),chunksize=4):
            pass
    reports=[json.loads(str(read(args.run/'scores'/file.parent.name/file.name)['report'])) for file in required]
    summary={'scores':reports,'noise_design':noise_audit(args.run),'reference_refinement':meshes(args.run)}
    (args.run/'summary.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
