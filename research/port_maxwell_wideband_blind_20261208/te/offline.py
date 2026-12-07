"""Truth-assisted representation floor and interface mechanism controls."""
import argparse
import csv
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

from geometry import CASES, material, specimens
from rig import BACKGROUND, FIT, FREQUENCIES, ROI, SIGMA, rms, scattering, split_wave, wave_blocks
from score import reference_path, section_paths, trace_metrics, traces
from acquire import FiniteVolume
from vie import Electric, integrated_interface_material, integrated_material, mode_basis

HERE=Path(__file__).resolve().parent


def representation_floor(case,spec,out):
    start=perf_counter()
    axis=(np.arange(397)+.5-397/2)*2*ROI/397
    mat=material(spec,axis[None,:],axis[:,None])
    csr=mode_basis(axis[None,:],axis[:,None])
    truth=mat.ravel()
    gram=(csr.T@csr).tocsr()
    rhs=csr.T@truth
    length=float(truth@truth)

    def least_square(m):
        j=gram@m-rhs
        return float((m@(j-rhs)+length)/length),2*j/length

    fitted=minimize(least_square,np.zeros(1089),method='L-BFGS-B',jac=True,bounds=[(0,7)]*1089,
                    options={'maxiter':300,'ftol':1e-13,'gtol':1e-9})
    floor=(csr@fitted.x).reshape(mat.shape)
    rms=np.linalg.norm(floor-mat)/np.linalg.norm(mat)
    np.savez_compressed(out/f'{case}_representation.npz',axis=axis,truth=mat,projection=floor,
                        coefficients=fitted.x.reshape(33,33),relative_l2=rms,nit=fitted.nit,
                        success=fitted.success,wall_s=perf_counter()-start)
    return fitted.x


def e_vie_trace(em,solved,spec,section,zb,chi):
    point,norm,ds=section
    delta,total,*_=solved
    _,current=scattering(zb+delta,1.,'train',True)
    drive=2*current[:,int(np.flatnonzero(FIT==0)[0])]
    electric=np.einsum('scij,s->cij',em.sample_field(total,chi),drive)
    x=em.x[em.roi]
    ef=[RegularGridInterpolator((x,x),z) for z in electric]
    trace={}
    tangent=norm[:,::-1]*np.array([-1,1])
    for sign,label in ((-1.,'in'),(1.,'out')):
        evaluate=point+sign*.008*norm
        ex,ey=(g(evaluate[:,::-1]) for g in ef)
        f=np.column_stack((ex,ey))
        chi_value=(1+.012j)*material(spec,*evaluate.T)
        trace[f'E_n_{label}']=np.sum(f*norm,axis=1)
        trace[f'E_t_{label}']=np.sum(f*tangent,axis=1)
        trace[f'D_n_{label}']=(BACKGROUND+chi_value)*trace[f'E_n_{label}']
        trace[f'P_n_{label}']=chi_value*trace[f'E_n_{label}']
    return trace


def fields(case,spec,n,out):
    start=perf_counter()
    phi=partial(material,spec)
    field_geom=section_paths(spec)
    points,normals,ds=field_geom
    zb=np.load(reference_path(320,1.,'empty'))['te']
    fv=FiniteVolume(320,1.)
    reference=traces(fv,fv.solve(phi,12,True,('te',)),spec,field_geom)
    em={}
    for name,drop in (('full',False),('drop',True)):
        solver=Electric(n,1.,'te',drop)
        integrated=integrated_material(solver,phi,12)
        solution=solver.total(integrated,rtol=1e-9)
        em[name]=e_vie_trace(solver,solution,spec,field_geom,zb,integrated)
    values={'fvm_truth':trace_metrics(reference,ds),
            **{name:trace_metrics(trace,ds,reference) for name,trace in em.items()},
            'wall_s':perf_counter()-start}
    arrays={'xy':points,'normal':normals,'ds':ds}
    for name,tr in {'fvm':reference,**em}.items():
        arrays.update({f'{name}_{key}':z for key,z in tr.items()})
    np.savez_compressed(out/f'{case}_interface_truth_fixed.npz',**arrays)
    (out/f'{case}_interface_truth_fixed.json').write_text(json.dumps(values,indent=2)+'\n')


def projection_wave(case,coeff,out):
    """Offline upper bound from the best material-L2 coefficient projection."""
    arrays,result={},{}
    for arm in ('te','te_drop','tm'):
        kind=arm.split('_')[0]
        zb=np.load(HERE/'legal'/f'{kind}_reference.npz')['empty']
        scoring=np.load(HERE/'scoring'/f'{case}_{kind}.npz')
        legal=np.load(HERE/'legal'/f'{case}_{kind}.npz')
        residual=[]
        result[arm]={}
        for index,f in enumerate(FREQUENCIES[:-1]):
            em=Electric(80,f,kind,drop=arm=='te_drop')
            chi=np.asarray(em.modes@coeff).reshape(em.width,em.width)
            raw,*_=em.predict(chi,zb[index],'train',rtol=2e-9)
            for name,z in split_wave(raw,'train').items():
                key=f'f{f:.2f}_{name}'
                arrays[f'{arm}_{key}']=z
                diff=z-legal[key]
                residual.append(diff)
                result[arm][f'noiseless_{key}_sigma']=rms(z-scoring[f'clean_{key}'])/SIGMA
        result[arm]['training_rms_sigma']=rms(np.concatenate(residual))/SIGMA
    np.savez_compressed(out/f'{case}_projection_waves.npz',**arrays)
    (out/f'{case}_projection_waves.json').write_text(json.dumps(result,indent=2)+'\n')


def native_signal_summary():
    rows={}
    for kind,scheme in (('te',''),('tm','tm4_')):
        empty={f:wave_blocks(np.load(reference_path(320,f,'empty',scheme))[kind],f) for f in FREQUENCIES}
        rows[kind]={}
        for case in CASES:
            result={}
            for f in FREQUENCIES:
                clean=wave_blocks(np.load(reference_path(320,f,case,scheme))[kind],f)
                result.update({f'{f:.2f}_{k}':rms(clean[k]-empty[f][k])/SIGMA for k in clean})
            rows[kind][case]=result
    (HERE/'native_signal_rms_sigma.json').write_text(json.dumps(rows,indent=2)+'\n')


def provenance():
    papers=HERE/'observation_ids.csv'
    with papers.open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(('independent_object','geometry_held_offline','port_family','frequency_f0',
                         'native_observation_id','array','generator','previous_exposure'))
        for case,spec in specimens().items():
            for family,scheme,polarization in (('te','', 'hzfv'), ('tm','tm4_', 'ez4')):
                for f in FREQUENCIES:
                    identifier=f'pmwb2d_20261208_{case}_{polarization}_f{f:.2f}_n320'
                    fname=reference_path(320,f,case,scheme).relative_to(HERE)
                    writer.writerow((case,spec[0],family,f,identifier,f'{fname}:{family}',
                                    'geometry.py seed 280365; acquire.py current run',
                                    'fresh synthetic; blind online; scored after coefficient sealing'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',nargs='+',default=CASES)
    p.add_argument('--grid',type=int,default=180)
    p.add_argument('--fields',action='store_true')
    p.add_argument('--projection-waves',action='store_true')
    a=p.parse_args()
    out=HERE/'offline'
    out.mkdir(exist_ok=True)
    provenance()
    native_signal_summary()
    for case in a.case:
        spec=specimens()[case]
        m=representation_floor(case,spec,out)
        if a.projection_waves:
            projection_wave(case,m,out)
        if a.fields:
            fields(case,spec,a.grid,out)
