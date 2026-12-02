"""Optional cuDSS audit. Synthetic cylinder only; run via the protected queue."""
from __future__ import annotations
import argparse
import json
from time import perf_counter

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from nine_point import NinePointTM
from nine_point_audit import analytic_cylinder, material, points, relative

FREQUENCIES=np.array([.50,.78,1.18,1.90,3.00])*1e9


def system(model, i, epsilon):
    scaled, stiffness, area, incident, ports = model._geometry(i)
    eps = epsilon.ravel()
    corrected = 1+scaled*eps/12
    bath_correction = 1+scaled*model.eps_background/12
    bath_term = scaled*model.eps_background/bath_correction
    term = scaled*eps/corrected - bath_term
    diagonal = area*bath_term
    diagonal[model.material] += term
    A = (stiffness-diags(diagonal,format='csc')).tocsr()
    contrast = eps-model.eps_background
    B = np.zeros((A.shape[0],incident.shape[1]+ports.shape[0]),dtype=np.complex128,order='F')
    B[model.material,:incident.shape[1]]=term[:,None]*bath_correction*incident
    B[model.material,incident.shape[1]:]=(ports*(contrast/corrected)).T
    return A, B, (scaled, contrast, corrected, bath_correction*incident, ports)


def fields(model, X, arrays):
    scaled, contrast, corrected, incident, ports = arrays
    n = incident.shape[1]
    total = (X[model.material,:n]+incident)/corrected[:,None]
    ports_data = ports @ (contrast[:,None]*total)
    receiver = (X[model.material,n:].T * (scaled/corrected)
                + ports*(1-contrast*scaled/(12*corrected)))
    tangent = receiver[:,None,:]*total.T[None,:,:]
    return ports_data, tangent


def run(grids, cap, output, solve_cuda, environment):
    ns,nr=12,24
    bath=3.024+.010j
    side,radius=.18,.053
    src,rec=points(.143,ns,.19),points(.137,nr,.73)
    results={'scope':'development synthetic cylinder, no blind inputs', **environment, 'rows':[]}
    for n in grids:
        model=NinePointTM(n,side,FREQUENCIES,src,rec,bath)
        for i, frequency in enumerate(FREQUENCIES):
            eps, e_m=material(frequency,bath,n,side,radius)
            setup=perf_counter()
            A,B,arrays=system(model,i,eps)
            setup=perf_counter()-setup
            if (A-A.T).nnz:
                raise RuntimeError('The common transpose block requires exact A=A.T')
            t=perf_counter()
            factor=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',options={'SymmetricMode':True})
            cpu_x=np.column_stack((factor.solve(B[:,:ns]),factor.solve(B[:,ns:],trans='T')))
            cpu_s=perf_counter()-t
            one,t_gpu=solve_cuda(A,B,cap)
            f,t_f=solve_cuda(A,B[:,:ns],cap)
            z,t_z=solve_cuda(A.T.tocsr(),B[:,ns:],cap)
            two=np.column_stack((f,z))
            r=max(relative(A@one,B),relative(one,cpu_x),relative(one,two))
            if r > 5e-8 or not np.isfinite(r):
                raise RuntimeError(f'CUDA output fails CPU/linear residual audit: {r:g}')
            t=perf_counter()
            ports,tangent=fields(model,one,arrays)
            pack=perf_counter()-t
            cpu_ports,cpu_tangent=fields(model,cpu_x,arrays)
            truth=analytic_cylinder(frequency,radius,e_m,bath,src,rec)
            result={'material_n':n,'padded_n':model.computational_n,'frequency_GHz':frequency/1e9,
                    'shape_J':tangent.shape,'setup_wall_s':setup,'package_ports_J_wall_s':pack,
                    'cuda_one_factor':t_gpu,'cuda_forward_factor':t_f,'cuda_separate_transpose_factor':t_z,
                    'cpu_reused_wall_s':cpu_s,'cuda_residual':r,
                    'cuda_relative_ports_vs_cpu':relative(ports,cpu_ports),
                    'cuda_relative_tangent_vs_cpu':relative(tangent,cpu_tangent),
                    'analytic_port_relative_error':relative(ports,truth)}
            results['rows'].append(result)
            temporary=output.with_suffix('.pending.json')
            temporary.write_text(json.dumps(results,indent=2)+'\n')
            temporary.replace(output)
            print(f'{n} at {frequency/1e9:g} GHz: GPU/CPU matched residual {r:.2e}',flush=True)


def cpu_interface_check():
    n,side,r=32,.18,.053
    freq=FREQUENCIES[-1]
    bath=3.024+.010j
    source,receive=points(.143,12,.19),points(.137,24,.73)
    model=NinePointTM(n,side,[freq],source,receive,bath)
    eps,_=material(freq,bath,n,side,r)
    A,B,arrays=system(model,0,eps)
    solver=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',options={'SymmetricMode':True})
    ports,tangent=fields(model,solver.solve(B),arrays)
    reference,_,jac=model.solve(0,eps,derivative=True)
    return {'device':'CPU assembly only','material_n':n,'frequency_GHz':freq/1e9,
            'port_relative_defect':relative(ports,reference),
            'tangent_relative_defect':relative(tangent,jac.reshape(tangent.shape))}



if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpu-interface-check',action='store_true',required=True)
    p.parse_args()
    print(json.dumps(cpu_interface_check(),indent=2))
