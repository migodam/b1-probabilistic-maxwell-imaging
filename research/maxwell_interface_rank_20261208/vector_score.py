"""Offline scoring of the sealed 3-D endpoints in both independent groups."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from trace_maxwell import Transmission, star_surface, trace_grid
from vector_data import IDENTITIES, K, OUT, SIGMA, polar_modes, port_map
from vector_fit import (ARMS, GRID, SIDE, read, interfaces, trace_parametric,
                        voxel_parametric, voxel_response)
from vector_reference import geometry, mfs_response
from operators import Kernel3, Maxwell


def rms(x):
    return float(np.linalg.norm(x)/np.sqrt(x.size)/SIGMA)


def material_truth(phantom,xyz):
    a=xyz-np.asarray(phantom['centre'])
    r=np.linalg.norm(a,axis=1)
    u=a/np.maximum(r[:,None],1e-15)
    s=phantom['surfaces']
    ep=[complex(*e) for e in phantom['epsilon']]
    out=np.zeros(len(xyz),dtype=complex)
    for interface,epsilon in zip(s,ep):
        rr,_=geometry(interface,u)
        out[r<rr]=epsilon-1
    if phantom['kind']=='graded':
        ri,ro=s[1]['r'],s[0]['r']
        mask=(r>=ri)&(r<ro)
        out[mask]=(ep[0]-1)*np.cos(.5*np.pi*(r[mask]-ri)/(ro-ri))**2
    return out


def material_fit(x,xyz,voxel=None):
    if voxel is not None:
        where=np.clip(((xyz+SIDE/2)*GRID/SIDE).astype(int),0,GRID-1)
        return voxel.reshape((GRID,)*3)[tuple(where.T)]
    a=xyz-x[:3]
    r=np.linalg.norm(a,axis=1)
    u=a/np.maximum(r[:,None],1e-15)
    volume=np.zeros(len(xyz),dtype=complex)
    for radius,eps in interfaces(x):
        rr,_=geometry(dict(form='star',r=radius,modes=x[6:12]),u)
        volume[r<rr]=eps-1
    return volume


def candidate_continuous(x,f,mode,pol,degree=9):
    grid=trace_grid(degree)
    boundaries,ep=[],[]
    for radius,eps in interfaces(x):
        boundaries.append(star_surface(grid,radius,x[6:12]))
        ep.append(eps)
    t=Transmission(boundaries,ep,grid,K*f,x[:3],mode,pol,-mode,pol)
    return t.response


def independent_voxel(chi,f,mode,pol,n=36):
    """Resample the sealed, piecewise-constant physical interpretation."""
    h=SIDE/n
    # Volume fractions of the old cell in each refined cell, tensor-product.
    old=(np.arange(GRID+1)-GRID/2)*SIDE/GRID
    new=(np.arange(n+1)-n/2)*h
    overlap=np.maximum(0,np.minimum(new[1:,None],old[None,1:])-
                       np.maximum(new[:-1,None],old[None,:-1]))/h
    fine=np.einsum('ai,bj,ck,ijk->abc',overlap,overlap,overlap,chi.reshape((GRID,)*3),optimize=True)
    occupied=np.column_stack(np.where(abs(fine)>1e-15))
    if not len(occupied):
        return np.zeros((len(mode),len(mode)),complex)
    low=occupied.min(axis=0)
    high=occupied.max(axis=0)+1
    width=int(max(high-low))
    start=np.minimum(low,n-width)
    tile=tuple(slice(int(j),int(j+width)) for j in start)
    fine=fine[tile]
    box=Kernel3(width,width*h,K*f)
    points=box.points+(start+width/2)*h-SIDE/2
    factor=np.prod(np.sinc(box.k*h*mode/(2*np.pi)),axis=1)**.5
    force=(np.exp(1j*box.k*points @ mode.T)[:,None,:]*pol.T*factor).reshape(-1,len(mode))
    response,_,_=Maxwell(box,force,box.k**2*h**3/(4*np.pi)*force.T).state(fine.ravel(),tol=4e-8)
    return response


def result_one(job):
    ident,front,acq,independent=job
    score_file=OUT/'vector_scores'/f'{ident}__{front}_{acq}.json'
    if score_file.exists():
        return json.loads(score_file.read_text())
    tick=perf_counter()
    tag=OUT/'vector_fit'/ident/f'{front}_{acq}'
    receipt=json.loads(tag.with_suffix('.json').read_text())
    packet=read(OUT/'vector_sealed'/f'{ident}.npz')
    phantom=json.loads(str(packet['truth']))
    reference=json.loads(str(packet['reference_info']))
    x=np.asarray(receipt.get('parameters',[]))
    voxel=read(tag.with_suffix('.npz'))['voxel'] if front=='tv' else None
    n=58
    a=(np.arange(n)+.5-n/2)*SIDE/n
    xyz=np.stack(np.meshgrid(a,a,a,indexing='ij'),axis=-1).reshape(-1,3)
    truth=material_truth(phantom,xyz)
    candidate=material_fit(x,xyz,voxel)
    goal=np.linalg.norm(truth)
    interior=abs(truth)>.6
    rec=dict(identity=ident,front=front,acquisition=acq,fit_sigma=receipt['fit_sigma'],
             material=float(np.linalg.norm(candidate-truth)/goal),fit_seconds=receipt['seconds'],
             inner=float(np.linalg.norm((candidate-truth)[interior])/np.linalg.norm(truth[interior])),
             background=float(np.sqrt(np.mean(abs((candidate-truth)[~interior])**2))),
             cost=receipt.get('cost',receipt.get('counts',{})),observations={})
    saved=dict(truth=truth.reshape((n,)*3),candidate=candidate.reshape((n,)*3))
    for h in ('port','freq'):
        f=float(packet[h+'_ratio'])
        mode,pol=polar_modes(packet[h+'_directions'])
        i,j=np.triu_indices(len(mode))
        if front=='trace':
            z=trace_parametric(x,f,mode,pol,False)[0]
        elif front=='voxel':
            z=voxel_parametric(x,f,mode,pol,False)[0]
        else:
            z=voxel_response(voxel,f,mode,pol)[0]
        raw=port_map(z)[i,j]
        if front=='tv':
            canon=(port_map(independent_voxel(voxel,f,mode,pol))[i,j] if independent else raw)
            discrepancy=None
        else:
            canon=port_map(candidate_continuous(x,f,mode,pol))[i,j]
            discrepancy=None
            if independent:
                surfaces=[dict(form='star',r=r,modes=x[6:12].tolist()) for r,ep in interfaces(x)]
                eps=[ep for r,ep in interfaces(x)]
                ref,details=mfs_response(surfaces,eps,x[:3],K*f,mode,pol,-mode,pol,poles=110)
                a=port_map(ref)[i,j]
                discrepancy=rms(a-canon)
                saved[h+'_independent_dipoles']=a
        clean,noise,target=(packet[h+'_'+a] for a in ('clean','noise','obs'))
        bound=reference[h][-1].get('delta_sigma',{}).get(h)
        result=dict(clean=rms(raw-clean),noisy=rms(raw-target),noise_rms=rms(noise),
                    common_noisy=rms(canon-target),common_clean=rms(canon-clean),
                    native_vs_common=rms(raw-canon),independent_reference_difference=bound,
                    direct_dipoles_vs_continuous=discrepancy,
                    bound_conditional_empirical=rms(raw-canon)+rms(canon-clean)+(bound or 0.))
        if front!='tv' and independent:
            result.update(dipole_clean=rms(a-clean),dipole_noisy=rms(a-target))
        rec['observations'][h]=result
        saved.update({h+'_raw':raw,h+'_common':canon,h+'_target':target,h+'_clean':clean,h+'_noise':noise})
    rec['score_seconds']=perf_counter()-tick
    rec['pass_both']=all(d['noisy']<=1.25320455 for d in rec['observations'].values())
    rec['three_both']=all(d['noisy']<=3 for d in rec['observations'].values())
    print(ident,front,acq,rec['material'],[round(a['noisy'],3) for a in rec['observations'].values()],flush=True)
    np.savez_compressed(score_file.with_suffix('.npz'),**saved)
    score_file.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    return rec


def run(independent,workers):
    folder=OUT/'vector_scores'
    folder.mkdir(parents=True,exist_ok=True)
    jobs=[(key,front,acq,independent) for key in IDENTITIES for front,acq in ARMS]
    unavailable=[key+f'/{front}_{acq}' for key,front,acq,_ in jobs
                 if not (OUT/'vector_fit'/key/f'{front}_{acq}.json').exists()]
    if unavailable:
        raise FileNotFoundError('Seal each legal prediction before reading score archives: '+', '.join(unavailable))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tables=list(pool.map(result_one,jobs))
    (folder/'vector_scores.json').write_text(json.dumps(tables,indent=2,allow_nan=False)+'\n')
    with (folder/'vector_scores.csv').open('w',newline='') as table:
        header=['identity','front','acquisition','material','fit_sigma','port','freq','port_clean','freq_clean',
                'common_port','common_freq','pass_both','three_both','fit_seconds']
        write=csv.DictWriter(table,fieldnames=header,extrasaction='ignore',lineterminator='\n')
        write.writeheader()
        for row in tables:
            port,freq=(row['observations'][h] for h in ('port','freq'))
            write.writerow(dict(**row,port=port['noisy'],freq=freq['noisy'],port_clean=port['clean'],
                                 freq_clean=freq['clean'],common_port=port['common_noisy'],common_freq=freq['common_noisy']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--jobs',type=int,default=4)
    cli.add_argument('--independent',action='store_true')
    args=cli.parse_args()
    run(args.independent,args.jobs)
