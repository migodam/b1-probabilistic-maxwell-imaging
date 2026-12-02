"""Offline shape sensitivity at an equal complex port count, eliminating contrast."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from math import ceil
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import subspace_angles
from shapely.geometry import Polygon

import bie
from prepare_observations import WORKSPACE, TASK, load, save, write


HISTORY = WORKSPACE / 'research' / 'base_polarization_20261202'


def ellipse(cx, cy, a, b, angle, n=24):
    t = np.arange(n) * (2 * np.pi / n)
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack((a*np.cos(t),b*np.sin(t))) @ np.array([[c,s],[-s,c]]) + [cx,cy]


def historic_boundaries(shape):
    sys.path.insert(0,str(HISTORY))
    from materials import CAVITY, DISKS, OUTER_SHELL, POLYGON, STRIPS

    if shape == 'ellipse':
        return [(ellipse(.12,-.10,.55,.33,.41),4.,0,'smooth')]
    if shape == 'shell':
        return [(ellipse(*OUTER_SHELL),6.4,0,'smooth'),(CAVITY,1.,1,'polygon')]
    if shape == 'corner_gap':
        return [(POLYGON,5.8,0,'polygon'), *[(strip,6.8,0,'polygon') for strip in STRIPS]]
    if shape == 'sparse':
        return [(ellipse(cx,cy,radius,radius,0,n=16),value,0,'smooth')
                for cx,cy,radius,value in DISKS]
    return []


def fresh_boundaries(geom):
    curves = []
    for item in geom['loops']:
        original = np.asarray(item['points'],dtype=float)
        if geom['family'] in {'closed_shell','separated'}:
            chosen = np.linspace(0,len(original),24,endpoint=False).astype(int)
            curves.append((original[chosen],item['epsilon'],item['parent'],'smooth'))
        else:
            reduced = Polygon(original).simplify(.004, preserve_topology=True)
            curves.append((np.asarray(reduced.exterior.coords)[:-1],item['epsilon'],item['parent'],'polygon'))
    return curves


def properties(curves, wave, panel_density=5.0):
    epsilon = np.r_[1., [e for _,e,_,_ in curves]]
    interfaces, modes, labels, scales = [], [], [], []
    for j,(x,e,parent,kind) in enumerate(curves):
        vertices = len(x)
        edges = np.roll(x,-1,axis=0)-x
        lengths = np.linalg.norm(edges,axis=1)
        total = lengths.sum()
        panels = max(vertices,ceil(panel_density*total*np.sqrt(max(e,epsilon[parent]))/wave))
        interfaces.append(bie.Boundary(x,j+1,parent,kind=kind,panels=panels,
                                       grading=1.5 if kind=='polygon' else 1.))
        node_length = .5 * (lengths + np.roll(lengths,1))
        chord = (edges/lengths[:,None]) + np.roll(edges/lengths[:,None],1,axis=0)
        normal = np.column_stack((chord[:,1],-chord[:,0]))
        normal /= np.linalg.norm(normal,axis=1,keepdims=True)
        if np.sum(x[:,0]*np.roll(x[:,1],-1)-x[:,1]*np.roll(x[:,0],-1)) < 0:
            normal = -normal
        angle = 2*np.pi*np.r_[0,np.cumsum(lengths[:-1])] / total
        # The weighted Gram puts each retained parameter in RMS physical length.
        harmonics = min(3,(vertices-1)//2)
        bank = np.column_stack([np.ones(vertices)] + [f(m*angle) for m in range(1,harmonics+1)
                                                      for f in (np.cos,np.sin)])
        gram = bank.T @ (bank * (node_length / total)[:,None])
        lam, vectors = np.linalg.eigh(gram)
        bank = bank @ (vectors / np.sqrt(lam)) @ vectors.T
        modes.append(.03*wave*bank.T[:,:,None]*normal[None,:,:])
        labels.extend([f'loop{j+1}:mean'] + [f'loop{j+1}:{which}{m}'
                      for m in range(1,harmonics+1) for which in ('cos','sin')])
        scales.append(dict(loop=j+1, points=len(x), panels=panels, kind=kind,
                           waves_length=float(total/wave), normal_RMS_waves=.03))
    shape_count = len(labels)
    count = shape_count + len(curves)
    directions, start = [], 0
    eps_directions = np.zeros((count,len(epsilon)))
    for j,mode in enumerate(modes):
        block = np.zeros((count,*mode.shape[1:]))
        block[start:start+len(mode)] = mode
        directions.append(block)
        eps_directions[shape_count+j,j+1] = .25
        start += len(mode)
    return interfaces,epsilon,directions,eps_directions,shape_count,labels,scales


def real_system(j, nshape):
    values = np.vstack((j.real, j.imag))
    shape, eps = values[:,:nshape], values[:,nshape:]
    u,s,_ = np.linalg.svd(eps,full_matrices=False)
    rank = int(np.count_nonzero(s > 1e-10*s[0])) if len(s) and s[0] else 0
    basis = u[:,:rank]
    return shape - basis @ (basis.T @ shape), rank


def info(a):
    _,sigma,vh = np.linalg.svd(a,full_matrices=False)
    return sigma,vh.T


def analyze_one(item):
    ident, curves, online, destination, *specification = item
    config=specification[0] if specification else {}
    if not curves:
        return None
    output = destination/f'{ident}.json'
    if output.is_file():
        return json.loads(output.read_text())
    f = load(online)
    k = float(f['k0'])
    tx,rx = f['incident_directions'],f['receiver_points']
    even = ((np.arange(len(tx))[:,None] + np.arange(len(rx))[None,:]) % 2 == 0).ravel()
    assert even.sum()*2 == even.size
    bodies,epsilon,dot,eps_dot,shapes,labels,geometry = properties(
        curves,2*np.pi/k,config.get('panel_density',5.))
    shape_matrices, prediction = {}, {}
    for polar in ('TM','TE'):
        val, jac = bie.value_jac(bodies,epsilon,k,bie.Ports(tx,rx,polar),dot,eps_dot,
                                  order=config.get('order',4))
        shape_matrices[polar] = jac.reshape(-1,jac.shape[-1]) / float(f[f'sigma_{polar.lower()}'])
        prediction[polar] = val
    tm, te = shape_matrices['TM'],shape_matrices['TE']
    combinations = {'tm':tm, 'te':te,
                    'fold_a':np.where(even[:,None],tm,te),
                    'fold_b':np.where(even[:,None],te,tm),
                    'stacked':np.vstack((tm,te))}
    systems = {key:real_system(val,shapes) for key,val in combinations.items()}
    stats = {key:info(matrix) for key,(matrix,_) in systems.items()}
    _,v_tm = stats['tm']
    weak = v_tm[:,-max(1,ceil(shapes/4)):]
    weak_scale = float(np.linalg.norm(systems['tm'][0] @ weak) / np.sqrt(weak.shape[1]))
    metrics = {}
    for name, (singular, v) in stats.items():
        mat, rank_eps = systems[name]
        power = float(np.linalg.norm(mat @ weak) / np.sqrt(weak.shape[1]))
        metrics[name] = dict(spectrum=singular.tolist(), above_noise=int(np.sum(singular>=1.)),
                             nuisance_eps_rank=rank_eps, weak_tm_rms=power,
                             weak_gain_ratio=power/weak_scale if weak_scale>1e-12 else None,
                             weak_tm_view_alignment=np.rad2deg(subspace_angles(weak,v[:,-weak.shape[1]:])).tolist())
    interpretable = {}
    mean_modes = [j for j,key in enumerate(labels) if key.endswith(':mean')]
    for j in mean_modes:
        interpretable[labels[j]] = {arm:float(np.linalg.norm(matrix[:,j]))
                                    for arm,(matrix,_) in systems.items()}
    if len(bodies)==2 and curves[1][2] == 1:
        vector = np.zeros(shapes)
        vector[mean_modes] = [1.,-1.]
        vector /= np.linalg.norm(vector)
        interpretable['wall_thickness_opposed_normal_motion'] = {
            arm:float(np.linalg.norm(matrix @ vector)) for arm,(matrix,_) in systems.items()}
    passed = all(metrics[fold]['weak_gain_ratio'] is not None
                 and metrics[fold]['weak_gain_ratio'] >= 1.2
                 and metrics[fold]['above_noise'] > metrics['tm']['above_noise']
                 for fold in ('fold_a','fold_b'))
    row = dict(id=ident, shape_modes=shapes, interface_quadrature=geometry, labels=labels,
               max_common_complex_channels=int(len(tm)), fold_channels_each_polarization=int(even.sum()),
               complex_polarization_scales={p:float(f[f'sigma_{p}']) for p in ('tm','te')},
               geometric_only=ident.startswith('H'), contrast_amplitude_scale=.25,
               contrast_projection='real-column nuisance projection before shape SVD',
               two_folds_pass=passed, sensitivity=metrics, physical_mode_controls=interpretable)
    save(destination/f'{ident}.npz', j_tm=tm, j_te=te, fold_a_uses_tm=even,
         shape_mode_labels=np.array(labels), nshape=shapes, tm=prediction['TM'], te=prediction['TE'],
         **{f'projected_{key}':matrix for key,(matrix,_) in systems.items()})
    write(output,row)
    return row


def main():
    parser = ArgumentParser()
    parser.add_argument('--run',type=Path,default=TASK/'run')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--group',choices=('historic','fresh'),required=True)
    parser.add_argument('--refined-open',action='store_true')
    cli = parser.parse_args()
    root=cli.run
    destination=root/'spectra'/cli.group
    if cli.group=='historic':
        data=json.loads((root/'sealed'/'historical.json').read_text())
        records=[(r['id'],historic_boundaries(r['shape']),root/'online_input'/f"{r['id']}.npz",destination)
                 for r in data]
    else:
        cohort=root/'sealed'/'cohort.json'
        if cohort.is_file():
            data=json.loads(cohort.read_text())
        else:
            released=set(json.loads((root/'FRESH_READY.json').read_text())['ready_aliases'])
            data=[json.loads(path.read_text()) for path in sorted((root/'sealed').glob('N??.json'))
                  if f'{path.stem}_f05' in released]
        records=[(r['id'],fresh_boundaries(r['geometry']),root/'online_input'/f"{r['id']}_f05.npz",destination)
                 for r in data]
        if cli.refined_open:
            from fitted_reference import split_long_edges
            destination=root/'spectra'/'fresh_cavity_refined'
            records=[]
            for r in data:
                if r['geometry']['family']!='open_cavity':
                    continue
                loop=r['geometry']['loops'][0]
                actual=Polygon(loop['points']).simplify(.0012,preserve_topology=True)
                contour=split_long_edges(np.asarray(actual.exterior.coords)[:-1], .105)
                records.append((r['id'],[(contour,loop['epsilon'],0,'polygon')],
                                root/'online_input'/f"{r['id']}_f05.npz",destination,
                                dict(panel_density=7.,order=5)))
    answers=[]
    with ProcessPoolExecutor(max_workers=cli.workers) as pool:
        for row in pool.map(analyze_one,records):
            if row is not None:
                answers.append(row)
                print(row['id'],row['two_folds_pass'],{name:v['weak_gain_ratio']
                      for name,v in row['sensitivity'].items()},flush=True)
    write(destination/'index.json',answers)


if __name__=='__main__':
    main()
