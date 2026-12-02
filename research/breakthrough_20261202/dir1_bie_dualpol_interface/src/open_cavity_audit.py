"""Known-geometry propagation check for the four new open cavities."""

import argparse
import json
from math import ceil
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from shapely.geometry import Polygon

import bie
from fitted_reference import split_long_edges
from prepare_observations import TASK, load, save, write


VARIANTS=(
    ('unbalanced',.004,np.inf,5.,4),
    ('same_shape_equalized',.004,.165,5.,4),
    ('same_shape_refined',.004,.105,7.,4),
    ('tighter_geometry_and_quadrature',.0012,.105,7.,5),
)


def ratio(delta, ref):
    return float(np.linalg.norm(delta)/np.linalg.norm(ref))


def run_one(root, destination, material):
    alias=material['id']
    output=destination/f'{alias}.json'
    if output.exists():
        return json.loads(output.read_text())
    loops=material['geometry']['loops']
    assert len(loops)==1
    original=np.asarray(loops[0]['points'])
    epsilon=loops[0]['epsilon']
    view=next(row for row in material['observations'] if row['id'].endswith('_f05'))
    reference=load(root/'sealed'/f'{alias}_all.npz')
    train=(np.array(view['tx']),np.array(view['rx']))
    withheld=(np.flatnonzero(reference['tx_hold']),np.flatnonzero(reference['rx_hold']))
    si,ri=tuple(np.concatenate((a,b)) for a,b in zip(train,withheld,strict=True))
    incident=reference['incident_directions'][si]
    receivers=reference['receiver_points'][ri]
    k0=reference['k0'].item()
    w=2*np.pi/k0
    t=slice(None,len(train[0])),slice(None,len(train[1]))
    h=slice(len(train[0]),None),slice(len(train[1]),None)
    values, costs=[],[]
    arrays=dict(train_tx=train[0],train_rx=train[1],held_src=withheld[0],held_rx=withheld[1])
    ground={pol:reference[f'truth_{pol}'][np.ix_(si,ri)] for pol in ('tm','te')}
    for name,tolerance,maxedge,density,order in VARIANTS:
        bie._prepared_geometry.cache_clear()
        tick,cpu=perf_counter(),process_time()
        polygons=Polygon(original).simplify(tolerance*w,preserve_topology=True)
        outline=np.asarray(polygons.exterior.coords)[:-1]
        outline=split_long_edges(outline,maxedge*w)
        lengths=np.linalg.norm(np.roll(outline,-1,axis=0)-outline,axis=1)
        panels=max(len(outline),ceil(density*lengths.sum()*np.sqrt(epsilon)/w))
        boundary=bie.Boundary(outline,1,0,kind='polygon',panels=panels,grading=1.5)
        row=dict(variant=name,control_points=len(outline),panels=panels,order=order,
                 max_edge_waves=float(lengths.max()/w),sag_tolerance_waves=tolerance)
        this={}
        for pol in ('tm','te'):
            state=bie.solve_state([boundary],[1.,epsilon],k0,
                                  bie.Ports(incident,receivers,pol.upper()),order=order)
            prediction=state.prediction
            row[pol]=dict(train=ratio((prediction-ground[pol])[t],ground[pol][t]),
                          double=ratio((prediction-ground[pol])[h],ground[pol][h]),
                          residual=float(state.residual))
            if values:
                row[pol]['change_train_vs_previous']=ratio(
                    (prediction-values[-1][pol])[t],prediction[t])
            this[pol]=prediction
            arrays[f'{name}_{pol}']=prediction
            del state
        values.append(this)
        row.update(wall=perf_counter()-tick,cpu=process_time()-cpu)
        costs.append(row)
        print(alias,name,{p:row[p]['train'] for p in ('tm','te')},flush=True)
    save(destination/f'{alias}.npz',**arrays)
    result=dict(id=alias,rows=costs)
    write(output,result)
    return result


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--run',type=Path,default=TASK/'run')
    args.add_argument('--only',nargs='+')
    root=args.parse_args()
    destination=root.run/'open_cavity_audit'
    cohort=json.loads((root.run/'sealed'/'cohort.json').read_text())
    all_cases=[]
    for record in cohort:
        if record['geometry']['family']=='open_cavity' and (not root.only or record['id'] in root.only):
            all_cases.append(run_one(root.run,destination,record))
    if not root.only:
        write(destination/'index.json',all_cases)


if __name__=='__main__':
    main()
