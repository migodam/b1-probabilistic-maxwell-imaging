"""Offline material and independent complex-port evaluation of sealed selections."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from math import ceil
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from shapely import contains_xy, prepare
from shapely.geometry import Polygon

import bie
from prepare_observations import TASK, WORKSPACE, load, save, write
from shape_geometry import sampled, unpack


POLS = ('tm','te')
PIXELS = ('soft_cie','nie','dbim')
OLD = WORKSPACE / 'research' / 'base_polarization_20261202'


def axes(roi, n):
    xmin,xmax,ymin,ymax = roi
    relative = (np.arange(n)+.5)/n
    return xmin+(xmax-xmin)*relative, ymin+(ymax-ymin)*relative


def relative(delta, baseline):
    return float(np.linalg.norm(delta) / max(np.linalg.norm(baseline),np.finfo(float).tiny))


def position_tags(points, tags, roi):
    xmin,xmax,ymin,ymax=roi
    ix = np.floor((np.asarray(points)[:,0]-xmin)/(xmax-xmin)*tags.shape[1]).astype(int)
    iy = np.floor((np.asarray(points)[:,1]-ymin)/(ymax-ymin)*tags.shape[0]).astype(int)
    valid = (ix>=0)&(ix<tags.shape[1])&(iy>=0)&(iy<tags.shape[0])
    return np.where(valid,tags[iy.clip(0,tags.shape[0]-1),ix.clip(0,tags.shape[1]-1)],0)


def exterior(tags):
    return np.unique(np.r_[tags[0],tags[-1],tags[:,0],tags[:,-1]])


def material_polygons(polygons, epsilon, parents, x, y):
    x,y=np.broadcast_arrays(x,y)
    result=np.ones(x.shape)
    depths=[0]
    for j in range(len(parents)):
        cursor=j+1
        visited=set()
        while cursor:
            if cursor in visited:
                raise ValueError('cyclic material nesting')
            visited.add(cursor)
            cursor=int(parents[cursor-1])
        depths.append(len(visited))
    for j in np.argsort(depths[1:],kind='stable'):
        result[contains_xy(polygons[j],x,y)] = epsilon[j+1]
    return result


def shape_payload(bundle):
    curves=unpack(bundle)
    contours=[sampled(curve,factor=max(12,ceil(384/len(curve.points)))) for curve in curves]
    polygons=[Polygon(points) for points in contours]
    for polygon in polygons:
        if not polygon.is_valid:
            raise ValueError('Selected spline has an invalid densely sampled material boundary.')
        prepare(polygon)
    return curves,polygons,contours


def selected_material(selected, method, roi):
    if method=='bie':
        curves,polygons,contours=shape_payload(selected)
        decoder=partial(material_polygons, polygons, selected['epsilon'], selected['parent'])
        return decoder, contours
    eps=np.asarray(selected['epsilon'],dtype=float)
    if eps.ndim==1:
        side=int(np.sqrt(eps.size))
        eps=eps.reshape(side,side)
    xmin,xmax,ymin,ymax=roi

    def pixels(x,y):
        x,y=np.broadcast_arrays(x,y)
        ix=np.floor((x-xmin)/(xmax-xmin)*eps.shape[1]).astype(int)
        iy=np.floor((y-ymin)/(ymax-ymin)*eps.shape[0]).astype(int)
        valid=(ix>=0)&(iy>=0)&(ix<eps.shape[1])&(iy<eps.shape[0])
        return np.where(valid,eps[iy.clip(0,eps.shape[0]-1),ix.clip(0,eps.shape[1]-1)],1.)

    return pixels,[]


def historical_material(shape, x, y):
    sys.path.insert(0,str(OLD))
    from materials import contrast
    return 1+contrast(shape,x,y)


def true_geometry(geometry):
    polygons=[Polygon(loop['points']) for loop in geometry['loops']]
    for polygon in polygons:
        prepare(polygon)
    return partial(material_polygons,polygons,[1]+[loop['epsilon'] for loop in geometry['loops']],
                   [loop['parent'] for loop in geometry['loops']])


def iou(a,b):
    return float(np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b)))


def separate(tags, centers, roi, least):
    numbers=position_tags(centers,tags,roi)
    distinct=np.unique(numbers[numbers>0])
    count=np.bincount(tags.ravel())
    figure_ids=np.flatnonzero(count[1:]>=least)+1
    return dict(true_components=len(centers), recovered_centers=int(np.count_nonzero(numbers)),
                recovered_components=int(len(distinct)),
                false_bodies=int(len(np.setdiff1d(figure_ids,distinct))))


def historical_anatomy(shape, phase, decoder, roi, grid_x, grid_y):
    from materials import CAVITY, DISKS, STRIPS, polygon_mask

    if shape=='shell':
        air=polygon_mask(grid_x[None,:],grid_y[:,None],CAVITY)
        cavity=phase[air]
        out=dict(cavity_air_fraction=float(np.mean(cavity<=1.6)),
                 cavity_chi_rms=float(np.sqrt(np.mean((cavity-1)**2))))
        center=np.mean(CAVITY,axis=0)[None,:]
        for threshold,name in ((1.6,'air'),(3.7,'low')):
            tags,_=label(phase<=threshold)
            p=position_tags(center,tags,roi)[0]
            closed=bool(p and p not in exterior(tags))
            out[f'enclosed_{name}']=closed
            out[f'cavity_iou_{name}']=iou(tags==p,air) if closed else 0.
        out['success']=out['enclosed_low'] and out['cavity_air_fraction']>=.80
        return out
    if shape=='corner_gap':
        arc=np.linspace(.12,.88,171)[:,None]
        lines=[]
        for rectangle in STRIPS:
            start,end=.5*(rectangle[0]+rectangle[3]),.5*(rectangle[1]+rectangle[2])
            lines.append(start+arc*(end-start))
        a,b=(decoder(*line.T)>=3.9 for line in lines)
        air=decoder(*(.5*(lines[0]+lines[1])).T)<=1.6
        got=float(np.mean(a&b&air))
        return dict(air_fraction=float(air.mean()), strip_core_fraction=float((a.mean()+b.mean())/2),
                    gap_and_strips_fraction=got, success=got>=.50)
    if shape=='sparse':
        tags,_=label(phase>=2.75)
        out=separate(tags,[row[:2] for row in DISKS],roi,4)
        out['success']=out['recovered_components']==4 and out['false_bodies']==0
        return out
    return {}


def fresh_anatomy(geometry, phase, truth, roi):
    family=geometry['family']
    support,actual=phase>=2.75,truth>=2.75
    out=dict(support_iou=iou(support,actual))
    outer=np.asarray(geometry['loops'][0]['points'])
    if family=='closed_shell':
        holes=[record for record in geometry['loops'] if record['epsilon']==1.]
        cavities=[Polygon(record['points']) for record in holes]
        tags,_=label(phase<2.75)
        hit=position_tags([record['seed'] for record in holes],tags,roi)
        x,y=axes(roi,len(phase))
        fraction=[float(np.mean(phase[contains_xy(hole,x[None,:],y[:,None])]<=1.6)) for hole in cavities]
        out.update(enclosed=int(len(set(hit)-set(exterior(tags))-{0})),true_cavities=len(holes),
                   cavity_air_fractions=fraction)
        out['success']=out['enclosed']==len(holes) and min(fraction)>=.8 and out['support_iou']>=.45
    elif family=='open_cavity':
        tags,_=label(phase<2.75)
        air,opening,ext=position_tags([geometry['landmarks'][name] for name in
                                      ('air_center','opening_center','exterior_sample')],tags,roi)
        out.update(cavity_connected_to_exterior=bool(air and air in exterior(tags)),
                   opening_is_air=bool(opening),cavity_opening_same=bool(air and air==opening),
                   cavity_probe_reaches_exterior_sample=bool(air and air==ext))
        out['success']=(out['cavity_connected_to_exterior'] and out['opening_is_air']
                        and out['cavity_opening_same'] and out['support_iou']>=.55)
    elif family=='angular':
        edge_p=support&~binary_erosion(support)
        edge_t=actual&~binary_erosion(actual)
        pixel=((roi[3]-roi[2])/len(phase),(roi[1]-roi[0])/len(phase))
        if edge_t.any() and edge_p.any():
            distances=np.r_[distance_transform_edt(~edge_t,sampling=pixel)[edge_p],
                            distance_transform_edt(~edge_p,sampling=pixel)[edge_t]]
            percentile=float(np.quantile(distances,.90))
        else:
            percentile=None
        out.update(boundary_bidirectional_p90=percentile, corner_count=len(outer))
        out['success']=percentile is not None and percentile<=.10 and out['support_iou']>=.65
    else:
        tags,_=label(support)
        pixel_area=(roi[1]-roi[0])*(roi[3]-roi[2])/phase.size
        out.update(separate(tags,geometry['landmarks']['centers'],roi,ceil(.01/pixel_area)))
        out['success']=(out['recovered_components']==out['true_components'] and out['false_bodies']==0
                        and out['support_iou']>=.45)
    return out


def score_material(ident, selected, method, roi, specimen):
    estimate,contours=selected_material(selected,method,roi)
    nx=512
    x,y=axes(roi,nx)
    reconstruction=estimate(x[None,:],y[:,None])
    artifacts=dict(x=x,y=y,reconstructed_epsilon=reconstruction)
    if ident.startswith('F'):
        return {},artifacts
    if ident.startswith('H'):
        shape=specimen['shape']
        ground=partial(historical_material,shape)
        actual=ground(x[None,:],y[:,None])
        analysis=historical_anatomy(shape,reconstruction,estimate,roi,x,y)
        threshold=1.225 if shape=='gaussian' else 1.01
    else:
        geometry=specimen['geometry']
        ground=true_geometry(geometry)
        actual=ground(x[None,:],y[:,None])
        analysis=fresh_anatomy(geometry,reconstruction,actual,roi)
        threshold=1.01
    artifacts.update(truth_epsilon=actual)
    x,y=axes(roi,1024)
    dense=estimate(x[None,:],y[:,None])
    truth=ground(x[None,:],y[:,None])
    inside=truth>=threshold
    diff=dense-truth
    score=dict(material=relative(diff,truth-1),inside=relative(diff[inside],(truth-1)[inside]),
               background=relative(diff[~inside],truth-1),
               background_rms=float(np.sqrt(np.mean(diff[~inside]**2))),
               material_grid512=relative(reconstruction-actual,actual-1),
               eps_max=float(dense.max()),eps_min=float(dense.min()),contours_count=len(contours))
    return score|analysis,artifacts


def predict_bie(selected, k0, source_coordinates, receivers, pol, source_kind, gains, refinement):
    curves=unpack(selected)
    boundaries=[bie.Boundary(curve.points,j+1,int(selected['parent'][j]),
                            panels=max(len(curve.points),ceil(refinement*selected['panels'][j])))
                for j,curve in enumerate(curves)]
    ports=bie.Ports(source_coordinates,receivers,pol.upper(),source_kind=source_kind,source_gains=gains)
    return bie.value(boundaries,selected['epsilon'],k0,ports,order=4)


def score_ports(ident, selected, method, reference, observation, cached=None):
    k0=float(reference['k0'])
    kind='point' if ident.startswith('F') else 'plane'
    available=[p for p in POLS if f'truth_{p}' in reference]
    points=reference['receiver_points']
    sources=reference['source_positions' if kind=='point' else 'incident_directions']
    double=reference['double_hold']
    if kind=='point':
        masks=dict(double=double,source=reference['source_hold'],receiver=reference['receiver_hold'])
    elif ident.startswith('H'):
        masks=dict(double=double,source=reference['tx_hold'][:,None]&~reference['rx_hold'][None,:],
                   receiver=~reference['tx_hold'][:,None]&reference['rx_hold'][None,:])
    else:
        masks=dict(double=double)
    union=np.logical_or.reduce(list(masks.values()))
    ss,rr=union.any(axis=1),union.any(axis=0)
    where=np.ix_(ss,rr)
    metrics={}
    if cached is not None:
        expected_audit=selected['selected_audit'].item()
        if (cached['selected_audit'].item()!=expected_audit
                or not np.array_equal(cached['source_coordinates'],sources[ss])
                or not np.array_equal(cached['receiver_points'],points[rr])):
            raise ValueError('Held prediction does not match selected serial or held geometry.')
    if method!='bie' and cached is None:
        from invert_pixels import predict_selected
    arrays=dict(eval_source_indices=np.flatnonzero(ss),eval_receiver_indices=np.flatnonzero(rr),
                **{f'mask_{name}':mask[where] for name,mask in masks.items()})
    for pol in available:
        gains=reference.get(f'source_gains_{pol}')
        if gains is not None:
            gains=gains[ss]
        truth=reference[f'truth_{pol}'][where]
        if cached is not None:
            prediction=cached[f'prediction_{pol}']
        elif method=='bie':
            prediction=predict_bie(selected,k0,sources[ss],points[rr],pol,kind,gains,1.)
            if ident.startswith(('H','F')):
                refined=predict_bie(selected,k0,sources[ss],points[rr],pol,kind,gains,1.38)
                metrics[f'refine_discrepancy_{pol}']=relative(refined-prediction,refined)
                arrays[f'refined_{pol}']=refined
        else:
            prediction=predict_selected(selected, k0=k0, source_coordinates=sources[ss],
                                        receiver_points=points[rr], polarization=pol,
                                        source_kind=kind, source_gains=gains, roi=reference['roi'])
        arrays[f'prediction_{pol}']=prediction
        for key,mask in masks.items():
            use=mask[where]
            metrics[f'{key}_{pol}']=relative((prediction-truth)[use],truth[use])
        if ident.startswith('N') and f'coarser_{pol}' in reference:
            old=reference[f'coarser_{pol}'][where]
            use=masks['double'][where]
            metrics[f'double_at_prior_grid_{pol}']=relative((prediction-old)[use],old[use])
    for key in masks:
        metrics[key]=float(np.sqrt(np.mean([metrics[f'{key}_{p}']**2 for p in available])))
    if ident.startswith('N'):
        metrics['double_at_prior_grid']=float(np.sqrt(
            np.mean([metrics[f'double_at_prior_grid_{p}']**2 for p in available])))
    for pol in available:
        key=f'train_prediction_{pol}'
        if key not in selected:
            continue
        observed=observation[f'train_{pol}']
        mask=observation.get(f'mask_{pol}',np.ones(observed.shape,dtype=bool))
        metrics[f'train_{pol}']=relative((selected[key]-observed)[mask],observed[mask])
    return metrics,arrays


def score_lane(item):
    root,alias,method,mode,folder,specimen=item
    scored=root/'scored'/alias/f'{method}_{mode}'
    receipt=scored/'metrics.json'
    if receipt.is_file():
        row=json.loads(receipt.read_text())
        if 'error' not in row:
            return row
    material_id=alias.split('_')[0]
    row=dict(id=alias,material_id=material_id,method=method,mode=mode)
    try:
        trace=json.loads((folder/'trace.json').read_text())
        if not (folder/'selected.npz').is_file():
            raise FileNotFoundError('No eligible sealed online candidate.')
        selected=load(folder/'selected.npz')
        reference=load(root/'sealed'/f'{material_id}_all.npz')
        observation=load(root/'online_input'/f'{alias}.npz')
        material,arrays=score_material(material_id,selected,method,observation['roi'],specimen)
        saved=root/'held_predictions'/alias/f'{method}_{mode}.npz'
        cached=load(saved) if material_id.startswith('N') and saved.is_file() else None
        field,ports=score_ports(material_id,selected,method,reference,observation,cached)
        timing={key:trace[key] for key in ('wall_budget_s','wall_actual_s','cpu_actual_s',
                 'selected_wall_s','selected_audit','stop') if key in trace}
        row.update(material,**field,**timing)
        save(scored/'arrays.npz',**arrays,**ports)
    except (ValueError,RuntimeError,KeyError,OSError,np.linalg.LinAlgError,FloatingPointError) as error:
        row['error']=f'{type(error).__name__} {error}'
    write(receipt,row)
    return row


def enumerate_lanes(root, groups):
    mapping={}
    for group, manifest in [('H','historical'),('N','cohort'),('F','fresnel')]:
        if group in groups:
            path=root/'sealed'/f'{manifest}.json'
            mapping.update({row['id']:row for row in json.loads(path.read_text())})
    items=[]
    for alias in sorted((root/'online_predictions').glob('*')):
        material_id=alias.name.split('_')[0]
        if material_id not in mapping:
            continue
        for folder in sorted(alias.iterdir()):
            if not (folder/'trace.json').is_file():
                continue
            method,mode=folder.name.rsplit('_',1)
            if method in ('bie',*PIXELS) and mode in ('tm','dual'):
                items.append((root,alias.name,method,mode,folder,mapping[material_id]))
    return items


def main():
    cli=ArgumentParser()
    cli.add_argument('--run',type=Path,default=TASK/'run')
    cli.add_argument('--groups',default='HNF')
    cli.add_argument('--workers',type=int,default=2)
    args=cli.parse_args()
    for group in args.groups:
        if not (args.run/f'SEALED_PREDICTIONS_{group}.json').is_file():
            cli.error(f'{group} online predictions have not been sealed')
    items=enumerate_lanes(args.run,args.groups)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(score_lane,items):
            rows.append(r)
            print(r['id'],r['method'],r['mode'],r.get('error',r.get('double')),flush=True)
    write(args.run/'scored'/f'ledger_{args.groups}.json', rows)


if __name__=='__main__':
    main()
