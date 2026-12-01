"""Grid sensitivity at the two physical sides of each registered shape boundary."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from acquire import obs_id
from fine import Fine, sample_fields
from coarse import Coarse
from materials import (CAVITY, FIELD_SOURCES, POLYGON, STRIPS, SIDE, K, acquisition, contrast, moments, cell_geometry,
                       geometry, interface_samples)


def tips(shape):
    boundaries = [('cavity',CAVITY,-1)] if shape=='shell' else [('poly',POLYGON,1)]+[
        (f'strip{i}-',v,1) for i,v in enumerate(STRIPS)]
    pts,ns,labels,ww=[],[],[],[]
    for name,v,side in boundaries:
        vn=np.roll(v,-1,axis=0)
        orient=np.sign(np.sum(v[:,0]*vn[:,1]-vn[:,0]*v[:,1]))
        for i,(p,q) in enumerate(zip(v,vn)):
            delta=q-p
            length=np.linalg.norm(delta)
            trim=min(.034,.235*length)
            n=side*orient*np.array([delta[1],-delta[0]])/length
            distances=trim*(.5+np.arange(6))/6
            for s in np.r_[distances, length-distances]:
                pts.append(p+s*delta/length)
                ns.append(n)
                labels.append(f'{name}{i}')
                ww.append(trim/6)
    return tuple(np.array(a) for a in (pts,ns,labels,ww))


def weighted(data,w):
    energy = np.square(np.abs(data)).reshape(len(w), -1).sum(axis=1)
    return float(np.sqrt(w @ energy))


def check(grid_data,xy,n,tags,w,offset,shape,pol,region,archive):
    xy_l,xy_r=xy-offset*n,xy+offset*n
    eps_l=1+contrast(shape,*xy_l.T)
    eps_r=1+contrast(shape,*xy_r.T)
    ok=(eps_l>1.5)&(eps_r==1)
    w_total=w.sum()
    n,w,tags=n[ok],w[ok],tags[ok]
    states={}
    for pitch,(axis,total) in grid_data.items():
        left=sample_fields(pol,axis,total,xy_l[ok],eps_l[ok])
        right=sample_fields(pol,axis,total,xy_r[ok],eps_r[ok])
        states[pitch]=dict(E=np.stack((left[0],right[0]),axis=1),D=np.stack((left[1],right[1]),axis=1))
    rows=[]
    groups={'all':np.ones(len(w),dtype=bool)}
    for label in ('cavity','strip','poly','outer'):
        mask=np.char.startswith(tags,label)
        if np.any(mask):
            groups[label]=mask
    for group,mask in groups.items():
        row=dict(shape=shape,pol=pol,region=region,subgroup=group,offset=offset,
                 points=int(mask.sum()),included_fraction=float(w[mask].sum()/w_total))
        for field in ('E','D'):
            a=states[73][field][mask]
            b=states[109][field][mask]
            row[f'{field}_two_sides_rel_73_vs109']=weighted(a-b,w[mask])/weighted(b,w[mask])
            delta=(a[:,1]-a[:,0])-(b[:,1]-b[:,0])
            tangent=np.column_stack((-n[:,1],n[:,0]))[mask]
            if pol=='TM':
                proj=dict(normal=np.zeros_like(delta[:,0]),tangent=delta[:,0])
            else:
                proj=dict(normal=np.einsum('ncs,nc->ns',delta,n[mask]),
                          tangent=np.einsum('ncs,nc->ns',delta,tangent))
            scale=np.sqrt(w[mask].sum()*len(FIELD_SOURCES))
            for direction,val in proj.items():
                row[f'{field}_{direction}_two_point_diff_rms_incident']=weighted(val,w[mask])/scale
        rows.append(row)
    # Keep each measured difference at the official ±2/109 offset.
    if offset==2/109:
        archive.update({f'{region}_xy':xy[ok],f'{region}_normal':n,f'{region}_weight':w,
                        f'{region}_label':tags,f'{region}_eps_in':eps_l[ok],f'{region}_eps_out':eps_r[ok]})
        for pitch,fields in states.items():
            for name,val in fields.items():
                archive[f'{region}_{pitch}_{name}']=val
    return rows


def coarse_check(output):
    wall, cpu=perf_counter(), process_time()
    rows=[]
    theta,rx,rxp,*_=acquisition()
    for shape in ('shell','corner_gap'):
        chi=moments(shape,24)['mean']
        for pol in ('TM','TE'):
            sides_path=output/f'{shape}_{pol}_interface_grids.npz'
            with np.load(sides_path) as archive:
                for state in (('pulse','rt0') if pol=='TE' else ('pulse',)):
                    op=Coarse(pol,24,SIDE,K,theta[FIELD_SOURCES],rx,rxp,method=state)
                    sol=op.forward(chi)
                    for region in ('main','near_vertex'):
                        xy=archive[f'{region}_xy']
                        n=archive[f'{region}_normal']
                        w=archive[f'{region}_weight']
                        xm,xp=xy-(2/109)*n,xy+(2/109)*n
                        left=op.sample(chi,sol,xm)
                        right=op.sample(chi,sol,xp)
                        sample=cell_geometry(chi)
                        registered=np.abs(sample(*xp.T)[0]-sample(*xm.T)[0])>.25
                        row=dict(shape=shape,pol=pol,state=state,region=region,
                                 weighted_registered_fraction=float(w[registered].sum()/w.sum()))
                        tangent=np.column_stack((-n[:,1],n[:,0]))
                        for field,l,r in zip(('E','D'),left,right):
                            pred=np.stack((l,r),axis=1)
                            for pitch in (109,73):
                                suffix='' if pitch==109 else '_vs73'
                                ref=archive[f'{region}_{pitch}_{field}']
                                row[f'{field}_two_sides_relative{suffix}']=weighted(pred-ref,w)/weighted(ref,w)
                                diff=(r-l)-(ref[:,1]-ref[:,0])
                                scale=np.sqrt(w.sum()*len(FIELD_SOURCES))
                                if pol=='TE':
                                    for direction,vector in [('normal',n),('tangent',tangent)]:
                                        along=np.einsum('ncs,nc->ns',diff,vector)
                                        row[f'{field}_{direction}_two_point_error_rms_incident{suffix}']=weighted(along,w)/scale
                                else:
                                    row[f'{field}_normal_two_point_error_rms_incident{suffix}']=0.
                                    row[f'{field}_tangent_two_point_error_rms_incident{suffix}']=weighted(diff[:,0],w)/scale
                        rows.append(row)
    (output/'coarse_true_interface_check.json').write_text(json.dumps(rows,indent=2)+'\n')
    costs=dict(wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,physical_solves=6,
               notes='This receipt times the final six coarse solves. Development replays are additional unmetered cost.')
    (output/'coarse_true_interface_cost.json').write_text(json.dumps(costs,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--coarse-only',action='store_true',help='Replay coarse states against saved reference sides.')
    args=parser.parse_args()
    output=args.run/'review'
    output.mkdir(exist_ok=True)
    if args.coarse_only:
        coarse_check(output)
        return
    theta=acquisition()[0][FIELD_SOURCES]
    rows,actual=[],[]
    for shape in ('shell','corner_gap'):
        for pol in ('TM','TE'):
            ident=obs_id(shape,pol)
            with np.load(args.run/'fields'/f'{ident}.npz') as f:
                grid_data={109:(f['axis'],f['total'][...,FIELD_SOURCES])}
            op=Fine(73)
            total,_,stats=op.solve_case(pol,theta,shape_fn=geometry(shape))
            grid_data[73]=op.axis,total
            actual.append(dict(shape=shape,pol=pol,**stats))
            archive={}
            for region,probes in [('main',interface_samples(shape)),('near_vertex',tips(shape))]:
                for gap in (1.5/109,2/109):
                    rows.extend(check(grid_data,*probes,gap,shape,pol,region,archive))
            np.savez_compressed(output/f'{shape}_{pol}_interface_grids.npz',sources=FIELD_SOURCES,**archive)
            print(shape,pol,'complete',flush=True)
    (output/'true_interface_grid_check.json').write_text(
        json.dumps(dict(solve_costs=actual,rows=rows),indent=2)+'\n')
    coarse_check(output)


if __name__=='__main__':
    main()
