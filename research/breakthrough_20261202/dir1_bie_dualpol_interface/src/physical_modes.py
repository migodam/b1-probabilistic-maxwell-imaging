"""Compare how two known interface motions change actual complex ports."""

from argparse import ArgumentParser
import json
from math import ceil
from pathlib import Path

import numpy as np

import bie
from prepare_observations import TASK, load, save, write
from spectral_audit import historic_boundaries, real_system


def unit(vectors):
    return vectors/np.linalg.norm(vectors,axis=-1,keepdims=True)


def reference_normal(points):
    steps=unit(np.roll(points,-1,axis=0)-points)
    tangent=unit(steps+np.roll(steps,1,axis=0))
    normal=np.column_stack((tangent[:,1],-tangent[:,0]))
    area=np.sum(points[:,0]*np.roll(points[:,1],-1)
                -points[:,1]*np.roll(points[:,0],-1))
    return normal*np.sign(area)


def case_directions(alias, curves):
    shape_count=2
    count=shape_count+len(curves)
    shape=[np.zeros((count,len(r[0]),2)) for r in curves]
    if alias=='H01':
        # 0.02 wavelength mean thickness increases from equal motions of each face.
        shape[0][0]=.01*reference_normal(curves[0][0])
        shape[1][0]=-.01*reference_normal(curves[1][0])
        # Rigid horizontal displacement of all interfaces.
        for dot in shape:
            dot[1,:,0]=.02
        names=('wall_thickness_002_wave','rigid_x_002_wave')
    elif alias=='H05':
        # Rigid outward displacement of the two dielectric strips.
        center=np.array([row[0].mean(axis=0) for row in curves])
        across=unit(center[2]-center[1])
        shape[1][0]=-.01*across
        shape[2][0]=.01*across
        pts=curves[0][0]
        first=unit(np.roll(pts,1,axis=0)-pts)
        second=unit(np.roll(pts,-1,axis=0)-pts)
        tip=int(np.argmax(np.sum(first*second, axis=1)))
        shape[0][1,tip]=-.02*unit(first[tip]+second[tip])
        names=('thin_gap_width_002_wave','sharpest_tip_002_wave')
    else:
        raise KeyError(alias)
    amplitudes=np.zeros((count,len(curves)+1))
    for j in range(len(curves)):
        amplitudes[shape_count+j,j+1]=.25
    return names,shape,amplitudes


def main():
    cli=ArgumentParser()
    cli.add_argument('--run',type=Path,default=TASK/'run')
    root=cli.parse_args().run
    destination=root/'spectra'/'physical_modes'
    rows=[]
    for alias,shape_name in (('H01','shell'),('H05','corner_gap')):
        curves=historic_boundaries(shape_name)
        epsilon=np.r_[1.,[row[1] for row in curves]]
        k0=2*np.pi
        dataset=load(root/'online_input'/f'{alias}.npz')
        tx,rx=dataset['incident_directions'],dataset['receiver_points']
        same_ports=((np.arange(len(tx))[:,None]+np.arange(len(rx))[None,:])%2==0).ravel()
        boundaries=[]
        for j,(x,eps,parent,kind) in enumerate(curves):
            perimeter=np.linalg.norm(np.roll(x,-1,axis=0)-x,axis=1).sum()
            panels=max(len(x),ceil(8*perimeter*np.sqrt(max(eps,epsilon[parent]))))
            boundaries.append(bie.Boundary(x,j+1,parent,kind=kind,panels=panels,grading=1.7))
        names,transport,amplitude=case_directions(alias,curves)
        raw={}
        whitened={}
        for p in ('tm','te'):
            _,J=bie.value_jac(boundaries,epsilon,k0,bie.Ports(tx,rx,p.upper()),
                              transport,amplitude,order=4)
            raw[p]=J
            whitened[p]=J.reshape(-1,J.shape[-1])/float(dataset[f'sigma_{p}'])
        tm,te=whitened['tm'],whitened['te']
        arms=dict(tm=tm,te=te,fold_a=np.where(same_ports[:,None],tm,te),
                  fold_b=np.where(same_ports[:,None],te,tm))
        result={arm:dict(zip(names,np.linalg.norm(real_system(matrix,len(names))[0],axis=0).tolist(),
                             strict=True)) for arm,matrix in arms.items()}
        row=dict(id=alias,physical_modes=names,
                 absolute_port_l2={p:dict(zip(names,np.linalg.norm(J[:,:,:2],axis=(0,1)).tolist(),
                                                strict=True)) for p,J in raw.items()},
                 after_real_epsilon_elimination=result,
                 geometry_only=True,panel_counts=[loop.panels for loop in boundaries])
        rows.append(row)
        save(destination/f'{alias}.npz',tm=raw['tm'],te=raw['te'],fold_a_uses_tm=same_ports)
        print(alias,json.dumps(result),flush=True)
    write(destination/'index.json',rows)


if __name__=='__main__':
    main()
