"""Offline representation floor and BIE replay for piecewise approximations to a Gaussian."""

import argparse
from math import ceil
from pathlib import Path

import numpy as np

import bie
from prepare_observations import TASK, load, save, write
from spectral_audit import ellipse


def gaussian_contrast(r):
    fade = .5 + .5*np.cos(np.pi*np.clip((r-3)/.8,0,1))
    return 2.25*np.exp(-r**2/2)*fade


def radial_projection(bins, modes):
    radius=np.linspace(0,3.8,bins+1)
    mid=(radius[1:]+radius[:-1])/2
    measure=np.diff(radius**2)
    local=gaussian_contrast(mid)
    integrated=np.array([np.r_[0,np.cumsum(x)] for x in
                         (measure,measure*local,measure*local**2)])
    dp=np.full((modes+1,bins+1),np.inf)
    previous=np.full_like(dp,-1,dtype=int)
    dp[0,0]=0.
    for layers in range(1,modes+1):
        for j in range(layers,bins+1):
            first=integrated[:,layers-1:j]
            span=integrated[:,j,None]-first
            mse=span[2]-span[1]**2/span[0]
            charged=mse+dp[layers-1,layers-1:j]
            parent=int(np.argmin(charged))
            dp[layers,j]=charged[parent]
            previous[layers,j]=parent+layers-1
    encoded=[]
    for layers in range(1,modes+1):
        clean_energy=integrated[2,-1]
        scores=dp[layers]+clean_energy-integrated[2]
        cursor=int(np.argmin(scores))
        minimum=float(scores[cursor])
        shells=[]
        for layer in range(layers,0,-1):
            start=previous[layer,cursor]
            difference=integrated[:,cursor]-integrated[:,start]
            shells.append(dict(outer_radius=float(radius[cursor]),
                               inner_radius=float(radius[start]),contrast=float(difference[1]/difference[0])))
            cursor=start
        encoded.append(dict(layers=layers,material_relative_L2=float(np.sqrt(minimum/clean_energy)),
                            shells=shells))
    return encoded


def ports(row, data, panel_density):
    loops = []
    epsilon = [1.]
    for j, shell in enumerate(row['shells']):
        r = shell['outer_radius']
        control = ellipse(-.13,.12,.217*r,.148*r,-.52,32)
        length = np.linalg.norm(np.roll(control,-1,axis=0)-control,axis=1).sum()
        epsilon.append(1+shell['contrast'])
        panels = max(len(control),ceil(panel_density*length*np.sqrt(epsilon[-1])))
        loops.append(bie.Boundary(control,j+1,j,panels=panels))
    result={}
    for pol in ('tm','te'):
        geometry=bie.Ports(data['incident_directions'],data['receiver_points'],pol.upper())
        result[pol]=bie.value(loops,epsilon,data['k0'].item(),geometry,order=4)
    return result


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',type=Path,default=TASK/'run')
    args=cli.parse_args()
    directory=args.run/'graded_audit'
    data=load(args.run/'sealed'/'H02_all.npz')
    base=radial_projection(1024,8)
    fine=radial_projection(2048,8)
    arrays={}
    train=np.ix_(data['train_tx'],data['train_rx'])
    unseen=data['double_hold']
    for row,reference in zip(fine,base,strict=True):
        row['delta_material_radial_refinement']=abs(row['material_relative_L2']
                                                    -reference['material_relative_L2'])
        if row['layers'] not in (1,2,3,4,6,8):
            continue
        bie._prepared_geometry.cache_clear()
        values=ports(row,data,7.)
        row['ports']={}
        for p,prediction in values.items():
            actual=data[f'truth_{p}']
            delta=prediction-actual
            row['ports'][p]=dict(train=float(np.linalg.norm(delta[train])/np.linalg.norm(actual[train])),
                                 double=float(np.linalg.norm(delta[unseen])/np.linalg.norm(actual[unseen])))
            arrays[f"m{row['layers']}_{p}"]=prediction
        print(row['layers'],row['material_relative_L2'],row['ports'],flush=True)
    save(directory/'ports.npz',**arrays)
    write(directory/'index.json',fine)


if __name__=='__main__':
    main()
