"""Test plane-wave and finite-dipole illumination on the calibration target alone."""

import argparse
import json
from pathlib import Path

import numpy as np
import treams as tm

from twospheres_calibrate import (angular_masks,cluster,cluster_response,directions,
                                 field,load,ls,R,rel,unpack)


def physical_dyadic(points,k):
    r=np.linalg.norm(points,axis=-1)
    unit=points/r[:,None]
    pp=unit[:,:,None]*unit[:,None,:]
    span=np.eye(3)-pp
    near=np.eye(3)-3*pp
    scalar=np.exp(1j*k*r)/(4*np.pi*r)
    tail=1j*k/r-1/r**2
    return scalar[:,None,None]*(k*k*span+tail[:,None,None]*near)


def dipole_modes(k):
    sample=.7/k*np.concatenate((np.eye(3),-np.eye(3),[[.3,.55,.72],[.6,-.4,.72]]))
    source=tm.SphericalWaveBasis.default(1)
    waves=np.asarray(tm.efield(sample,basis=source,k0=k,modetype="singular")).reshape(-1,len(source))
    cartesian=physical_dyadic(sample,k).reshape(-1,3)
    modes=np.linalg.lstsq(waves,cartesian,rcond=None)[0]
    gap=np.linalg.norm(waves@modes-cartesian)/np.linalg.norm(cartesian)
    if gap>1e-12:
        raise ArithmeticError("The l=1 multipole field disagrees with the dipole dyadic")
    return modes,float(gap)


def dipole_field(system,angles):
    k,both,_=system
    modes,gap=dipole_modes(k)
    src,si=np.unique(angles[:,:2],axis=0,return_inverse=True)
    rx,ri=np.unique(angles[:,2],return_inverse=True)
    normalization=np.exp(1j*k*R)*(k*k+1j*k/R-1/R**2)/(4*np.pi*R)
    incident=[]
    for a,p in src:
        location,phi,theta=directions(a,p)
        dipole=tm.SphericalWaveBasis.default(1,positions=[R*location])
        transfer=np.asarray(tm.expand((both.basis,dipole),("regular","singular"),k0=k))
        incident.extend((transfer@modes@np.column_stack([phi,theta])/normalization).T)
    xyz=np.asarray([directions(a,90)[0]*R for a in rx])
    projection=-np.asarray(tm.efield(xyz,k0=k,basis=both.basis,modetype="singular"))[:,2,:]
    coeff=cluster_response(system,np.asarray(incident).T)
    return (projection@coeff).reshape(len(rx),len(src),2)[ri,si],gap


def scores(physical,angles,observed,ok):
    train,dev,held=angular_masks(angles)
    reference=physical.conj()
    per_view={}
    for j,view in enumerate(("raw_difference","iop_processed")):
        design=(reference[:,[0]],reference[:,[1,0]])
        sub={}
        for i,(pol,columns) in enumerate(zip(("PP","TP"),design)):
            eligible=train&ok[:,i]
            gain=ls(columns,observed[:,i,j],eligible)
            predicted=columns@gain
            dev_rows,held_rows=dev&ok[:,i],held&ok[:,i]
            sub[pol]={"dev":rel(predicted[dev_rows],observed[dev_rows,i,j]),
                      "held":rel(predicted[held_rows],observed[held_rows,i,j])}
        per_view[view]=sub
    indexed={(a,r):i for i,(a,p,r) in enumerate(angles) if p==90 and ok[i,0]}
    pairs=[(i,indexed[r,a]) for (a,r),i in indexed.items() if a<r and (r,a) in indexed]
    left,right=np.asarray(pairs).T
    reciprocity=rel(physical[left,0],physical[right,0])
    return {"views":per_view,"pp_reciprocity_gap":reciprocity,"pp_reciprocal_pairs":len(pairs)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standard",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    data=load(args.standard)
    comparisons={}
    for frequency in (4000,6000,8000):
        angles,observed,ok=unpack(data,frequency)
        system=cluster(frequency,10)
        plane=field(system,angles,0,0)
        dipole,gap=dipole_field(system,angles)
        row={"plane":scores(plane,angles,observed,ok),"dipole":scores(dipole,angles,observed,ok),
             "dipole_basis_witness":gap,"dipole_vs_plane_relative_pp_tp":[rel(dipole[:,i],plane[:,i]) for i in (0,1)]}
        comparisons[str(frequency)]=row
        print(json.dumps({"MHz":frequency,**row}),flush=True)
    args.out.write_text(json.dumps(comparisons,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
