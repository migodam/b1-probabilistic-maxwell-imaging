"""Passivity and conservative support/nestedness proofs for frozen data geometry."""

import json

import numpy as np

from generate_groups import BLIND, DEV, OUT
from reference_mfs import geometry

MODE_MAX=np.array([1.,2.,1.,1.,1.,.4,4.,.8,6.,4.,4.,3.,3.,3.])
GRAD_BOUND=np.array([2.,6.,2.,2.,2.,4.,9.,6.,31.,9.,9.,12.,12.,12.])


def upper(g):
    if g["form"]=="star":
        a=np.abs(g["modes"])
        return g["r"]*np.exp(MODE_MAX[:len(a)]@a)
    return g["r"]*max(g["aspect"])*3**(.5-1./g["power"])


def angular_lipschitz(g):
    a=np.abs(g["modes"])
    return upper(g)*(GRAD_BOUND[:len(a)]@a)


def angular_mesh(m):
    # The sphere metric from any point to a sampled node is at most the
    # sum of its nearest polar and azimuth distances, hence pi/m.
    theta=np.linspace(0.,np.pi,m+1)
    azimuth=np.linspace(0.,2*np.pi,2*m,endpoint=False)
    for group in np.array_split(theta,max(1,m//16)):
        t,p=np.meshgrid(group,azimuth,indexing="ij")
        yield np.column_stack((np.sin(t.ravel())*np.cos(p.ravel()),
                               np.sin(t.ravel())*np.sin(p.ravel()),np.cos(t.ravel())))


def gap_lower(outer,inner,m):
    sampled=np.inf
    for unit in angular_mesh(m):
        gap=geometry(outer,unit)[0]-geometry(inner,unit)[0]
        sampled=min(sampled,float(gap.min()))
    lipschitz=angular_lipschitz(outer)+angular_lipschitz(inner)
    return sampled-np.pi/m*lipschitz


def main():
    private=json.loads((OUT/"data_spec/private_manifest.json").read_text())["materials"]
    public={ident:json.loads((OUT/"dev"/(ident+"_geometry.json")).read_text()) for ident in DEV}
    receipt={}
    for ident,phantom in {**public,**private}.items():
        shapes=phantom["surfaces"]
        center=max(abs(np.asarray(phantom["center"])))
        inside=center+upper(shapes[0])
        if inside>=.4 and shapes[0]["form"]=="star":
            m=384
            supported=max(geometry(shapes[0],argument)[0].max() for argument in angular_mesh(m))
            inside=center+supported+np.pi/m*angular_lipschitz(shapes[0])
        proof=dict(id=ident,passive=bool(np.min(np.asarray(phantom["epsilon"])[:,1])>=0),
                   roi_support_proved=bool(inside<.4))
        if len(shapes)==2:
            gap=gap_lower(*shapes,384)
            if gap<=0.:
                gap=gap_lower(*shapes,768)
            proof["nestedness_proved"]=bool(gap>0.)
        receipt[ident]=proof
    (OUT/"data_geometry_validation.json").write_text(json.dumps(receipt,indent=2)+"\n")
    for ident in (*DEV,*BLIND):
        print(receipt[ident],flush=True)


if __name__=="__main__":
    main()
