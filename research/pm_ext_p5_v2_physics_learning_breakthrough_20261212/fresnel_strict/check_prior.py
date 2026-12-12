"""Independent 27-neighbor evaluation of D on analytic fields. No target data."""
from solver import Fixed, np
from pathlib import Path
from itertools import product
from time import perf_counter
import json


def explicit(z):
    u=z/max(.05,z.max())
    w=1.+2.*u
    a=np.pad(w,1,mode="edge")
    b=np.pad(z,1,mode="edge")
    n=np.zeros_like(z)
    d=np.zeros_like(z)
    contrasts=np.zeros_like(z)
    for idx in product([-1,0,1],repeat=3):
        select=tuple(slice(1+i,1+i+q) for i,q in zip(idx,z.shape))
        kernel=np.prod([.5 if j==0 else .25 for j in idx])
        n+=kernel*a[select]*b[select]
        d+=kernel*a[select]
        if sum(abs(i) for i in idx)==1:
            contrasts+=((b[select]-z)/max(.05,z.max()))**2
    v=n/d
    v=(v*np.clip(z.sum()/max(1.e-12,v.sum()),.5,2.)).clip(0.,7.)
    blend=.12+.48/(1+contrasts/(6*.15**2))
    return (z+blend*(v-z)).clip(0.,7.)


def check():
    start=perf_counter()
    g=np.random.default_rng(277461)
    prior=Fixed()
    xyz=np.indices((24,)*3)
    z=np.clip(2.+np.sin(xyz[0]/2.4)-np.cos(xyz[2]/3.)+2.*g.standard_normal((24,)*3),0.,7.)
    y=prior.prox(z)
    manual=explicit(z)
    rotated=prior.prox(z.transpose(2,0,1)[::-1].copy())
    record=dict(manual_abs_max=float(abs(y-manual).max()),manual_relative=float(
        np.linalg.norm(y-manual)/np.linalg.norm(manual)),
        equivariance_max=float(abs(rotated-y.transpose(2,0,1)[::-1]).max()),
        dc_max=float(max(np.max(abs(prior.prox(np.zeros_like(z)+level)-level)) for level in (0.,1.,7.))),
        analytic_kernel_sum=float(Fixed.blur(np.eye(24)[...,None]*np.ones((1,1,24))).sum()/(24*24)),
        elapsed_s=perf_counter()-start)
    assert record["manual_abs_max"]<1.e-5 and record["equivariance_max"]<1.e-5 and record["dc_max"]<1.e-5
    print(record)
    return record


if __name__=="__main__":
    (Path(__file__).parent/"prior_check.json").write_text(json.dumps(check(),indent=2)+"\n")
