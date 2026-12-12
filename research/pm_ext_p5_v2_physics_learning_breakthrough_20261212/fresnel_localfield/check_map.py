"""Numerical identities for the local-field map and the no-network control. No observations."""
from pathlib import Path
import json
import argparse
from localfield import np, polar, contrast, fixed, UPPER


def local_reference(p):
    # Independent float64 enumeration of the normalized 27-neighbour stencil.
    scale=max(.05,p.max())
    u=p/scale
    w=1+2*u
    kernel=(1,2,1)
    wz=np.pad(w*p,1,mode="edge")
    wp=np.pad(w,1,mode="edge")
    num=np.zeros_like(p)
    den=np.zeros_like(p)
    n=len(p)
    for i,j,k in np.ndindex(3,3,3):
        key=np.s_[i:i+n,j:j+n,k:k+n]
        coeff=kernel[i]*kernel[j]*kernel[k]
        num+=coeff*wz[key]
        den+=coeff*wp[key]
    y=np.clip(num/den,0,UPPER)
    y=np.clip(y*np.clip(p.sum()/max(y.sum(),1.e-12),.5,2.),0,UPPER)
    t=np.pad(u,1,mode="edge")
    edge=sum((u-t[1+i:1+i+n,1+j:1+j+n,1+k:1+k+n])**2
             for i,j,k in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)])
    blend=.12+.48/(1+edge/(6*.15**2))
    return contrast(np.clip(p+blend*(y-p),0,UPPER))


def main(out):
    s=np.linspace(0.,7.,10001)
    p=polar(s)
    assert np.all(np.diff(p)>0) and p[-1]==UPPER
    rng=np.random.default_rng(121325)
    z=rng.uniform(0.,7.,(24,24,24))
    z[::3,::2,::2]=0
    z[::2,1::3,1::2]=7.
    D=fixed()
    actual=D.prox(z)
    direct=local_reference(polar(z))
    # Test the exact residual relation on unrestricted complex trial fields.
    x=rng.uniform(0.,7.,(24,1))
    field=rng.normal(size=(24,4))+1j*rng.normal(size=(24,4))
    j=rng.normal(size=(24,4))+1j*rng.normal(size=(24,4))
    r=.1*(rng.normal(size=(24,24))+1j*rng.normal(size=(24,24)))
    g=r-np.eye(24)/3.
    old=j-x*(field+g@j)
    new=(1.+x/3.)*(j-polar(x)*(field+r@j))
    q=dict(roundtrip_abs=float(np.max(abs(contrast(p)-s))),
           residual_identity_relative=float(np.linalg.norm(old-new)/np.linalg.norm(old)),
           lower_slope=1/(1+7/3.)**2,inverse_slope_max=(1+7/3.)**2,
           fixed_fp32_vs_explicit_float64_max_abs=float(np.max(abs(actual-direct))),
           fixed_fp32_vs_explicit_float64_relative=float(np.linalg.norm(actual-direct)/np.linalg.norm(direct)),
           analytic_mixed_0_6=float(contrast(.5*(polar(0.)+polar(6.)))),
           analytic_arithmetic_0_6=3.,max_coordinate=UPPER,
           note="Analytic and synthetic checks only. No fit or measurement files.")
    assert q["roundtrip_abs"]<1e-13 and q["residual_identity_relative"]<1e-13
    assert q["fixed_fp32_vs_explicit_float64_relative"]<2e-6
    print(json.dumps(q,indent=2))
    out.write_text(json.dumps(q,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).with_name("map_check.json"))
    main(p.parse_args().out)
