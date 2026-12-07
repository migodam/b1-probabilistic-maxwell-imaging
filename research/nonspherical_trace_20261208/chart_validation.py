"""Public non-spherical tests for the continuous multi-interface chart."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from chart_front import (ChartConfig, K, bounds, embed, layout, mode_ids, predict,
                         polar_modes, port_map, real_harmonics, seed, surfaces_at)
from vector_data import POSITIONS, SIGMA
import vector_reference as independent


HERE = Path(__file__).resolve().parent
CENTER = np.array([.019,-.028,.016])
OUTER = np.array([.049,-.046,.032,-.021,.017,.024,.018,.014])
RAD = .165
B0 = 1.59
WX = np.array([.24,-.18,.12,.25,-.19])
FRAC = (.32,.95)
EPSILON = (8.6+.26j,1.12+.018j)


def external_geometry(spec,u):
    """Explicit real Cartesian polynomials, with an independent tangent frame."""
    x,y,z = u.T
    zero = np.zeros_like(x)
    values = np.array([x*x-y*y,3*z*z-1,2*x*y,2*x*z,2*y*z,x**4+y**4+z**4-.6,
                       x*(5*z*z-1),4*x*y*z]).T
    grads = np.asarray(((2*x,-2*y,zero),(zero,zero,6*z),(2*y,2*x,zero),(2*z,zero,2*x),
                        (zero,2*z,2*y),(4*x**3,4*y**3,4*z**3),
                        (5*z*z-1,zero,10*x*z),(4*y*z,4*x*z,4*x*y))).transpose(2,1,0)
    outer = RAD*np.exp(values@OUTER)
    grad = grads@OUTER
    if spec["layer"] == 1:
        theta = B0 + np.column_stack((u,x*x-y*y,2*x*z))@WX
        delta = expit(theta)
        first,last = FRAC
        factor = first+(last-first)*delta
        extra = WX[:3]+WX[3]*np.column_stack((2*x,-2*y,zero))+WX[4]*np.column_stack((2*z,zero,2*x))
        grad = grad+((last-first)*delta*(1-delta)/factor)[:,None]*extra
        outer = outer*factor
    tangent = independent.frame(u)
    slope = np.einsum("qtd,qd->qt",tangent,grad)
    return outer,tangent+slope[:,:,None]*u[:,None,:]


def public_x(cfg):
    """Convert the public shape expressions into normalized real modes."""
    re = independent.directions(192,.38)
    radius,_ = external_geometry({"layer":0},re)
    xy,_ = real_harmonics(re,mode_ids(cfg))
    x = seed(cfg,[*CENTER,RAD,EPSILON[0].real,EPSILON[0].imag],cavity=(EPSILON[1].real,EPSILON[1].imag))
    lay = layout(cfg)
    x[lay.outer] = np.linalg.lstsq(xy,np.log(radius/RAD),rcond=None)[0]
    if cfg.shell:
        x[lay.wall0] = B0
        f = external_geometry({"layer":1},re)[0]/radius
        f = (f-FRAC[0])/(FRAC[1]-FRAC[0])
        eta = np.log(f/(1-f)) - B0
        qi,_ = real_harmonics(re,mode_ids(cfg,"inner"))
        x[lay.inner] = np.linalg.lstsq(qi,eta,rcond=None)[0]
    return x


def rms(y):
    return float(np.sqrt(np.mean(abs(y)**2)))


def geometry_error(x,cfg):
    rays = independent.directions(271,.13)
    r,_,_ = surfaces_at(x,cfg,rays)
    return max(float(np.max(abs(s.r-external_geometry({"layer":i},rays)[0])))
               for i,s in enumerate(r))


def check_gradient(x,cfg,dirs,ratio):
    z,jac,counts = predict(x,ratio,dirs,cfg)
    rng = np.random.default_rng(468261)
    v = rng.normal(size=len(x))
    v = v/np.linalg.norm(v)
    v[:3] *= .07
    v[3] *= .45
    reference = jac@v
    errors = []
    for h in (3e-4,1e-4,3e-5,1e-5,3e-6):
        up = predict(x+h*v,ratio,dirs,cfg,False)[0]
        dn = predict(x-h*v,ratio,dirs,cfg,False)[0]
        numerical = (up-dn)/(2*h)
        error = float(np.linalg.norm(reference-numerical)/np.linalg.norm(reference))
        errors.append(dict(step=h,error=error))
    return z,counts,errors


def independent_wave(cfg,dirs,ratio,poles):
    old = independent.geometry
    independent.geometry = external_geometry
    modes,pol=polar_modes(dirs)
    start = perf_counter()
    try:
        z,info = independent.mfs_response([{"layer":i} for i in range(2 if cfg.shell else 1)],
                             EPSILON if cfg.shell else EPSILON[:1],CENTER,K*ratio,modes,pol,
                             -modes,pol,poles=poles,pattern=0)
    finally:
        independent.geometry = old
    info.update(poles=poles,seconds=perf_counter()-start)
    return port_map(z)[np.triu_indices(len(modes))],info


def run(out,external=False):
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    spectra = {}
    lo=ChartConfig(outer_degree=4)
    wall=replace(lo,shell=True,thickness_degree=2)
    for name,cfg in (("nonaxisymmetric_solid",lo),("nonproportional_shell",wall),
                     ("radial_wall",replace(wall,wall="radial"))):
        x = public_x(cfg)
        raise_chart = replace(cfg,outer_degree=6,thickness_degree=3 if cfg.shell else 0)
        xx=embed(x,cfg,raise_chart)
        if name=="radial_wall":
            # Radial offsets are a different representation with the same positivity proof.
            geo = None
        else:
            geo = geometry_error(x,cfg)
        rec=dict(id=name,chart_size=len(x),expanded_size=len(xx),public_state=x.tolist(),reference_geometry=geo)
        rays=independent.directions(1601,.63)
        surfaces,_,_=surfaces_at(x,cfg,rays)
        rec["nested_radius"]=(float(np.min(surfaces[0].r-surfaces[1].r)) if cfg.shell else None)
        ratio=1.13
        f,counts,diff=check_gradient(x,cfg,POSITIONS,ratio)
        rec["state"]=counts
        rec["derivative"]=diff
        spectra[name+"_trace5"] = f
        row_at = []
        qw=None
        for l,q in ((5,23),(7,20),(9,25)):
            c=replace(raise_chart,trace_degree=l,rule=q)
            value,_,ledger = predict(xx,ratio,POSITIONS,c,False)
            row_at.append(dict(degree=l,rule=q,compared_to_trace5_sigma=rms(value-f)/SIGMA,
                               successive_sigma=None if qw is None else rms(value-qw)/SIGMA,
                               **ledger))
            spectra[f"{name}_trace{l}_q{q}"] = value
            qw=value
        rec["order_check"]=row_at
        rec["zero_extension_sigma"]=rms(predict(xx,ratio,POSITIONS,raise_chart,False)[0]-f)/SIGMA
        if name=="radial_wall":
            # Exercise every outer degree up to 6 and wall up to 3 without reading labels.
            xx[mode_ids(raise_chart).index((6,1))+layout(raise_chart).outer.start]=.026
            xx[mode_ids(raise_chart,"inner").index((3,-1))+layout(raise_chart).inner.start]=.13
            full=replace(raise_chart,trace_degree=6)
            f6,core,c6=check_gradient(xx,full,POSITIONS,ratio)
            rec["l6_derivative"]=c6
            rec["l6_state"]=core
            spectra[name+"_l6_test"] = f6
        rows.append(rec)
        print(name,"core",counts["state_residual"],"geo",geo,
              "min rel derivative",min(a["error"] for a in diff),row_at,flush=True)
        np.savez_compressed(out/"waves.npz",**spectra)
        (out/"validation.json").write_text(json.dumps(rows,indent=2)+"\n")
    if external:
        for rec,cfg in zip(rows,(lo,wall)):
            name=rec["id"]
            top=spectra[name+"_trace9_q25"]
            before=None
            reference=[]
            for poles in (72,108,144):
                external,diagnostic=independent_wave(cfg,POSITIONS,1.13,poles)
                diagnostic.update(trace9_sigma=rms(external-top)/SIGMA,
                                  successive_sigma=None if before is None else rms(external-before)/SIGMA)
                reference.append(diagnostic)
                spectra[f"{name}_mfs_{poles}"] = external
                before=external
                rec["independent"]=reference
                np.savez_compressed(out/"waves.npz",**spectra)
                (out/"validation.json").write_text(json.dumps(rows,indent=2)+"\n")
                print(name,"MFS",diagnostic,flush=True)
                if diagnostic["successive_sigma"] is not None and diagnostic["successive_sigma"] <= .05:
                    break


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mfs",action="store_true")
    p.add_argument("--out",type=Path,default=HERE.parents[1]/".artifacts/nonspherical_trace_20261208/chart_validation")
    a=p.parse_args()
    run(a.out,a.mfs)
