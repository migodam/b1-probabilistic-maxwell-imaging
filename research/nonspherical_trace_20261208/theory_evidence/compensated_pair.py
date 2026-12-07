"""Read only the old published shell geometry and solve new paired thickness controls."""

import json

import numpy as np
import thin_layer as t
from vector_reference import directions, geometry


def normal_distance():
    """Ray intersection with the actual outer surface, in the inner normal direction."""
    p=t.control_geometry(2)
    o,i=p['surfaces']
    d=directions(8192,.351)
    ro,_=geometry(o,d)
    ri,frame=geometry(i,d)
    n=np.cross(frame[:,0],frame[:,1])
    n/=np.linalg.norm(n,axis=1)[:,None]
    projected=(ro-ri)*np.sum(n*d,axis=1)
    lo=np.zeros_like(ri)
    hi=np.full_like(ri,.12)
    def value(s):
        pts=ri[:,None]*d+s[:,None]*n
        r=np.linalg.norm(pts,axis=1)
        return r-geometry(o,pts/r[:,None])[0]
    if np.any(value(lo)>=0) or np.any(value(hi)<=0):
        raise ArithmeticError("The original outward radial root is not bracketed.")
    for _ in range(44):
        z=(lo+hi)/2
        inward=value(z)<0
        lo=np.where(inward,z,lo)
        hi=np.where(inward,hi,z)
    ray=.5*(lo+hi)
    return dict(directions=len(d),projected_range=[float(projected.min()),float(projected.max())],
                normal_ray_range=[float(ray.min()),float(ray.max())],
                max_difference=float(np.max(abs(projected-ray))),
                max_root_abs=float(np.max(abs(value(ray)))))


def sheets():
    p=t.control_geometry(2)
    eps,core=[complex(*x) for x in p['epsilon']]
    eps2=1+(eps-1)/2
    centre=np.array(p['centre'])
    tx,pol=t.polar_modes(t.POSITIONS)
    grid=t.trace_grid(8)
    _,inner,gap,_=t.warped_interfaces(grid,p,0.)
    host=t.Transmission([inner],[core],grid,t.K,centre,tx,pol,-tx,pol)
    vn=t.templates(host,inner,gap)[...,1]
    ix=np.triu_indices(len(tx))
    rows=[]
    for h in (1/32,1/16,1/8,1/4,1/2,1.):
        exact=[]
        for scale,material in ((h,eps),(2*h,eps2)):
            outer,inside,_,_=t.warped_interfaces(grid,p,scale)
            model=t.Transmission([outer,inside],[material,core],grid,t.K,centre,tx,pol,-tx,pol)
            exact.append(t.port_map(model.response))
        difference=(exact[0]-exact[1])[ix]
        predicted=(h*((1-1/eps)-2*(1-1/eps2))*vn)[ix]
        overlap=float(np.vdot(predicted,difference).real/(np.linalg.norm(predicted)*np.linalg.norm(difference)))
        rows.append(dict(h=h,exact_pair_rms_sigma=t.rms(difference)/t.SIGMA,
                         normal_predicted_rms_sigma=t.rms(predicted)/t.SIGMA,
                         normal_relative_error=float(np.linalg.norm(difference-predicted)/np.linalg.norm(difference)),
                         normal_cosine=overlap))
    return rows


def singular_contrast():
    beta=.15
    expected=1j*t.K*beta/(2-1j*t.K*beta)
    born=1j*t.K*beta/2
    data=[]
    for h in (.01,.002,.0004,.00008,.000016):
        w=t.exact_film(1+beta/h,h,0.,'TE')
        data.append(dict(h=h,internal_phase=float(t.K*h*np.sqrt(1+beta/h)),
                         distance_to_exact_limit=float(abs(w-expected)),distance_to_linear_limit=float(abs(w-born))))
    return dict(beta=beta,analytic_limiting_linear_error=float(abs(expected-born)),rows=data)


if __name__=='__main__':
    result=dict(old_compensated=sheets(),singular_contrast=singular_contrast(),
                finite_normal_distance=normal_distance())
    (t.HERE/'compensated_pair.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
