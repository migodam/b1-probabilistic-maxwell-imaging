"""Choose an acquisition by the part of the wall-thickness response that survives nuisance fitting."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd, svdvals
from scipy.special import expit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / '.artifacts/nonspherical_trace_20261208'
sys.path.insert(0, str(HERE.parent/'maxwell_interface_rank_20261208'))
from vector_data import K, POSITIONS, SIGMA, port_map, polar_modes
from trace_maxwell import trace_grid
from vector_reference import geometry

GROUPS = {'base': (1., POSITIONS), 'repeat': (1., POSITIONS), 'lo': (.82, POSITIONS),
          'hi': (1.30, POSITIONS),
          'ob1': (1., np.array([[.49,.51,.71],[-.66,.55,.51],[.63,.08,-.77],[-.32,-.87,-.37]])),
          'ob2': (1.30, np.array([[.24,-.69,.68],[.82,.56,-.10],[-.81,.34,-.48],[.07,.83,.55]]))}
COMMON = ('base', 'lo')
EXTENSIONS = ('repeat', 'hi', 'ob1', 'ob2')


def real_rows(matrix):
    return np.concatenate((matrix.real, matrix.imag), axis=0) * np.sqrt(2.) / SIGMA


def residualize(matrix, nuisance):
    if not nuisance.shape[1]:
        return matrix
    u, s, _ = svd(nuisance, full_matrices=False, check_finite=False)
    u = u[:, s > max(s[0] * 1.e-11, 1.e-13)]
    return matrix-u @ (u.T @ matrix)


def fresnel(ratio, incidence, thickness, eps, polarization):
    """Slab reflection at a vacuum reference plane and e**(-i*w*t)."""
    theta = np.radians(incidence)
    cosine = np.cos(theta)
    eta = np.sqrt(eps - np.sin(theta)**2)
    y0, y1 = ((cosine, eta) if polarization=='TE' else (1./cosine, eps/eta))
    phase = K*ratio*eta*thickness
    a, b = np.cos(phase), 1j*np.sin(phase)
    yin = (y0*a-y1*b)/(a-y0*b/y1)
    return (y0-yin)/(y0+yin)


def planar_certificate():
    incidence = 57.
    theta = np.radians(incidence)
    c2 = np.cos(theta)**2
    e = 8.1+.24j
    second = 1+(e-1)/1.5
    rows = []
    for width in .018 * 0.5**np.arange(7):
        z = []
        for t,d in ((width,e),(1.5*width,second)):
            te = fresnel(1.,incidence,t,d,'TE')
            tm = fresnel(1.,incidence,t,d,'TM')
            normal = -2*np.cos(theta)*(tm-c2*te)/(1j*K*np.sin(theta)**2)
            z.append((te,normal))
        rows.append(dict(thickness=float(width), te_pair=float(abs(z[0][0]-z[1][0])),
                         normal_pair=float(abs(z[0][1]-z[1][1])),
                         relative_normal_error=float(abs(z[0][1]/(width*(1-1/e))-1))))
    slopes = np.log2(np.array([v['te_pair'] for v in rows[:-1]])/np.array([v['te_pair'] for v in rows[1:]]))
    normals = np.log2(np.array([v['normal_pair'] for v in rows[:-1]])/np.array([v['normal_pair'] for v in rows[1:]]))
    return dict(incidence_deg=incidence, rows=rows, TE_difference_order=slopes.tolist(), normal_difference_order=normals.tolist())


def sheet_matrices(spec, centre, ratio, directions):
    """Exact first thin-layer limit in empty space on a nonspherical frozen interface."""
    grid=trace_grid(7,23)
    u=grid.basis.direction
    radius,t=geometry(spec,u)
    cart=centre[None]+radius[:,None]*u
    normal=np.cross(t[:,0],t[:,1])
    length=np.linalg.norm(normal,axis=1)
    normal/=length[:,None]
    weights=grid.weight*radius**2*length
    tx,pol=polar_modes(directions)
    wave=K*ratio
    phase=np.exp(1j*wave*cart @ tx.T)
    normal_phase=phase*(normal @ pol.T)
    area=phase.T @ (phase*weights[:,None])
    normal_part=normal_phase.T @ (normal_phase*weights[:,None])
    tangent_part=(pol @ pol.T)*area-normal_part
    d=np.stack((tangent_part,normal_part),axis=-1)*wave**2/(4*np.pi)
    _, raw=port_map(np.zeros_like(tangent_part),d)
    return raw[np.triu_indices(len(tx))]


def design_anchors():
    from chart_front import ChartConfig, layout, seed
    cfg=ChartConfig(outer_degree=3,thickness_degree=2,shell=True,trace_degree=5)
    lay=layout(cfg)
    centre_eps=([.015,-.019,.032,.149,7.1,.23],[-.038,.021,.011,.174,9.2,.31])
    modes=([.19,-.05,.08,.13,-.14],[-.12,.148,.09,-.21,.07])
    physical=[]
    for six,a,eta in zip(centre_eps,modes,(.77,.83)):
        x=seed(cfg,np.asarray(six))
        x[lay.outer.start:lay.outer.start+len(a)]=a
        x[lay.wall0]=np.log((eta-.32)/(.95-eta))
        physical.append(x)
    return cfg, physical


def select(out):
    from chart_front import layout, predict

    cfg, physical=design_anchors()
    lay=layout(cfg)
    values={k:[] for k in EXTENSIONS}
    for x in physical:
        wall=lay.wall0
        w=expit(x[wall])
        signed_log_thickness_scale=(1-(.32+.63*w))/(.63*w*(1-w))
        fixed={g:real_rows(predict(x,*GROUPS[g],cfg,jac=True)[1]) for g in set(COMMON)|set(EXTENSIONS)}
        nuisance=np.array([i for i in range(len(x)) if i!=wall])
        geometry_col=np.array([i for i in range(len(x)) if i not in (wall,4,5)])
        for g in EXTENSIONS:
            A=np.vstack([fixed[k] for k in COMMON+(g,)])
            q=residualize(A[:,wall:wall+1],A[:,nuisance])
            T=residualize(A[:,[4,5,wall]],A[:,geometry_col])
            physical_units=np.array([1.,.1,.1*signed_log_thickness_scale])
            singular=svdvals(T*physical_units)
            covariance=np.linalg.inv(T.T @ T)
            cov=covariance[0,2]/np.sqrt(covariance[0,0]*covariance[2,2])
            values[g].append(dict(wall_profile_sigma=float(np.linalg.norm(q)*physical_units[-1]),
                                  shape_projected_singular=singular.tolist(),
                                  eps_wall_correlation=float(cov), rows=len(A),scale_p=physical_units.tolist()))
    score={g:min(row['wall_profile_sigma'] for row in records) for g,records in values.items()}
    picked=max(('hi','ob2'),key=score.__getitem__)
    ox=[]
    spec=dict(form='star',r=.164,modes=[.12,-.16,.08,.11,.03,.02])
    eps=7.6+.23j
    for g in EXTENSIONS:
        raw=sheet_matrices(spec,np.array([.024,-.021,.017]),*GROUPS[g])
        a, b=raw.T
        switch=eps-1
        de=a+b/eps**2
        t_derivative=((switch/eps)**2*b)[:,None]
        projector=residualize(real_rows(t_derivative),real_rows(np.column_stack((de,1j*de))))
        ox.append(dict(group=g, normalized_thickness_rms=float(np.linalg.norm(projector)/np.sqrt(len(raw))),
                       shape_independent_condition=float(np.linalg.cond(real_rows(raw)))))
    result=dict(selected=picked, scope='fixed base and lower-frequency blocks, choose between same-frequency high blocks; profile all shape, nonuniform walls and weak cavity; scale by 0.1 differential log wall thickness',
                common=COMMON, controls=EXTENSIONS, scores=score, cases=values, planar=planar_certificate(),sheet_proxy=ox,
                choices={'normal_profiled':picked,'same_aperture_high':'hi','equal_scan_repeat':'repeat'},
                tx_total=24, sigma=SIGMA)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'score':score,'selected':picked,'planar':result['planar']['normal_difference_order'][-1]}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT/'design.json')
    args=parser.parse_args()
    select(args.out)
