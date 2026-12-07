"""Freeze independent synthetic vector Port-Maxwell blocks and their OED design."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import svd, svdvals

from cut_trace import cut_surface
from trace_gate import K, PORT_SCALE, POSITIONS, SIGMA, ZB, mie_far, polar_modes
from trace_maxwell import Transmission, trace_grid
from vector_reference import geometry, graded_response, mfs_response


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / '.artifacts/maxwell_interface_rank_20261208'
BASE = 1.
THIRD = 1.13
DESIGN_POS = np.array([[.51,.71,.49],[-.61,.24,-.75]])
HOLD_POS = np.array([[.73,-.31,.61],[-.36,.80,-.49]])
EXTRA = dict(lower=(.86,POSITIONS),upper=(1.30,POSITIONS),
             oblique=(1.,np.array([[.47,.49,.73],[-.65,.55,.52],[.62,.04,-.78],[-.35,-.88,-.31]])))
IDENTITIES = tuple(f'ifrank26_vec_blind_{i+1:02d}_loaded_w3' for i in range(4))


def reference_impedance(m):
    return ZB if m==8 else (np.diag(np.linspace(1.05,1.35,m)+1j*np.linspace(.16,.25,m))+
                             .015*(np.ones((m,m))-np.eye(m)))


def port_map(response, derivative=None):
    p = len(response)
    reciprocal = .5*(response+response.T)
    right = np.linalg.inv(reference_impedance(p)+PORT_SCALE*reciprocal+np.eye(p))
    w = np.eye(p)-2*right
    if derivative is None:
        return w
    dr = .5*(derivative+derivative.swapaxes(0,1))
    dw = 2*PORT_SCALE*np.einsum('ab,bcp,cd->adp',right,dr,right,optimize=True)
    return w,dw


def realpack(y, matrix=False):
    i,j = np.triu_indices(y.shape[0])
    vec = y[i,j] if matrix else y
    return np.concatenate((vec.real,vec.imag),axis=0)


def jac_design(x,ratio,dirs):
    grid = trace_grid(5)
    mode,pol = polar_modes(dirs)
    s,dr,ds,_ = cut_surface(grid,x[:3],x[3],x[6:])
    p = len(x)
    transform = np.eye(p)[np.r_[:4,6:p]]
    centre = np.eye(p)[:3]
    deps = (np.eye(p)[4]+1j*np.eye(p)[5])[None]
    system = Transmission([s],[x[4]+1j*x[5]],grid,K*ratio,x[:3],mode,pol,-mode,pol)
    jac = system.jacobian([(dr @ transform,ds @ transform)],deps,centre)
    _,dj = port_map(system.response,jac)
    return realpack(dj,True)/SIGMA


def select_design():
    anchors = (np.array([.015,-.024,.006,.151,8.2,.23]),
               np.array([-.038,.026,.016,.158,7.1,.20,.044,-.027,.02,.015,.02,.03]))
    candidate = dict(repeat=(1.,POSITIONS),**EXTRA)
    rows = {name:[] for name in candidate}
    for x in anchors:
        A = jac_design(x,BASE,POSITIONS)
        goals = [jac_design(x,f,DESIGN_POS) for f in (BASE,THIRD)]
        for name,(f,g) in candidate.items():
            B = A if name == 'repeat' else jac_design(x,f,g)
            _,s,vh = svd(np.r_[A,B],full_matrices=False,check_finite=False)
            gamma = [float(svdvals((h @ vh.T)/s)[0]) for h in goals]
            rows[name].append(dict(size=len(x),gamma=gamma,min_s_over_max_s=float(s[-1]/s[0])))
    worst = {name:max(max(a['gamma']) for a in record) for name,record in rows.items()}
    choice = min(EXTRA,key=worst.__getitem__)
    output = dict(selected=choice, worst=worst, cases=rows, group_complex_channels=10,
                  added_tx_scans=8, calibration='fixed ideal waves at all configurations',
                  certificate_pass=worst[choice] <= 2 and worst[choice] < worst['repeat'])
    (OUT/'vector_design.json').write_text(json.dumps(output,indent=2)+'\n')
    print(output,flush=True)


def control_geometry(i):
    """Per-object sampling is confined to generation and independent scoring."""
    rng = np.random.default_rng(np.random.SeedSequence([42061208,1731,i]))
    c = rng.uniform(-.055,.055,3)
    if i == 0:
        r = float(rng.uniform(.147,.178))
        return dict(centre=c.tolist(),kind='ball', surfaces=[dict(form='star',r=r)],
                    epsilon=[[float(rng.uniform(8.8,11.)),.23]])
    if i == 1:
        return dict(centre=c.tolist(),kind='body',surfaces=[dict(form='rounded',r=.145,
                    angle=float(rng.uniform(-.5,.5)),aspect=[1.01,.91,.84],power=4)],
                    epsilon=[[7.9,.24]])
    if i == 2:
        return dict(centre=c.tolist(),kind='body',surfaces=[dict(form='star',r=.166,
                    modes=[.054,-.052,.044,-.025,0.,.043,.02]),dict(form='star',r=.134,
                    modes=[.043,-.037,.038,-.027,.017,.026,-.008,.012])],
                    epsilon=[[7.5,.29],[1.18,.02]])
    return dict(centre=c.tolist(),kind='graded',surfaces=[dict(form='star',r=.203),dict(form='star',r=.123)],
                epsilon=[[1.38,.014],[9.56,.25]])


def packet_groups(design):
    f_new,pos_new = EXTRA[design['selected']]
    return {'base':(BASE,POSITIONS),'new':(f_new,pos_new),
            'port':(BASE,HOLD_POS),'freq':(THIRD,HOLD_POS)}


def simulate(phantom,f,mode,pol,accuracy):
    c = np.asarray(phantom['centre'])
    surfaces = phantom['surfaces']
    eps = [complex(*a) for a in phantom['epsilon']]
    if phantom['kind']=='ball':
        wave = mie_far(surfaces[0]['r']*f,eps[0],c*f,mode,pol,-mode,pol,order=18+4*accuracy)/f
        return wave,dict(engine='independent Mie',order=18+4*accuracy)
    if phantom['kind']=='graded':
        wave = graded_response(surfaces[1]['r'],surfaces[0]['r'],eps[1],eps[0],c,K*f,mode,pol,
                               -mode,pol,degree=10+2*accuracy,tol=1.e-9/(10**accuracy))
        return wave,dict(engine='independent radial propagation',order=10+2*accuracy)
    poles = (110,154,197)[accuracy]
    wave,status=mfs_response(surfaces,eps,c,K*f,mode,pol,-mode,pol,poles=poles,pattern=0)
    return wave,dict(engine='independent Cartesian electric and magnetic dipoles',poles=poles,**status)


def responses(phantom,groups):
    data, metadata = {}, {}
    for f in sorted({v[0] for v in groups.values()}):
        names=[key for key,v in groups.items() if v[0]==f]
        all_modes,all_pols=[],[]
        for name in names:
            d,p=polar_modes(groups[name][1])
            all_modes.extend(d)
            all_pols.extend(p)
        mode,pol=np.asarray(all_modes),np.asarray(all_pols)
        approx=[]
        ledger=[]
        for accuracy in range(3):
            start=perf_counter()
            z,diag=simulate(phantom,f,mode,pol,accuracy)
            raw={}
            offset=0
            for name in names:
                m=2*len(groups[name][1])
                raw[name]=port_map(z[offset:offset+m,offset:offset+m])
                offset+=m
            approx.append(raw)
            step=dict(accuracy=accuracy,seconds=perf_counter()-start,**diag)
            if accuracy:
                step['delta_sigma']={n:float(np.sqrt(np.mean(abs(raw[n]-approx[-2][n])**2))/SIGMA) for n in names}
            ledger.append(step)
            if accuracy and max(step['delta_sigma'].values())<=.1:
                break
        for name in names:
            data[name]=approx[-1][name]
            metadata[name]=ledger
    return data,metadata


def generate_one(i):
    identity=IDENTITIES[i]
    rng=np.random.default_rng(np.random.SeedSequence([42061208,7473,i]))
    design=json.loads((OUT/'vector_design.json').read_text())
    ph=control_geometry(i)
    groups=packet_groups(design)
    w,meta=responses(ph,groups)
    groups['repeat']=groups['base']
    w['repeat']=w['base'].copy()
    data={}
    for name,y in w.items():
        idx=np.triu_indices(len(y))
        noise=SIGMA/np.sqrt(2)*(rng.normal(size=len(idx[0]))+1j*rng.normal(size=len(idx[0])))
        data[name+'_obs']=y[idx]+noise
        data[name+'_clean']=y[idx]
        data[name+'_noise']=noise
        data[name+'_ratio']=groups[name][0]
        data[name+'_directions']=groups[name][1]
    for name,d in [('legal',None),('sealed',None)]:
        (OUT/f'vector_{name}').mkdir(parents=True,exist_ok=True)
    legal={k:v for k,v in data.items() if k.startswith(('base_','repeat_','new_'))
           and k.endswith(('_obs','_ratio','_directions'))}
    np.savez_compressed(OUT/'vector_legal'/f'{identity}.npz',**legal,sigma=SIGMA)
    np.savez_compressed(OUT/'vector_sealed'/f'{identity}.npz',**data,
                        reference_info=json.dumps(meta),truth=json.dumps(ph),sigma=SIGMA)
    print(identity,{k:[x.get('delta_sigma',{}) for x in v] for k,v in meta.items()},flush=True)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['design','generate'])
    cli.add_argument('--jobs',type=int,default=2)
    cli.add_argument('--one',type=int)
    args=cli.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.mode=='design':
        select_design()
    elif args.one is not None:
        generate_one(args.one)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as workers:
            list(workers.map(generate_one, range(len(IDENTITIES))))
