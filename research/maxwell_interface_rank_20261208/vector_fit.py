"""Blind 3-D two-by-two inversion and a pixel DBIM-TV control.

Read legal packets only. Freeze endpoint parameters before independent scoring.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import OptimizeResult, least_squares, minimize

from cut_trace import angular_modes, cut_surface
from trace_maxwell import Transmission, trace_grid
from vector_data import IDENTITIES, K, OUT, SIGMA, mie_far, polar_modes, port_map, realpack
from operators import Kernel3, Maxwell


GRID = 24
SIDE = .8
STEP = SIDE / GRID
ARMS = (('voxel','repeat'),('voxel','new'),('trace','repeat'),('trace','new'),('tv','new'))
AXES = (np.arange(GRID)+.5-GRID/2)*STEP
POINTS = np.stack(np.meshgrid(AXES,AXES,AXES,indexing='ij'),axis=-1).reshape(-1,3)
CUBATURE = np.stack(np.meshgrid(*([np.array([-1.,1.])*STEP/(2*np.sqrt(3))]*3),indexing='ij'),axis=-1).reshape(-1,3)
LO = np.r_[[-.102]*3,.099,1.04,.001,[-.22]*6,.46,1.01,.001]
HI = np.r_[[.102]*3,.233,13.,.84,[.22]*6,.90,13.,.84]


class TimeBudget(Exception):
    pass


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def scalar_wave(directions):
    mode,pol = polar_modes(directions)
    return mode,pol,np.triu_indices(len(mode))


def interfaces(x):
    definitions = [(x[3],x[4]+1j*x[5])]
    if len(x)>12:
        definitions.append((x[3]*x[12],x[13]+1j*x[14]))
    return definitions


def interface_derivatives(x):
    eye = np.eye(len(x))
    for j in range(len(interfaces(x))):
        dr = eye[3] if j==0 else x[12]*eye[3]+x[3]*eye[12]
        de = eye[4]+1j*eye[5] if j==0 else eye[13]+1j*eye[14]
        g = np.vstack((eye[:3], dr, eye[6:12]))
        yield g,de


def volumes(x, p, scale, derivatives=False):
    u = p-x[:3]
    r = np.linalg.norm(u,axis=1)
    u /= np.maximum(r[:,None],1e-12)
    modes,grad = angular_modes(u,6)
    t = grad @ x[6:12]
    t -= u*np.sum(t*u,axis=1)[:,None]
    shape=np.exp(modes @ x[6:12])
    chart=interfaces(x)
    layers,ls = [],[]
    for (radius,_),(param,_) in zip(chart,interface_derivatives(x)):
        local_r=radius*shape
        density=(local_r-r)/scale
        v=np.clip(density,-1,1)
        layers.append(.5+.75*v-.25*v**3)
        if derivatives:
            drdc=u-local_r[:,None]*t/np.maximum(r[:,None],1e-12)
            dq=np.column_stack((drdc,shape,local_r[:,None]*modes)) @ param
            ls.append((.75/scale*(1-v*v))[:,None]*dq)
    coefficient, dc = 0., 0.
    previous=1.+0j
    dprevious=np.zeros(len(x),complex)
    for j,((_,epsilon),(_,de)) in enumerate(zip(chart,interface_derivatives(x))):
        coefficient=coefficient+(epsilon-previous)*layers[j]
        if derivatives:
            dc=dc+(epsilon-previous)*ls[j]+layers[j][:,None]*(de-dprevious)
        previous,dprevious=epsilon,de
    return (coefficient,dc) if derivatives else coefficient


@lru_cache(maxsize=24)
def kernel(n, ratio):
    return Kernel3(n,n*STEP,K*ratio)


def active_crop(chi):
    support=np.column_stack(np.where(abs(chi.reshape((GRID,)*3))>1e-14))
    if not len(support):
        return (slice(0,2),)*3,2
    lower=support.min(axis=0)
    upper=support.max(axis=0)+1
    n=int(max(upper-lower))
    start=np.minimum(lower,GRID-n)
    return tuple(slice(int(j),int(j+n)) for j in start),n


def voxel_response(chi, f, mode, pol, derivative=None, sens_pixels=False, direct=False):
    crop,n=active_crop(np.linalg.norm(POINTS,axis=1)<.296 if sens_pixels else chi)
    shape=(GRID,)*3
    em=kernel(n,float(f))
    pts=POINTS.reshape(shape+(3,))[crop].reshape(-1,3)
    local=chi.reshape(shape)[crop].ravel()
    factor=np.prod(np.sinc(em.k*STEP*mode/(2*np.pi)),axis=1)**.5
    force=(np.exp(1j*em.k*(pts @ mode.T))[:,None,:]*pol.T*factor).reshape(len(pts)*3,-1)
    scalar=em.k**2*STEP**3/(4*np.pi)
    if direct:
        from voxel_direct import state
        response,e,counts=state(em,pts,local,force,max_active=1460,mixed=True)
    else:
        solver=Maxwell(em,force,scalar*force.T)
        response,e,defect=solver.state(local,tol=3e-8)
        counts=dict(solver.count)
        counts.update(state_unknowns=len(force),state_residual=defect)
    dj=None
    if derivative is not None or sens_pixels:
        field=e.reshape(-1,3,len(mode))
        partial=scalar*np.einsum('vir,vis->rsv',field,field,optimize=True)
        if sens_pixels:
            dj=np.zeros(response.shape+shape,dtype=complex)
            dj[(slice(None),slice(None),*crop)] = partial.reshape(response.shape+(n,)*3)
            dj=dj.reshape(response.shape+(-1,))
        else:
            dd=derivative.reshape(shape+(derivative.shape[1],))[crop].reshape(n**3,-1)
            dj=np.einsum('rsi,ip->rsp',partial,dd,optimize=True)
    return response,dj,counts


def voxel_parametric(x,f,mode,pol,derivative,direct=False):
    nodes=(POINTS[:,None]+CUBATURE).reshape(-1,3)
    if derivative:
        chi,dchi=volumes(x,nodes,.43*STEP,True)
        grad=dchi.reshape(GRID**3,len(CUBATURE),len(x)).mean(axis=1)
    else:
        chi=volumes(x,nodes,.43*STEP,False)
        grad=None
    return voxel_response(chi.reshape(-1,len(CUBATURE)).mean(axis=1),f,mode,pol,grad,direct=direct)


def trace_parametric(x,f,mode,pol,derivative,degree=5):
    grid=trace_grid(degree)
    geometry,changes,eps,de=[],[],[],[]
    for (radius,epsilon),(transform,d_e) in zip(interfaces(x),interface_derivatives(x)):
        s,dr,ds,_=cut_surface(grid,x[:3],radius,x[6:12],GRID,SIDE)
        geometry.append(s)
        eps.append(epsilon)
        de.append(d_e)
        if derivative:
            changes.append((dr @ transform,ds @ transform))
    model=Transmission(geometry,eps,grid,K*f,x[:3],mode,pol,-mode,pol)
    dj=model.jacobian(changes,np.asarray(de),np.eye(len(x))[:3]) if derivative else None
    return model.response,dj,dict(trace_rhs=len(mode),trace_tangent_rhs=len(mode)*len(x) if derivative else 0,
                                  state_unknowns=len(model.system),state_residual=float(model.residual()))


def residual_group(packet,key):
    mode,pol,idx=scalar_wave(packet[key+'_directions'])
    return float(packet[key+'_ratio']),mode,pol,idx,packet[key+'_obs']


def sphere_seed(packet):
    _, mode,pol,idx,y=residual_group(packet,'base')

    def res(v):
        z=mie_far(v[3],v[4]+1j*v[5],v[:3],mode,pol,-mode,pol,order=12)
        return realpack((port_map(z)[idx]-y)/SIGMA)

    guesses=[np.array([0.,0.,0.,r,e,.23]) for r in (.122,.149,.177,.208)
             for e in (2.9,5.8,8.7,11.6)]
    values=[np.linalg.norm(res(g)) for g in guesses]
    chosen=sorted(range(len(values)),key=values.__getitem__)[:5]
    sol=[least_squares(res,guesses[j],bounds=(LO[:6],HI[:6]),max_nfev=36,x_scale='jac') for j in chosen]
    return min(sol,key=lambda item:item.cost).x, sum(item.nfev for item in sol)+len(guesses)


class Fit:
    def __init__(self, bench, groups, deadline, direct):
        self.engine=trace_parametric if bench=='trace' else lambda *args:voxel_parametric(*args,direct=direct)
        self.groups=groups
        self.deadline=deadline
        self.x_prev=None
        self.state=None
        self.counts={}
        self.history=[]
        self.best=None

    def call(self,x):
        if self.x_prev is not None and np.array_equal(x,self.x_prev):
            return self.state
        if self.best is not None and perf_counter() >= self.deadline:
            raise TimeBudget
        rows,drows=[],[]
        cache={}
        for f,mode,pol,idx,y in self.groups:
            key=(f,mode.tobytes())
            if key not in cache:
                response,dj,ledger=self.engine(x,f,mode,pol,True)
                cache[key]=port_map(response,dj)
                for k,v in ledger.items():
                    if k.startswith('state_'):
                        self.counts[k]=max(self.counts.get(k,0),v)
                    else:
                        self.counts[k]=self.counts.get(k,0)+v
            w,dy=cache[key]
            rows.append((w[idx]-y)/SIGMA)
            drows.append(dy[idx]/SIGMA)
        raw=np.concatenate(rows)
        jac=np.concatenate(drows)
        self.history.append(float(np.sqrt(np.mean(abs(raw)**2))))
        # Common chart regularization in physical units, shared by all four arms.
        ridge=np.zeros(len(x))
        ridge[6:12]=.7
        self.x_prev=x.copy()
        self.state=np.r_[realpack(raw),ridge*x],np.vstack((realpack(jac),np.diag(ridge)))
        loss=float(np.linalg.norm(self.state[0]))
        if self.best is None or self.best[0] > loss:
            self.best=(loss,x.copy(),self.history[-1])
        return self.state


def fit_shape(packet,front,end,maxcalls,budget,direct):
    start=perf_counter()
    initial,seed_calls=sphere_seed(packet)
    groups=[residual_group(packet,k) for k in ('base',end)]
    work=Fit(front,groups,start+budget,direct)
    x0=np.r_[initial,np.zeros(6)]

    def optimize(x,cap):
        work.best=None
        start_calls=len(work.history)
        try:
            result=least_squares(lambda v:work.call(v)[0],np.clip(x,LO[:len(x)]+1e-7,HI[:len(x)]-1e-7),
                                 jac=lambda v:work.call(v)[1],bounds=(LO[:len(x)],HI[:len(x)]),x_scale='jac',
                                 max_nfev=cap,ftol=1.e-7,xtol=1.e-7,gtol=1.e-7)
        except TimeBudget:
            result=OptimizeResult(status=-3,nfev=len(work.history)-start_calls)
        return OptimizeResult(x=work.best[1],status=result.status,nfev=result.nfev),work.best[2]

    a,ma=optimize(x0,maxcalls)
    attempts=[dict(chart='solid',fit_sigma=ma,code=int(a.status),nfev=int(a.nfev))]
    choices=[(a,ma)]
    if ma>1.55 and perf_counter()<work.deadline:
        shell=np.r_[a.x,.78,1.18,.03]
        core=np.r_[a.x,.67,max(a.x[4],6.8),a.x[5]]
        shell[3]=min(max(shell[3]+.012,.118),.218)
        core[3]=min(max(core[3]/.75,.159),.225)
        core[4:6]=[1.38,.018]
        for label,seed in [('thin-shell',shell),('strong-core',core)]:
            if perf_counter()>=work.deadline:
                break
            b,mb=optimize(seed,max(16,maxcalls-4))
            choices.append((b,mb))
            attempts.append(dict(chart=label,fit_sigma=mb,code=int(b.status),nfev=int(b.nfev)))
    m=sum(len(row[-1]) for row in groups)
    a,fit=min(choices,key=lambda item:2*m*np.log(max(item[1]**2,.2))+len(item[0].x)*np.log(2*m))
    return dict(parameters=a.x.tolist(),fit_sigma=fit,attempts=attempts,seed_calls=seed_calls,
                cost=work.counts,history=work.history,seconds=perf_counter()-start)


def tv_value_grad(x):
    raw=x.reshape((GRID,)*3)
    g=np.zeros_like(raw)
    value=0.
    for i in range(3):
        delta=np.diff(raw,axis=i)
        q=np.sqrt(.04**2+delta*delta)
        value+=np.sum(q-.04)
        a,b=[slice(None)]*3,[slice(None)]*3
        a[i],b[i]=slice(None,-1),slice(1,None)
        g[tuple(a)]-=delta/q
        g[tuple(b)]+=delta/q
    return float(value),g.ravel()


def fit_tv(packet,budget,direct):
    start=perf_counter()
    guess,seedcalls=sphere_seed(packet)
    v=volumes(np.r_[guess,np.zeros(6)],POINTS,.52*STEP)
    support=np.flatnonzero(np.linalg.norm(POINTS,axis=1)<.296)
    d=len(support)
    counts={}

    def expand(s):
        x=np.zeros(GRID**3,dtype=complex)
        x[support]=s[:d]+1j*s[d:]
        return x

    blocks=[residual_group(packet,key) for key in ('base','new')]
    s=np.r_[v[support].real,v[support].imag]

    def evaluate(x,differentiate):
        result=[]
        tangent=[]
        for f,mode,pol,idx,y in blocks:
            w,dw,receipt=voxel_response(expand(x),f,mode,pol,sens_pixels=differentiate,direct=direct)
            for k,v in receipt.items():
                if k.startswith('state_'):
                    counts[k]=max(counts.get(k,0),v)
                else:
                    counts[k]=counts.get(k,0)+v
            if differentiate:
                raw,dj=port_map(w,dw[:,:,support])
                da=dj[idx]/SIGMA
                tangent.append(realpack(np.c_[da,1j*da]))
            else:
                raw=port_map(w)
            result.append(realpack((raw[idx]-y)/SIGMA))
        return np.concatenate(result),np.vstack(tangent) if tangent else None

    def reg(x):
        model=expand(x)
        a,da=tv_value_grad(model.real)
        b,db=tv_value_grad(model.imag)
        gamma=.024
        return gamma*(a+b),gamma*np.r_[da[support],db[support]]

    bounds=[(0,12.)]*d+[(0.,.84)]*d
    history=[]
    current=perf_counter()
    for _ in range(7):
        res,jac=evaluate(s,True)
        history.append(float(np.linalg.norm(res)/np.sqrt(len(res)/2)))
        if perf_counter()-start>=budget:
            break
        before=.5*np.dot(res,res)+reg(s)[0]

        def inner(x):
            r=res+jac @ (x-s)
            value,g=reg(x)
            return .5*np.dot(r,r)+value,jac.T @ r+g

        trial=minimize(inner,s,bounds=bounds,jac=True,method='L-BFGS-B',options={'maxiter':13})
        change=trial.x-s
        for t in (1.,.5,.25):
            state=s+t*change
            r,_=evaluate(state,False)
            if .5*np.dot(r,r)+reg(state)[0] < before:
                s=state
                res=r
                break
        else:
            break
        if perf_counter()-start>=budget:
            break
    return dict(fit_sigma=float(np.linalg.norm(res)/np.sqrt(len(res)/2)),counts=counts,history=history,
                seed_calls=seedcalls,seconds=perf_counter()-start,dbim_seconds=perf_counter()-current), expand(s)


def fit_one(job):
    i,arm,cap,budget,direct,output=job
    key=IDENTITIES[i]
    front,h=arm
    packet=read(OUT/'vector_legal'/f'{key}.npz')
    folder=OUT/output/key
    folder.mkdir(parents=True,exist_ok=True)
    run=folder/f'{front}_{h}'
    if run.with_suffix('.json').exists():
        return str(run)
    if front=='tv':
        result,vol=fit_tv(packet,budget,direct)
        np.savez_compressed(run.with_suffix('.npz'),voxel=vol)
    else:
        result=fit_shape(packet,front,h,cap,budget,direct)
    result.update(identity=key,front=front,added=h,maxcalls=cap,budget_seconds=budget if np.isfinite(budget) else None,
                  direct_volume_requested=direct)
    log=run.with_suffix('.partial')
    log.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    log.replace(run.with_suffix('.json'))
    print(key,front,h,result['fit_sigma'],result['seconds'],flush=True)
    return str(run)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--jobs',type=int,default=4)
    cli.add_argument('--case',type=int,nargs='+',default=list(range(4)))
    cli.add_argument('--front',choices=['voxel','trace','tv'])
    cli.add_argument('--cap',type=int,default=25)
    cli.add_argument('--wall',type=float,default=float('inf'))
    cli.add_argument('--direct',action='store_true')
    cli.add_argument('--output',default='vector_fit')
    args=cli.parse_args()
    jobs=[(i,a,args.cap,args.wall,args.direct,args.output) for front in ('trace','voxel','tv')
          for i in args.case for a in ARMS if a[0]==front and (args.front is None or front==args.front)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for job in as_completed([pool.submit(fit_one,row) for row in jobs]):
            job.result()
