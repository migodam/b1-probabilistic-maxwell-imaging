"""Independent conservative H_z and E_z acquisition, outside the inverse solver."""
import argparse
import json
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.sparse import diags, coo_matrix, eye, kron
from scipy.sparse.linalg import splu

from geometry import CASES, material, specimens
from rig import (BACKGROUND, BLOCKS, FREQUENCIES, LENGTH, SIGMA,
                 port_profiles, rms, wave_blocks)

HERE = Path(__file__).resolve().parent


def edges(first, last, weight, n):
    a,b,w = first.ravel(),last.ravel(),weight.ravel()
    return coo_matrix((np.r_[-w,w,w,-w],(np.r_[a,a,b,b],np.r_[a,b,a,b])),shape=(n,n)).tocsr()


def midpoints(n):
    return (np.arange(n)+.5)/n-.5


class FiniteVolume:
    def __init__(self,n,f):
        self.n,self.f,self.k=n,f,2*np.pi*f
        self.x=np.linspace(-LENGTH/2,LENGTH/2,n+1)
        self.mid=(self.x[1:]+self.x[:-1])/2
        self.h=LENGTH/n
        self.index=np.arange((n+1)**2).reshape(n+1,n+1)
        self.wx=np.full(n+1,self.h)
        self.wx[[0,-1]] *= .5
        self.w2=np.outer(self.wx,self.wx)
        self.jx=port_profiles('te', self.x[None,:], self.mid[:,None],self.h*self.wx[None,:],0)
        self.jy=port_profiles('te', self.mid[None,:], self.x[:,None],self.h*self.wx[:,None],1)
        self.jtm=port_profiles('tm',self.x[None,:],self.x[:,None],self.w2)
        self.nodes=np.flatnonzero(abs(self.x) <= .241)
        self.links=np.flatnonzero(abs(self.mid) <= .241)
        self.base = self.te_stiffness(np.full((n+1,n),1/BACKGROUND), np.full((n,n+1),1/BACKGROUND))
        laplace = self.base*BACKGROUND
        self.kmass=diags((self.k**2*self.w2).ravel())
        self.tm_base=laplace+BACKGROUND*self.kmass
        self.active=self.index[1:-1,1:-1].ravel()

    def factor(self,phi,samples):
        node,link=self.x[self.nodes],self.mid[self.links]
        offsets=midpoints(samples)
        xf,yf=link[None,:],node[:,None]
        shape=np.broadcast_shapes(xf.shape,yf.shape)
        ex=np.zeros(shape,complex)
        ey=np.zeros_like(ex)
        fraction=np.zeros((node.size,node.size))
        dispersion=1+.012j/self.f
        for across in offsets:
            mx=np.zeros(shape)
            my=np.zeros(shape)
            for along in offsets:
                xx,yy=xf+self.h*along,yf+self.h*across
                mx += phi(xx,yy)
                my += phi(yy,xx)
                fraction += phi(node[None,:]+self.h*along,node[:,None]+self.h*across)
            ex += 1/(BACKGROUND+dispersion*mx/samples)
            ey += 1/(BACKGROUND+dispersion*my/samples)
        eta_x=np.full((self.n+1,self.n),1/BACKGROUND)
        eta_y=np.full((self.n,self.n+1),1/BACKGROUND)
        contrast=np.zeros_like(self.w2,dtype=complex)
        eta_x[np.ix_(self.nodes,self.links)]=ex/samples
        eta_y[np.ix_(self.links,self.nodes)]=ey.T/samples
        contrast[np.ix_(self.nodes,self.nodes)]=fraction*dispersion/samples**2
        return eta_x,eta_y,contrast

    def te_stiffness(self,eta_x,eta_y):
        idx=self.index
        return (edges(idx[:,:-1],idx[:,1:],eta_x*self.wx[:,None]/self.h,idx.size)
                + edges(idx[:-1],idx[1:],eta_y*self.wx[None,:]/self.h,idx.size))

    def solve(self,phi=None,samples=10,keep_field=False,polarizations=('te','tm')):
        begin,cpu=perf_counter(),process_time()
        if phi is None:
            eta_x=np.full((self.n+1,self.n),1/BACKGROUND)
            eta_y=np.full((self.n,self.n+1),1/BACKGROUND)
            contrast=np.zeros_like(self.w2,dtype=complex)
            stiffness=self.base
        else:
            eta_x,eta_y,contrast=self.factor(phi,samples)
            stiffness=self.te_stiffness(eta_x,eta_y)
        result={}
        if 'te' in polarizations:
            matrix=(stiffness+self.kmass).tocsc()
            flux_y=(eta_y*self.wx[None,:])[:,:,None]*self.jx
            flux_x=-(eta_x*self.wx[:,None])[:,:,None]*self.jy
            rhs=np.zeros(self.index.shape+(16,),complex)
            rhs[:-1,:,0::2] += flux_y
            rhs[1:,:,0::2] -= flux_y
            rhs[:,:-1,1::2] += flux_x
            rhs[:,1:,1::2] -= flux_x
            rhs=rhs.reshape(-1,16)
            te_begin=perf_counter()
            factor=splu(matrix,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.)
            h_flat=factor.solve(rhs)
            del factor
            h=h_flat.reshape(self.index.shape+(16,))
            te_res=np.linalg.norm(matrix@h_flat-rhs)/np.linalg.norm(rhs)
            dx=1j/self.k*np.diff(h,axis=0)/self.h
            dy=-1j/self.k*np.diff(h,axis=1)/self.h
            dx[:,:,0::2] -= 1j/self.k*self.jx
            dy[:,:,1::2] -= 1j/self.k*self.jy
            ex,ey=eta_y[:,:,None]*dx,eta_x[:,:,None]*dy
            te=np.empty((16,16),complex)
            te[0::2]=-(self.h*self.wx[None,:,None]*self.jx).reshape(-1,8).T@ex.reshape(-1,16)
            te[1::2]=-(self.h*self.wx[:,None,None]*self.jy).reshape(-1,8).T@ey.reshape(-1,16)
            result.update(te=te,te_res=float(te_res),te_s=perf_counter()-te_begin,
                          te_recip=rms(te-te.T))
            if keep_field:
                result.update(ex=ex,ey=ey,dx=dx,dy=dy)
        if 'tm' in polarizations or 'tm4' in polarizations:
            tm_begin=perf_counter()
            operator=self.tm_base+diags((self.k**2*self.w2*contrast).ravel())
            tm_mat=operator[self.active][:,self.active].tocsc()
            compact='tm4' in polarizations
            if compact:
                width=self.n-1
                d1=diags((1.,-2.,1.),(-1,0,1),shape=(width,width),format='csr')
                shift=d1 @ d1 / 12
                high_order=kron(eye(width),shift)+kron(shift,eye(width))
                tm_mat=(tm_mat-high_order).tocsc()
            zrhs=(self.jtm*self.w2[:,:,None]).reshape(-1,16)[self.active]
            tm_rhs=-1j*self.k*zrhs
            factor=splu(tm_mat,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.)
            ez=factor.solve(tm_rhs)
            del factor
            tm=-zrhs.T@ez
            tm_res=np.linalg.norm(tm_mat@ez-tm_rhs)/np.linalg.norm(tm_rhs)
            result.update(tm=tm,tm_res=float(tm_res),tm_s=perf_counter()-tm_begin,
                          tm_recip=rms(tm-tm.T))
        result.update(wall_s=perf_counter()-begin,cpu_s=process_time()-cpu,
                      peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return result


def path(n,f,case,scheme=''):
    return HERE/'reference'/f'{scheme}n{n}_f{f:.2f}_{case}.npz'


def acquire(n,f,samples,scheme=''):
    cases=specimens()
    fv=None
    for case in ('empty',*CASES):
        output=path(n,f,case,scheme)
        if output.exists():
            continue
        start=perf_counter()
        if fv is None:
            fv=FiniteVolume(n,f)
        phi=None if case=='empty' else lambda x,y: material(cases[case],x,y)
        result=fv.solve(phi,samples=samples,polarizations=('tm4',) if scheme else ('te','tm'))
        np.savez_compressed(output,**result)
        print(n,f,case,round(perf_counter()-start,2),result['peak_bytes'],flush=True)


def freeze(grids,tm4=None):
    scoring,legal=HERE/'scoring',HERE/'legal'
    scoring.mkdir(exist_ok=True)
    legal.mkdir(exist_ok=True)
    rng=np.random.default_rng(330041)
    ladder={}
    for kind in ('te','tm'):
        scheme='tm4_' if tm4 is not None and kind=='tm' else ''
        kind_grids=tm4 if scheme else grids
        empty=np.array([[np.load(path(n,f,'empty',scheme))[kind] for f in FREQUENCIES] for n in kind_grids])
        np.savez_compressed(legal/f'{kind}_reference.npz',empty=empty[-1],frequencies=FREQUENCIES)
        for case in CASES:
            rows={}
            for f in FREQUENCIES:
                wave=[wave_blocks(np.load(path(n,f,case,scheme))[kind],f) for n in kind_grids]
                for block in wave[-1]:
                    rows[f'f{f:.2f}_{block}']=np.array([w[block] for w in wave])
            gains={key:[rms(a-b)/SIGMA for a,b in zip(block[1:],block[:-1])] for key,block in rows.items()}
            ladder[f'{case}_{kind}']=gains
            noisy={key:block[-1]+SIGMA/np.sqrt(2)*(rng.standard_normal(len(block[-1]))+
                                                   1j*rng.standard_normal(len(block[-1])))
                   for key,block in rows.items()}
            np.savez_compressed(legal/f'{case}_{kind}.npz',**{key:a for key,a in noisy.items() if 'train' in key})
            np.savez_compressed(scoring/f'{case}_{kind}.npz',
                                **{key:a for key,a in noisy.items() if 'train' not in key},
                                **{f'clean_{key}':a[-1] for key,a in rows.items()},
                                **{f'ladder_{key}':a for key,a in rows.items()})
    summary={'grids':{'te':grids,'tm':grids if tm4 is None else tm4},'sigma_complex':SIGMA,'last_step_max':{key:max(x[-1] for x in values.values())
                      for key,values in ladder.items()},'ladder_rms_over_sigma':ladder}
    (HERE/'grid_gate.json').write_text(json.dumps(summary,indent=2)+'\n')
    for key,value in summary['last_step_max'].items():
        print(key,round(value,4),value<=.25)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grid',type=int,nargs='+',required=True)
    p.add_argument('--frequency',type=float,nargs='+',default=FREQUENCIES)
    p.add_argument('--samples',type=int,default=12)
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--tm4',nargs='*',type=int)
    args=p.parse_args()
    (HERE/'reference').mkdir(exist_ok=True)
    if args.freeze:
        freeze(args.grid,args.tm4)
    else:
        for n in args.grid:
            for f in args.frequency:
                acquire(n,f,args.samples,'tm4_' if args.tm4 is not None else '')
