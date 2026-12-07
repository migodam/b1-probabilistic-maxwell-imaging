"""Reciprocal subcell-condensed near Green on the exposed continuous sphere."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bulk_audit import (CENTER, HERE, IDENTITY, K, LFT, PORT_SCALE, POSITIONS, RADIUS, SIGMA, ZB,
                        PulseGreen, build_green, cells, dyadic, local_tensor, make_measurement,
                        mie_far, polar_modes, set_moment, state_and_tangent)


def micro_weights(n, idx, full, q):
    """Disaggregate each parent pulse to cut child occupancy. No child state is solved."""
    l = np.arange(q)
    children = np.stack(np.meshgrid(l,l,l,indexing="ij"),axis=-1).reshape(-1,3)
    sub_idx = idx[~full,None]*q+children[None]
    _,_,_,inits = cells(n*q,RADIUS,CENTER,indices=sub_idx.reshape(-1,3))
    pulses = np.full((len(idx),len(children)),1/q**3)
    partial = np.clip(inits[:,0],0.,1.).reshape(len(sub_idx), -1)
    totals = partial.sum(axis=1)
    pulses[~full] = partial / totals[:,None]
    return children,pulses,totals/q**3


def micro_table(order, q, kh, near_extent):
    offsets = np.arange(-q*near_extent-q+1,q*near_extent+q)
    local = np.stack(np.meshgrid(offsets,offsets,offsets,indexing="ij"),axis=-1).reshape(-1,3)
    pulse = PulseGreen(kh/q, order)
    mat = np.stack([pulse.block(o) for o in local]).reshape((len(offsets),)*3+(3,3))
    return mat, -offsets[0]


def condensed_pairs(d, extent, full, children, pulses, near_extent, micro):
    """Store only a pair vector on unordered macro pairs touching a cut cell."""
    q = int(round(len(children)**(1/3)))
    used = (extent<=near_extent) & np.triu(~(full[:,None]&full[None]))
    i,j = np.nonzero(used)
    keys,inv = np.unique(d[i,j],axis=0,return_inverse=True)
    micro_delta = children[:,None]-children[None,:]
    table, shift = micro
    values = np.empty((len(i),3,3),dtype=complex)
    for k,dd in enumerate(keys):
        block_id = np.flatnonzero(inv==k)
        a,b = i[block_id],j[block_id]
        shift_d = micro_delta+q*dd+shift
        kernel = table[shift_d[...,0],shift_d[...,1],shift_d[...,2]]
        W1,W2 = pulses[a],pulses[b]
        result = np.empty((len(a),3,3),dtype=complex)
        for n in range(3):
            for m in range(n,3):
                v = q**3*np.sum((W1@kernel[...,n,m])*W2,axis=1)
                result[:,n,m] = v
                result[:,m,n] = v
        values[block_id]=result
    return i,j,values


def projected_incoming(grid, points, children, weights, q):
    h=grid.h
    delta=h*(children+.5-q/2)/q
    ph=np.exp(1j*K*(delta@grid.tx.T))
    phase=np.exp(1j*K*(points@grid.tx.T))
    cell=np.prod(np.sinc(K*h/q*grid.tx/(2*np.pi)),axis=-1)
    # Exact plane wave average within each child pulse.
    F=(phase*(weights@ph))[:,None,:]*grid.pol.T*cell
    return delta,F


def far_green(grid,points,delta,weights,extent,far_order):
    """Separated blocks from reciprocal centered moments of the two distributions."""
    G=grid.green.copy()
    r,c=np.nonzero(extent>2)
    center=weights@delta
    radius=np.einsum("nq,qi,qj->nij",weights,delta,delta)-center[:,:,None]*center[:,None,:]
    q=len(delta)**(1/3)
    radius=radius+np.eye(3)[None]*(grid.h/q)**2/12
    if far_order == "first":
        G[r,c]=grid.h**3*dyadic((points+center)[r]-(points+center)[c],K)
        return G
    for start in range(0,len(r),16384):
        i,j=r[start:start+16384],c[start:start+16384]
        diff=(points+center)[i]-(points+center)[j]
        # 2*3 antipodal cubature points reproduce the covariance of u_i-u_j.
        L=np.linalg.cholesky(3*(radius[i]+radius[j]))
        v=0
        for k in range(3):
            v=v+dyadic(diff+L[...,k],K)+dyadic(diff-L[...,k],K)
        G[i,j]=v*grid.h**3/6
    return G


def run(n, q, near_extent, out):
    t0=perf_counter()
    indices,points,offsets,integrals=cells(n,RADIUS,CENTER)
    active=integrals[:,0]>1.e-12
    indices,points,offsets,integrals=(a[active] for a in (indices,points,offsets,integrals))
    fill=integrals[:,0]
    full=fill>=1.-1e-10
    grid,d,extent,pulse_change=build_green(n,indices,points,"near",12)
    cut_start=perf_counter()
    children,pulses,volumes=micro_weights(n,indices,full,q)
    micro=micro_table(12,q,grid.h*K,near_extent)
    i,j,P=condensed_pairs(d,extent,full,children,pulses,near_extent,micro)
    print("near condensed",len(i),q,f"{perf_counter()-cut_start:.2f}s",
          "cut fill discrepancy",np.max(abs(volumes-fill[~full])),flush=True)
    delta,F=projected_incoming(grid,points,children,pulses,q)
    original, old_source=set_moment(grid,points,offsets,integrals)
    fixes={}
    for order in ("first","second"):
        G=far_green(grid,points,delta,pulses,extent,order)
        near=extent<=2
        G[near]+=pulse_change[near]
        G[i,j]=P
        G[j,i]=P.swapaxes(1,2)
        fixes[order]=G

    tx,pol=polar_modes(POSITIONS)
    hold=np.triu(np.ones((8,8),bool))&(np.arange(8)[None]>=6)
    fit=np.triu(np.ones((8,8),bool))&~hold
    rows=[]
    raw=dict(hold=hold,train=fit,points=points,parent_fill=fill)
    for ep in (8.6+.26j,12+.26j):
        tag=f"e{round(ep.real*10):03d}"
        dz=PORT_SCALE*mie_far(RADIUS,ep,CENTER,tx,pol,-tx,pol)
        chart=make_measurement(ZB,ZB+(dz+dz.T)/2,71880,"nominal",ideal_standards=True)
        raw[tag+"_reference"]=chart.raw_target_clean
        mapping=LFT(chart.truth["ideal_native_map"])
        choices=[("legacy",original,old_source,"tensor"),("legacy",original,old_source,"scalar")]
        choices+= [(order,G,F,law) for order,G in fixes.items() for law in ("scalar","tensor")]
        if q == 1:
            # The uncut pulse control only needs the consistently tested scalar arms.
            choices = [(order,G,F,"scalar") for order,G in fixes.items()]
        for near, G, src, law in choices:
            X,_=local_tensor(fill,offsets,ep,law)
            started=perf_counter()
            wave,err,_=state_and_tangent(grid,G,src,X,mapping)
            discrepancy=(wave-chart.raw_target_clean)/SIGMA
            name=f"{tag}_{near}_{law}"
            raw[name]=wave
            row=dict(case=tag,name=name,near=near,law=law,
                     held_sigma=float(np.sqrt(np.mean(abs(discrepancy[hold])**2))),
                     fit_sigma=float(np.sqrt(np.mean(abs(discrepancy[fit])**2))),
                     current_residual=float(err),seconds=perf_counter()-started)
            if near=="second" and law=="scalar" and q>1:
                z=.35-.17j
                dX=fill[:,None,None]*z*IDENTITY
                _,_,derivative=state_and_tangent(grid,G,src,X,mapping,dX)
                for step in (3e-4,1e-4,3e-5):
                    minus=state_and_tangent(grid,G,src,X-step*dX,mapping)[0]
                    plus=state_and_tangent(grid,G,src,X+step*dX,mapping)[0]
                    err=np.linalg.norm((plus-minus)/(2*step)-derivative)/np.linalg.norm(derivative)
                    row.setdefault("derivatives",[]).append(dict(step=step,error=float(err)))
            print("cut",row,flush=True)
            rows.append(row)
            np.savez_compressed(out / f"cut_waves{n}_q{q}.npz",**raw)
            (out/f"cut_factors{n}_q{q}.json").write_text(json.dumps(
                dict(n=n,q=q,near_extent=near_extent,macro_active=len(indices),condensed_pairs=len(i),
                     occupancy_discrepancy=float(np.max(abs(volumes-fill[~full]))),
                     total_seconds=perf_counter()-t0,rows=rows),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n",type=int,default=24)
    p.add_argument("--q",type=int,default=4)
    p.add_argument("--near",type=int,default=2,choices=(1,2))
    p.add_argument("--output",type=Path,default=HERE.parents[1]/".artifacts/maxwell_interface_rank_20261208/bulk_run")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    run(args.n,args.q,args.near,args.output)
