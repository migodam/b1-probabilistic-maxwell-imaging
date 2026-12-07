"""Exact adjoint-weighted perturbation identity on the native, open 24^3 spheres."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss

import astra_trace_defect as a
from bulk_audit import PulseGreen
from bulk_native import correction
from trace_maxwell import harmonics


def bulk_and_near(old, idx, fill):
    saved = a.ROOT / "research/maxwell_interface_rank_20261208/bulk_evidence/native_phase24.json"
    raw = json.loads(saved.read_text())
    coeffs = [np.array(raw[tag]) for tag in ("coeff2","coeff4")]
    diff = idx[:,None]-idx[None]
    near = np.max(abs(diff),axis=-1)<=2
    row,col = np.nonzero(near)
    keys, lookup = np.unique(diff[row,col],axis=0,return_inverse=True)
    p = PulseGreen(a.K*old.h,12)
    pulse = np.stack([p.block(d) for d in keys])[lookup]
    near_delta = pulse - old.green[row, col]
    freq = np.fft.fftfreq(7)*2*np.pi
    qs = np.stack(np.meshgrid(freq,freq,freq,indexing="ij"),axis=-1)
    bulk = {}
    for order in (2,4):
        stencil = np.fft.ifftn(correction(qs,a.K*old.h,coeffs,order),axes=(0,1,2))
        d = keys % 7
        kernel = stencil[d[:,0],d[:,1],d[:,2]][lookup]
        bulk[order] = kernel * (fill[row]**4*fill[col]**4)[:,None,None]
    return row,col,near_delta,bulk


def pulse_action(row,col,coeffs,current):
    vals = coeffs @ current[col]
    st = np.r_[0,1+np.flatnonzero(row[1:]!=row[:-1])]
    out = np.zeros_like(current)
    out[row[st]] = np.add.reduceat(vals,st,axis=0)
    return out


def full_average(model, delta, h):
    x,w = leggauss(4)
    nodes = np.stack(np.meshgrid(x,x,x,indexing="ij"),axis=-1).reshape(-1,3)*h/2
    weights = np.einsum("i,j,k->ijk",w,w,w).ravel()/8
    points = (delta[:,None]+nodes[None]).reshape(-1,3)
    all_fields = np.concatenate([a.eval_waves(model,points[k:k+1024],True)
                                 for k in range(0,len(points),1024)])
    all_fields = all_fields.reshape(len(delta),len(weights),3,len(model.tx))
    return np.einsum("n,cnis->cis",weights,all_fields)


def analyze(quad, ep, model, X, full_field, old, G, source, old_e, old_z, star_z, chart, fill,
            full, row, col, green_near, green_bulk, hold):
    inside,outside,err = a.average_fields(model,quad,fill)
    inside[full] = full_field
    current = (ep-1)*inside
    field = inside+outside
    coarse_current = X@old_e
    original_a = np.einsum("cdij,djs->cis",G,current)
    both = dict()

    def read(field_old,q):
        return old.scale * np.einsum("cir,cis->rs",field_old,q)

    z_trace = read(old_e, current-X@field)
    near = pulse_action(row,col,green_near,current)
    z_near = read(coarse_current, near)
    z_read = star_z-a.ZB-read(source,current)
    truth = chart.apply(np.linalg.inv(star_z)-np.linalg.inv(a.ZB))
    original = chart.apply(np.linalg.inv(old_z)-np.linalg.inv(a.ZB))
    target = truth-original
    normsqr = np.vdot(target[hold],target[hold]).real
    for order,dg in green_bulk.items():
        bulk = pulse_action(row,col,dg,current)
        rest = field-source-original_a-near-bulk
        components = dict(bulk=read(coarse_current,bulk), near=z_near,
                          tensor_trace=z_trace, propagation_remainder=read(coarse_current,rest),
                          readout=z_read)
        dz0 = star_z-old_z
        identity_error = np.linalg.norm(sum(components.values())-dz0)/np.linalg.norm(dz0)
        waves = {key:a.port_secant(old_z,star_z,chart,(val+val.T)/2)
                 for key,val in components.items()}
        raw_error = np.linalg.norm(sum(waves.values())-target)/np.linalg.norm(target)
        if max(identity_error,raw_error)>2e-11:
            raise ArithmeticError(f"Independent state or port budget did not close: {identity_error}, {raw_error}")
        parts = {name:dict(signed_percent=float(100*np.vdot(target[hold],w[hold]).real/normsqr),
                           rms_sigma=float(np.linalg.norm(w[hold])/np.sqrt(15)/a.SIGMA))
                 for name,w in waves.items()}
        both[order]=(dict(bulk_degree=order,eps_real=ep.real,parts=parts,j_flux_closure=float(identity_error),
                          raw_closure=float(raw_error),true_old_rms_sigma=float(np.sqrt(normsqr/15)/a.SIGMA),
                          cut_fraction_error=err),waves|{"total":target})
    return both


def run(orders, destination):
    destination.mkdir(parents=True, exist_ok=True)
    started=perf_counter()
    n=24
    idx,pts,offsets,integrals=a.cells(n,a.RADIUS,a.CENTER)
    active=integrals[:,0]>1.e-12
    idx,pts,offsets,integrals=(x[active] for x in (idx,pts,offsets,integrals))
    fill=integrals[:,0]
    full=fill>=1-1.e-10
    old=a.CoarseGrid(n,idx,pts)
    G,src=a.set_moment(old,pts,offsets,integrals)
    row,col,dgn,dgb=bulk_and_near(old,idx,fill)
    tx,pol=a.polar_modes(a.POSITIONS)
    grid=a.trace_grid(7)
    surf=a.cut_surface(grid,a.CENTER,a.RADIUS,np.empty(0),24)[0]
    orig=harmonics(grid.basis.direction,7)
    fast=a.regular_harmonics(grid.basis.direction,7)
    error=max(np.linalg.norm(getattr(fast,k)-getattr(orig,k))/np.linalg.norm(getattr(orig,k))
              for k in ("y","a","b","frame"))
    if error>1e-12:
        raise ArithmeticError(f"Field angular recurrences differ from the independent library: {error}")
    models={}
    checks={}
    for ep in (8.6+.26j,12+.26j):
        m=a.Transmission([surf],[ep],grid,a.K,a.CENTER,tx,pol,-tx,pol)
        ref=a.PORT_SCALE*a.mie_far(a.RADIUS,ep,a.CENTER,tx,pol,-tx,pol)
        ref=.5*(ref+ref.T)
        zstar=a.ZB+ref
        measured=a.make_measurement(a.ZB,zstar,71880,"nominal",ideal_standards=True)
        chart=a.LFT(measured.truth["ideal_native_map"])
        X=a.local_tensor(fill,offsets,ep,"tensor")[0]
        eh,zh=a.solve_native(old,G,src,X)
        av=full_average(m,offsets[full],old.h)
        models[ep]=m,X,av,eh,zh,zstar,chart
        checks[f"{ep.real:g}"] = a.field_checks(m,ref)
    hold=np.triu(np.ones((8,8),bool))&(np.arange(8)[None]>=6)
    rows,arrays=[],{}
    for crule in orders:
        quad=a.cut_quadrature(np.flatnonzero(~full),offsets,old.h,crule)
        for ep,(m,X,av,eh,zh,zstar,chart) in models.items():
            results=analyze(quad,ep,m,X,av,old,G,src,eh,zh,zstar,chart,fill,full,row,col,dgn,dgb,hold)
            for degree,(r,waves) in results.items():
                r.update(quad_order=crule,quadrature_points=len(quad[0]),elapsed_seconds=perf_counter()-started)
                rows.append(r)
                arrays.update({f"e{ep.real:g}_q{crule}_d{degree}_{k}":v for k,v in waves.items()})
                print(r,flush=True)
            doc=dict(angular_defect=float(error),field_checks=checks,rows=rows)
            (destination/"astra_volume_budget.json").write_text(json.dumps(doc,indent=2)+"\n")
            arrays["held_mask"]=hold
            np.savez_compressed(destination/"astra_volume_budget.npz",**arrays)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--order",type=int,nargs="+",default=[2,4,6])
    p.add_argument("--output", type=Path,
                   default=a.ROOT/".artifacts/maxwell_interface_rank_20261208/astra_replay")
    args=p.parse_args()
    run(args.order, args.output)
