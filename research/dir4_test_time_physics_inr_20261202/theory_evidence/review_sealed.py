"""Independently replay the paid selections and moving-chart directions of sealed TM Base runs."""
import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import lu_factor, lu_solve
from torch.func import jvp, vjp
from counterexamples import find_project

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TASK))
from baselines_tv import TV
from fields import Field, ParameterMap, Sampling
from fit import DESIGNS


def base_offline(problem, record):
    project=find_project(None)
    src=project/"research/base_polarization_20261202"
    sys.path.insert(0,str(src)) if str(src) not in sys.path else None
    from coarse import _tm_regular
    from materials import contrast
    ident=record["metadata"]["parent_id"]
    location=project/".artifacts/base_polarization_20261202/run/offline"/(ident+".npz")
    n=int(problem["n"])
    side=float(problem["side"])
    k=float(problem["k"])
    def xy(n):
        axis=side*((np.arange(n)+.5)/n-.5)
        return np.stack(np.meshgrid(axis,axis,indexing="ij"),axis=-1).reshape(-1,2)
    with np.load(location) as obs:
        rx=obs["rx_xy"][obs["rx_out"]]
        theta=obs["theta"][obs["tx_out"]]
        measured=obs["clean"][np.ix_(obs["rx_out"],obs["tx_out"])]
    cells=xy(n)
    b=np.exp(1j*k*cells @ np.stack((np.cos(theta),np.sin(theta))))
    dx,dy=(rx[:,None,:]-cells[None,:,:]).transpose(2,0,1)
    s=_tm_regular(dx,dy,side/n,k,"square")
    truth=contrast(record["metadata"]["unit"],*xy(192).T).reshape(192,192)
    return b,s,measured,truth


def direct(problem, m, offline):
    n = int(problem["n"])
    gx,gy = np.indices((n,n)).reshape(2,-1)
    G = problem["kernel"][gx[:,None]-gx[None,:]+n-1, gy[:,None]-gy[None,:]+n-1]
    b,s,goal,mask = (problem[k] for k in ("b","s","y_train","train_mask"))
    # Solve the dual formulation in total E. The production code solves for current.
    state_operator=np.eye(n*n,dtype=complex) - G*m[None,:]
    lu = lu_factor(state_operator,check_finite=False)
    field = lu_solve(lu,b,check_finite=False)
    current = m[:,None]*field
    if s.ndim==2:
        ports = (s @ current).T
    else:
        ports = np.einsum("trp,pt->tr",s,current)
    fit = np.where(mask,ports,0.)
    energy = float(np.vdot(goal,goal).real)
    residual = (fit-goal)/energy
    if s.ndim==2:
        adj_rx = s.conj().T @ residual.T
    else:
        adj_rx = np.einsum("trp,tr->pt",s.conj(),residual)
    adj_field = lu_solve(lu,m[:,None]*adj_rx,trans=2,check_finite=False)
    sensitivity = adj_rx + G.conj().T @ adj_field
    grad = np.sum((sensitivity.conj()*field).real,axis=1)
    rhs=m[:,None]*adj_rx
    algebraic=float(np.linalg.norm(state_operator@field-b)/np.linalg.norm(b))
    dual_den=float(np.linalg.norm(rhs))
    adjoint=float(np.linalg.norm(state_operator.conj().T@adj_field-rhs)/dual_den) if dual_den else 0.
    held_error = None
    if offline is not None:
        b_out,s_out,y_out,_=offline
        held_field=lu_solve(lu,b_out,check_finite=False)
        predicted_out=s_out @ (m[:,None]*held_field)
        held_error=float(np.linalg.norm(predicted_out-y_out)/np.linalg.norm(y_out))
    return fit, grad, np.linalg.norm(fit-goal)/np.linalg.norm(goal),algebraic,adjoint,held_error


def kernel_direction(f,t,g,names):
    _, reverse = vjp(f,t)
    parameter_grad = reverse(g)[0]
    _, direction = jvp(f,(t,),(parameter_grad,))
    hidden = torch.zeros((),dtype=t.dtype)
    start = 0
    for name, _, size in names:
        if not name.startswith("output."):
            hidden += torch.linalg.vector_norm(parameter_grad[start:start+size])**2
        start += size
    total = float(torch.dot(parameter_grad,parameter_grad))
    return direction.detach().numpy(), float(hidden)/total if total>0 else None


def ratio(x,y):
    norm = np.linalg.norm(y)
    return float(np.linalg.norm(x-y)/norm) if norm>0 else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--score",type=Path)
    parser.add_argument("--online",type=Path,default=TASK/"data/online")
    args=parser.parse_args()
    begin=perf_counter()
    torch.set_num_threads(1)
    seal=json.loads((args.run/"seal.json").read_text())
    score={}
    if args.score:
        with args.score.open() as f:
            for r in csv.DictReader(f):
                new=float(r["prefix"])
                key=(r["id"],r["method"])
                if key not in score or new>float(score[key]["prefix"]):
                    score[key]=r
    chosen={"rff","rff_matched","fourier_matched","rff_frozen","rff_fixed","levelset",
            "siren","pixel_tv","dbim_tv","soft_cie","adam","gn","rff_q3"}
    rows=[]
    for pair in seal["pairs"]:
        ident,name=pair["id"],pair["method"]
        if not ident.startswith("bp2_") or name not in chosen:
            continue
        prefix=args.run/"lanes"/ident/name
        receipt=json.loads(prefix.with_suffix(".json").read_text())
        if receipt["n"]!=32:
            continue
        eligible=[r for r in receipt["rows"] if r.get("qualified") and r["wall"]<=receipt["budget"]]
        if not eligible:
            rows.append(dict(id=ident,method=name,selection="no qualified candidate"))
            continue
        row=min(eligible,key=lambda x:x["loss"])
        assert row["array_index"] is not None
        i=row["array_index"]
        with np.load(prefix.with_suffix(".npz")) as data:
            material=data["mats"][i].ravel()
            saved=data["port_train"][i]
            latent=data["latent"][i] if len(data["latent"]) else None
        with np.load(args.online/(ident+".npz")) as npz:
            problem=dict(npz)
        offline=base_offline(problem,receipt)
        fitted,grad,train,state_rel,adj_rel,held=direct(problem,material,offline)
        result=dict(id=ident,unit=receipt["metadata"]["unit"],method=name,budget=receipt["budget"],
                    phase=row.get("stage"),audit=row["audit"],at_seconds=row["wall"],
                    observed_train=train,saved_train=(2*row["loss"])**.5,
                    independent_vs_stored_train_ports=ratio(fitted,saved),max_chi=float(material.max()),
                    direct_total_field_residual=state_rel,direct_adjoint_residual=adj_rel,
                    direct_coarse_dual_holdout=held)
        design=DESIGNS.get(name)
        if latent is not None and design and design.field!="pixel":
            field=Field(design.field, receipt["box"][1],receipt["seed"],receipt["initial"],
                        n=receipt["n"])
            mapping=ParameterMap(field,Sampling.build(receipt["n"],design.q),fixed_trunk=design.fixed_trunk)
            phase=tuple(row["phase"])
            f=lambda t:mapping.material(t,phase)
            theta=torch.as_tensor(latent)
            raw_grad_norm=float(np.linalg.norm(grad))
            grad=grad+TV(receipt["n"],weight=3e-4 if design.tv else 0.).grad(material)
            g=torch.as_tensor(grad)
            mov,trunk=kernel_direction(f,theta,g,mapping.spec)
            fixed,_=kernel_direction(f,mapping.initial,g,mapping.spec)
            norms=np.linalg.norm(mov)*np.linalg.norm(fixed)
            high=192
            with torch.no_grad():
                view=mapping.render(theta,phase,high)
            n=receipt["n"]
            block=high//n
            mean_view=view.reshape(n,block,n,block).mean(axis=(1,3)).ravel()
            result.update(redecoded_coarse_material_rel=ratio(f(theta).detach().numpy(),material),
                          reprojected_192_means_vs_paid_coarse_rel=ratio(mean_view,material),
                          moving_vs_initial_Kg_rel=ratio(mov,fixed),
                          moving_vs_initial_Kg_cos=float(mov@fixed/norms) if norms else None,
                          hidden_share_of_squared_parameter_gradient=trunk,
                          original_port_gradient_norm=raw_grad_norm,
                          total_objective_material_gradient_norm=float(np.linalg.norm(g.numpy())),
                          unpenalized_selector="original noisy port SSE",
                          proposed_direction="Euclidean diagnostic on data + this arm TV even for L-BFGS or GN")
        else:
            side=receipt["n"]
            view=material.reshape(side,side).repeat(192//side,0).repeat(192//side,1)
        truth=offline[3]
        inside=truth>=.15
        result.update(direct_material=ratio(view,truth),direct_inside=ratio(view[inside],truth[inside]),
                      direct_bg_rms=float(np.sqrt(np.mean(view[~inside]**2))))
        metrics=score.get((ident,name),{})
        for key in ("material","inside","background","joint"):
            if metrics.get(key):
                result[key]=float(metrics[key])
        rows.append(result)
    out=dict(scope="After seal only. Five input Base TM objects, numerical physics and local directions.",
             run=args.run.name, rows=rows, wall_seconds=perf_counter()-begin)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
