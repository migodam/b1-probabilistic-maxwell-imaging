"""Small-grid independent dense checks for Carve and the paid public selection policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from carve_physics import Budget, OriginalContext, host
from carve_policy import assess_update, dark_next_band_share
from carve_refinements import complex_readout, denominator_min, distorted_diagonal
from engine.va_cie import VisibleCurrentSpace
from engine.verify_engine import probe_case
from gpu_solver import TorchRegularizer
from solver import Chart, TransportedChart, _current_signed, run, signed_shift


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(1e-30,np.linalg.norm(b)))


def verify(device):
    case = probe_case()
    ctx = OriginalContext(case, device=device)
    n = case.n
    rng = np.random.default_rng(20261201)
    y,x = np.unravel_index(np.arange(n),case.shape)
    dy = (y[:,None]-y).astype(int)
    dx = (x[:,None]-x).astype(int)
    g = case._kernel0[dy % case._kernel0.shape[0],dx % case._kernel0.shape[1]]
    b = np.where((x-4)**2+(y-5)**2 < 18,1.4,0.)
    change = np.where((x-6)**2+(y-5)**2 < 8,.7,-.2*b)
    Ab = np.eye(n)-b[:,None]*g
    j_b = np.linalg.solve(Ab,b[:,None]*case.B)
    m = b+change
    j_m = np.linalg.solve(np.eye(n)-m[:,None]*g,m[:,None]*case.B)
    G_b = g@np.linalg.inv(Ab)
    E_b = case.B+g@j_b
    S_b = np.linalg.solve(Ab.T,case.S.T).T
    q = change[:,None]*(case.B+g@j_m)
    trial = rng.standard_normal(q.shape)+1j*rng.standard_normal(q.shape)
    dual = rng.standard_normal(q.shape)+1j*rng.standard_normal(q.shape)
    options = dict(device=device,dtype=torch.complex128)
    trial_t,dual_t = torch.as_tensor(trial,**options),torch.as_tensor(dual,**options)
    cutoff = perf_counter()+30
    item = ctx.lossless_audit(torch.as_tensor(b,device=device),retain=True,deadline=cutoff)
    try:
        chart = Chart(ctx,item,cutoff,linear=False)
        transport = TransportedChart(ctx,item)
        e_model = transport.field+transport.green.apply(trial_t)
        expected_q = Ab@trial
        transport_q = host(transport.differential_current(trial_t,e_model))
        transport_data = host(transport.ports.apply(trial_t))
        space, coeff, _, _ = transport.initialize(3)
        perturbation = torch.as_tensor(change,device=device)
        bg = transport.background
        shift = signed_shift(ctx.lower-bg,ctx.upper-bg,6.)
        _, _, grad, _, _ = _current_signed(
            trial_t,e_model,perturbation,shift,6.,None,None,green=transport.green,
            ports=transport.ports,weights=ctx.ws,space=space,background=bg,
            background_field=transport.field)
        coefficient_direction = torch.as_tensor(
            rng.standard_normal(coeff.shape)+1j*rng.standard_normal(coeff.shape),**options)
        current_direction = host(space.apply(coefficient_direction))
        data_direction = np.where(case.mask,case.S@current_direction,0)
        data_residual = transport_data-host(transport.ports.Y)
        dweight = host(ctx.wd)
        active_weight = (6./(1+host(shift)*change))[:,None]**2*host(ctx.ws)
        ej = host(e_model)
        dz = current_direction-m[:,None]*(g@current_direction)
        initial_state = expected_q-change[:,None]*ej

        def objective(step):
            return .5*float((np.abs(data_residual+step*data_direction)**2*dweight).sum()
                            +(np.abs(initial_state+step*dz)**2*active_weight).sum())

        finite_grad = (objective(1e-6)-objective(-1e-6))/2e-6
        calculated = float((coefficient_direction.conj()*grad).real.sum())
        grad_error = abs(calculated-finite_grad)/max(1.,abs(finite_grad))
        assert grad_error < 1e-7, grad_error
        forward = host(chart.distorted_green.apply(trial_t))
        backward = host(chart.distorted_green.adjoint(dual_t))
        terms = dict(
            transported_current=relative(transport_q,expected_q),
            transported_data=relative(transport_data,np.where(case.mask,S_b@expected_q,0)),
            original_background_current=relative(host(item["solve"].solution),j_b),
            background_field=relative(host(chart.field),E_b),
            distorted_receiver=relative(host(chart.ports.matrix)[case.mask.any(1)],S_b[case.mask.any(1)]),
            distorted_green=relative(forward,G_b@trial),
            distorted_green_adjoint=relative(backward,G_b.conj().T@dual),
            hermitian_identity=float(abs(np.vdot(dual,forward)-np.vdot(backward,trial))/max(
                1.,abs(np.vdot(dual,forward)))),
            distorted_self_term=relative(host(distorted_diagonal(ctx,item["resolver"],cutoff)),
                                        np.diag(G_b)),
            signed_residual_data=relative(np.where(case.mask,S_b@q,0),
                                          np.where(case.mask,case.S@(j_m-j_b),0)),
            signed_residual_state=relative(q,change[:,None]*(E_b+G_b@q)),
        )
    finally:
        item["resolver"].close()
    assert max(terms.values()) < 1e-11, terms
    terms["transported_coefficient_gradient_relative_fd_error"] = grad_error

    lower = -torch.tensor([0.,.5,2.,7.,9.,10.,20.],device=device,dtype=torch.float64)
    upper = 20.+lower
    shift = signed_shift(lower,upper,6.)
    assert float(denominator_min(shift,lower,upper).min()) >= .25-1e-13
    endpoints = torch.maximum(-lower/(1+shift*lower),upper/(1+shift*upper))
    dense_shifts = torch.linspace(-6.,6.,120001,device=device,dtype=torch.float64)[:,None]
    dlow, dup = 1+dense_shifts*lower,1+dense_shifts*upper
    admissible = (dlow>=.25) & (dup>=.25)
    backstop = torch.where(admissible, torch.maximum(-lower/dlow,upper/dup), torch.inf)
    assert bool((endpoints <= backstop.min(0).values+1e-11).all())
    terms["real_box_minimax_discrete_max_excess"] = float((endpoints-backstop.min(0).values).max())

    ctx.reg = TorchRegularizer(case.shape,smooth=0,tv=0)
    shift = torch.as_tensor(-np.diag(G_b).copy(),**options)
    small_low = torch.as_tensor(-b,device=device)
    small_hi = torch.as_tensor(2.0-b,device=device)
    d0 = torch.zeros_like(small_low)
    base = -small_low
    q = trial_t
    field = dual_t
    estimate = complex_readout(q,field,d0,base,small_low,small_hi,shift,6.,ctx)
    visit = small_low+torch.linspace(0.,1.,4001,device=device,dtype=torch.float64)[:,None]*(small_hi-small_low)
    weights = ctx.ws
    e2 = (weights*field.abs().square()).sum(1)
    cross = (weights*(field.conj()*q).real).sum(1)
    q2 = (weights*q.abs().square()).sum(1)

    def objective(d):
        return (q2+d*(e2*d-2*cross))/(1+shift*d).abs().square()

    excess = float((objective(estimate)-objective(visit).min(0).values).max())
    assert excess < 1e-11, excess
    terms["complex_readout_bruteforce_max_excess"] = excess

    # Exercise the adaptive gates independently of the dataset outcomes.
    synthetic = SimpleNamespace(ports=SimpleNamespace(residual=lambda current: current,
                                                     adjoint=lambda residual: residual,
                                                     wd=1.))
    spectral_space = VisibleCurrentSpace(case.shape,2,[],device=torch.device(device),
                                         dtype=torch.complex128,counts=ctx.counts)
    mode_two = torch.as_tensor(np.exp(4j*np.pi*x/case.shape[1]),**options)[:,None]
    mode_one = torch.as_tensor(np.exp(2j*np.pi*x/case.shape[1]),**options)[:,None]
    share = dark_next_band_share(spectral_space,synthetic,mode_two,3)
    low_share = dark_next_band_share(spectral_space,synthetic,mode_one,3)
    assert share > 1-1e-12 and low_share < 1e-12, (share,low_share)
    terms["adaptive_next_shell_pure_mode_share"] = share
    terms["adaptive_inside_shell_pure_mode_leakage"] = low_share

    ctx.reg = TorchRegularizer(case.shape)
    connected = np.zeros(case.shape)
    connected[5:7,5:7] = 3.
    disconnected = np.zeros(case.shape)
    disconnected[1::3,1::3] = 6.
    b = torch.as_tensor(connected.reshape(-1),device=device)
    proposal = torch.as_tensor(disconnected.reshape(-1),device=device)
    initial = dict(phi=1.,train_res=1.)
    weak_candidate = dict(phi=.99,train_res=.99)
    strong_candidate = dict(phi=.90,train_res=.90)
    _, allow_weak, _ = assess_update(ctx,b,proposal,initial,weak_candidate)
    _, allow_strong, refresh = assess_update(ctx,b,proposal,initial,strong_candidate)
    assert not allow_weak and allow_strong and refresh
    terms["adaptive_fragmentation_weak_candidate_pruned"] = not allow_weak
    terms["adaptive_fragments_retained_for_strong_original_improvement"] = allow_strong

    receipts = {}
    for revision, arm in (("r0","carve"),("r1","carve"),("r2","carve"),("r2","carve_adaptive")):
        _,row,arr = run(case,arm,revision=revision,device=device,
                        budget=Budget(per_stage=3,audit_stride=1,wall_limit_s=6.))
        choices = [x for x in row["audits"]
                   if x["qualified"] and x["within_wall_budget"] and x["selection_eligible"]]
        assert choices and row["best_index"] == min(choices,key=lambda x:x["phi"])["candidate_index"]
        assert np.all(np.diff(arr["candidate_step"]) > 0)
        for candidate in row["audits"]:
            if candidate["selection_ready_wall_s"] is not None:
                assert candidate["selection_ready_wall_s"] >= candidate["elapsed_wall_s"]
            if revision != "r0" and candidate["proposal"] == "stone" and candidate["selection_eligible"]:
                assert candidate["selection_ready_wall_s"] > candidate["elapsed_wall_s"]
        receipts[revision if arm == "carve" else arm] = dict(
            candidate_count=len(row["audits"]), paid_eligible=len(choices), selected=row["best_index"],
            updates=row["updates"], wall_s=row["wall_s"], CPU_s=row["CPU_s"], counts=row["counts"])
    return dict(status="PASS", device=device, numerical_checks=terms, paid_selection=receipts,
                purpose="algebra and public selection checks on a deterministic 12×12 probe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = verify(args.device)
    payload = json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(payload,encoding="utf-8")
    print(payload,end="")


if __name__ == "__main__":
    main()
