"""Untrained residual U-Net modules and a lossless-audited inference entry point."""
from __future__ import annotations

import json
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from physics_avl_cie import Budget, PhysicalContext
from gpu_solver import PhysicalSolveError
from repair_dr import UNIFIED_ARMS,open_unified_context,run_unified_context

PHYSICS_STEPS = (30, 15, 15)
POLISH_STEPS = (12,)
CONTRAST_SCALE = 20.


class ConvPair(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1),
            nn.GroupNorm(4, outputs),
            nn.SiLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1),
            nn.GroupNorm(4, outputs),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.layers(x)


class ResidualUNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.enc = ConvPair(3, width)
        self.mid = ConvPair(width,2*width)
        self.low = ConvPair(2*width,4*width)
        self.up_mid = ConvPair(6*width,2*width)
        self.up_hi = ConvPair(3*width,width)
        self.readout = nn.Conv2d(width,1,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self,x):
        high = self.enc(x)
        mid = self.mid(F.avg_pool2d(high,2,ceil_mode=True))
        low = self.low(F.avg_pool2d(mid,2,ceil_mode=True))
        mixed = self.up_mid(torch.cat((mid, F.interpolate(low,size=mid.shape[-2:],
                                                          mode="bilinear",align_corners=False)),dim=1))
        hi = self.up_hi(torch.cat((high,F.interpolate(mixed,size=high.shape[-2:],
                                                      mode="bilinear",align_corners=False)),dim=1))
        return .5*torch.tanh(self.readout(hi))


class CascadeResidualNet(nn.Module):
    """Exactly the same two subnetworks are trained in each learned arm."""
    def __init__(self):
        super().__init__()
        self.first = ResidualUNet()
        self.second = ResidualUNet()

    def nonalternating(self, features, lower=0., upper=1.):
        shape = torch.clamp(features[:,0:1]+self.first(features),lower,upper)
        updated = torch.cat((shape, features[:,1:]),dim=1)
        return torch.clamp(shape+self.second(updated), lower,upper)


def _tensor_image(value, shape):
    return value.reshape(1,1,*shape).float()


@torch.no_grad()
def physical_features(context, material, *, direct_adjoint=False):
    """Three publicly computable scalars per pixel, independent of channel count."""
    force_dense=direct_adjoint and context.case.n<=1500
    solved=context.lossless_audit(material,gradient=True,regularize=False,force_dense=force_dense)
    mat = _tensor_image(material / CONTRAST_SCALE,context.case.shape)
    gradient = solved["gradient"]
    tiny = torch.finfo(gradient.dtype).tiny
    gradient = _tensor_image(gradient/torch.linalg.vector_norm(gradient).clamp_min(tiny),
                             context.case.shape)
    incident = context.B
    internal = incident + context.green0.apply(solved["current"].to(context.dtype))
    field = (internal.abs().square().sum(dim=1) /
             incident.abs().square().sum(dim=1).clamp_min(tiny)).sqrt()
    return torch.cat((mat,gradient,_tensor_image(field,context.case.shape)),dim=1)


@torch.no_grad()
def bp_features(context, material):
    """BP-only control inputs: material image, quadrature, and current amplitude."""
    back = context.ports.adjoint(context.ports.Y)
    syn = context.ports.apply(back)
    tiny = torch.finfo(back.real.dtype).tiny
    gain = back.abs().square().sum(dim=0)/syn.abs().square().sum(dim=0).clamp_min(tiny)
    current = back*gain
    ratio = ((context.B.conj()*current)*context.ws).sum(dim=1)/(
        context.B.abs().square()*context.ws).sum(dim=1).clamp_min(tiny)
    shape = context.case.shape
    return torch.cat((_tensor_image(material/CONTRAST_SCALE,shape),
                      _tensor_image(ratio.imag/CONTRAST_SCALE,shape),
                      _tensor_image(ratio.abs()/CONTRAST_SCALE,shape)),dim=1)


def material_proposal(model, features, context):
    normalized = features[:,0:1]+model(features)
    return (CONTRAST_SCALE*normalized).reshape(-1).to(context.real_dtype).clamp(
        context.case.lower,context.case.upper)


def neural_context(case,arm,backbone,device,dtype,gamma):
    device=torch.device(device)
    budget=Budget(per_stage=20,audit_stride=20,gamma=gamma,use_graph=device.type=="cuda")
    if arm=="avl_cie_net":
        return open_unified_context(case,backbone,device=device,dtype=dtype,budget=budget)
    return PhysicalContext(case,device=device,dtype=dtype,budget=budget),None


def neural_physics(context,arm,routing):
    if arm=="avl_cie_net":
        return run_unified_context(context,routing,short_updates=sum(PHYSICS_STEPS))
    return context.run("bp" if arm=="bp_unet" else "soft_cie",steps=PHYSICS_STEPS)


def _raw_audit(context, material):
    try:
        result = context.lossless_audit(material)
    except PhysicalSolveError as error:
        return {"qualified":False,"error":str(error)}
    return dict(qualified=True, phi=float(result["objective"]),
                train_res=float(result["relative_data_residual"]),
                max_state_relres=float(result["solve"].max_relative_residual))


def run_learned_timed(case, arm, weights, *, device="cuda", dtype=torch.complex64, gamma=10.):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        first.record()
    wall0, cpu0 = perf_counter(), process_time()
    weights = weights.resolve()
    with (weights/"WEIGHTS_FROZEN.json").open() as stream:
        freeze = json.load(stream)
    backbone=freeze["physics_backbone"]
    if (arm not in freeze["learned_arms"] or gamma != freeze["gamma"] or
            backbone not in UNIFIED_ARMS):
        raise ValueError("Requested arm and physics must match the frozen networks")
    short_wall,short_cpu=perf_counter(),process_time()
    context,routing=neural_context(case,arm,backbone,device,dtype,gamma)
    with torch.no_grad():
        base=neural_physics(context,arm,routing)
        if device.type=="cuda":
            torch.cuda.synchronize(device)
        base_counts=dict(context.counts)
        short_wall,short_cpu=perf_counter()-short_wall,process_time()-short_cpu
        net = CascadeResidualNet().to(device).eval()
        checkpoint = torch.load(weights/(arm+".pt"),map_location=device,weights_only=True)
        net.load_state_dict(checkpoint)
        correction=None
        if arm == "avl_cie_net":
            f1 = physical_features(context,base["material"])
            m1 = material_proposal(net.first,f1,context)
            correction = context.run("soft_cie", initial=m1, steps=POLISH_STEPS, polish=True)
            f2 = physical_features(context,correction["material"],
                                   direct_adjoint=freeze.get("dense_second_features",False))
            raw = material_proposal(net.second,f2,context)
        else:
            features = (bp_features if arm == "bp_unet" else physical_features)(context,base["material"])
            raw = (CONTRAST_SCALE*net.nonalternating(
                features,case.lower/CONTRAST_SCALE,case.upper/CONTRAST_SCALE)).reshape(-1).to(context.real_dtype)
        raw_fit = _raw_audit(context,raw)
        if arm == "avl_cie_net":
            polished = context.run("soft_cie", initial=raw, steps=POLISH_STEPS, polish=True) if raw_fit["qualified"] else None
            candidate = raw if polished is None else polished["material"]
            out_fit = raw_fit if polished is None else {
                "qualified":True, "phi":polished["phi"],"train_res":polished["train_res"]}
        else:
            candidate, out_fit = raw, raw_fit
            polished = None
        used_nn = bool(out_fit.get("qualified") and out_fit["phi"] < base["phi"])
        material = candidate if used_nn else base["material"]
        selected = out_fit if used_nn else base
        audits=list(base["audits"])
        updates=base["updates"]
        for stage,iteration in (("middle_lossless",correction),("final_lossless",polished)):
            if iteration is not None:
                audits.extend(dict(a,step=a["step"]+updates,network_stage=stage) for a in iteration["audits"])
                updates+=iteration["updates"]
            elif stage=="final_lossless":
                audits.append(dict(raw_fit,step=updates,network_stage="raw_network"))
        best_step=base["best_step"]
        if used_nn:
            best_step=updates if polished is None else updates-polished["updates"]+polished["best_step"]
        out = dict(material=material.detach().cpu().numpy(),
                   material_final=candidate.detach().cpu().numpy(),
                   material_raw=raw.detach().cpu().numpy(),
                   material_physics_only=base["material"].detach().cpu().numpy(),
                   raw_nn_fit=raw_fit, nn_accepted=used_nn, phi=selected["phi"],
                   train_res=selected["train_res"], best_step=best_step,
                   updates=updates,audits=audits,neural_physics=backbone,optical_routing=routing,
                   short_physics_phi=base["phi"],short_physics_train_res=base["train_res"],
                   short_physics_wall_s=short_wall,short_physics_CPU_s=short_cpu,
                   short_physics_updates=base["updates"],short_physics_counts=base_counts,
                   device=str(device), dtype=str(context.dtype).removeprefix("torch."),
                   counts=dict(context.counts))
        if correction is not None:
            out.update(material_first_network=m1.detach().cpu().numpy(),
                       material_middle_physics=correction["material"].detach().cpu().numpy())
    if device.type == "cuda":
        last.record()
        torch.cuda.synchronize(device)
    out.update(wall_s=perf_counter()-wall0, CPU_s=process_time()-cpu0,
               gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
               device_interval_s=first.elapsed_time(last)/1000 if device.type=="cuda" else None,
               FFT_2D=sum(v for k,v in context.counts.items() if k.endswith("_2D_transforms")),
               LU=context.counts["LU"])
    return out
