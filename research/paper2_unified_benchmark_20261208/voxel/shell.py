"""Matched 3-D voxel DBIM–LM/TV and FFT-CIE-I on loaded shell power waves."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

import cupy as cp
import numpy as np

from cie3d import CIEBlock, PAPER_HOLLOW_STAGES, solve_cie3d
from fresnel_dbim import _cg
from gpu_backend import VectorBackend
from kernel3 import Kernel3
from shell_contract import (CUBE_HALF, FIT, HELD, K, atomic_json, atomic_npz,
                            group_geometry, polar_modes, read_packet)
from vector_data import PORT_SCALE, reference_impedance
from tv import SmoothedTV


ARMS = ("dbim_tv24", "cie24", "born24")


class TimeLimit(Exception):
    pass


class Ports:
    def __init__(self, name, ratio, directions, points, n, backends):
        tx, pol = polar_modes(directions)
        k = K * ratio
        self.name, self.n, self.ratio, self.backends = name, n, ratio, backends
        self.k = k
        phase = cp.exp(1j * k * (cp.asarray(tx, dtype=cp.float32) @ points.T))
        incident = phase[:, None, :] * cp.asarray(pol, dtype=cp.float32)[:, :, None]
        self.incident = incident.reshape(len(tx), 3, n, n, n)
        self.ids = tuple((name, i) for i in range(len(tx)))
        self.size = len(tx)
        self.triangle = np.triu_indices(self.size)
        self.eyes = cp.eye(self.size, dtype=cp.complex128)
        self.background = cp.asarray(reference_impedance(self.size))
        self.scale = k**2 / (4*np.pi) * (2*CUBE_HALF / n)**3

    def backend(self):
        if self.ratio not in self.backends:
            kernel = Kernel3(self.n, side=2*CUBE_HALF, k=self.k)
            self.backends[self.ratio] = VectorBackend(kernel, width=8, method="jacobi_fast",
                                                      residual_refinement=True)
        return self.backends[self.ratio]

    def state(self, contrast, born=False):
        if born or not bool(cp.any(contrast)):
            state, current, defect = self.incident, self.incident * contrast, 0.
        else:
            physical = self.backend().solve(contrast, self.incident, mode_ids=self.ids)
            state, current = physical.total, physical.current
            defect = float(np.max(physical.original_residual))
            if not np.isfinite(defect) or defect > 1e-5:
                raise ArithmeticError(f"{self.name}: maximum original VIE residual {defect:.5g}")
        s = self.scale * self.incident.reshape(self.size, -1) @ current.reshape(self.size, -1).T
        right = cp.linalg.inv(self.eyes + self.background + PORT_SCALE * (s+s.T)/2)
        raw = self.eyes - 2 * right
        return raw[self.triangle], state, right, defect

    def tangent(self, field, right, increment):
        u = field.reshape(self.size, -1)
        v = (field * increment).reshape(self.size, -1)
        z = self.scale * (u @ v.T)
        w = (2 * PORT_SCALE) * right @ ((z+z.T)/2) @ right
        return w[self.triangle]

    def adjoint(self, field, right, residual):
        r = cp.zeros_like(right)
        r[self.triangle] = residual
        z = (2 * PORT_SCALE * self.scale) * (right.conj().T @ r @ right.conj().T)
        z = cp.asarray((z+z.T)/2, dtype=field.dtype)
        flat = field.conj().reshape(self.size, -1)
        pulled = (flat * (z @ flat)).sum(axis=0)
        return pulled.reshape((3,self.n,self.n,self.n)).sum(axis=0)

    def cie_block(self, raw):
        raw_matrix = cp.empty_like(self.eyes)
        raw_matrix[self.triangle] = raw_matrix[(self.triangle[1],self.triangle[0])] = raw
        source_field = (2 * cp.linalg.inv(self.eyes-raw_matrix) - self.eyes - self.background) / PORT_SCALE
        incident = self.incident.transpose(0, 2, 3, 4, 1).reshape(self.size, -1)
        observed = source_field.astype(cp.complex64)
        backend = self.backend()

        def green(columns, adjoint=False):
            grid = columns.T.reshape(self.size,self.n,self.n,self.n,3).transpose(0,4,1,2,3)
            propagated = backend.greengrid(grid, adjoint=adjoint)
            return propagated.transpose(0, 2, 3, 4, 1).reshape(self.size,-1).T

        return CIEBlock(incident.T, observed, self.scale*incident, green,
                        lambda columns: green(columns, adjoint=True), label=self.name)


def contrast(material):
    return material[0] + 1j*material[1]


def as_material(value):
    return cp.stack((value.real, value.imag)).astype(cp.float32)


def prepare(n):
    q = ((cp.arange(n, dtype=cp.float32)+.5)/n*2-1)*CUBE_HALF
    points = cp.stack(cp.meshgrid(q,q,q,indexing="ij"),axis=-1).reshape(-1,3)
    backends = {}
    return points, backends


def fit_dbim(ports, observed, n, deadline, checkpoints, high_box, born, initial=None, max_steps=200):
    """Reciprocal exact VIE field updates or a common raw readout of frozen Born fields."""
    prior = SmoothedTV(cp,n)
    material = cp.zeros((2,n,n,n), dtype=cp.float32)
    differences = [y-p.state(contrast(material),born)[0] for p,y in zip(ports,observed,strict=True)]
    scale = float(cp.sqrt(sum(cp.vdot(d,d).real for d in differences)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite raw scattering perturbation")
    history = []
    damping = None
    if initial is not None:
        material = as_material(cp.asarray(initial-1.))
        if material.shape != (2,n,n,n) or not bool(cp.all(cp.isfinite(material) & (material >= 0)
                                                          & (material <= high_box))):
            raise ValueError("Frozen continuation material is outside the original box")

    def evaluate(candidate):
        states, residual = [], []
        for p,y in zip(ports,observed,strict=True):
            if perf_counter() >= deadline:
                raise TimeLimit
            raw, field, right, defect = p.state(contrast(candidate), born)
            states.append((field,right,defect))
            residual.append((raw-y)/scale)
        squared = sum(float(cp.vdot(r,r).real) for r in residual)
        return .5*squared+prior.energy(candidate), np.sqrt(squared), states, residual

    value, error, states, residual = evaluate(material)
    checkpoints(material, error, 0, states)
    try:
        for step in range(1,max_steps+1):
            gradient, regularized_normal = prior.linearize(material)
            for p, (field,right,_), r in zip(ports,states,residual,strict=True):
                gradient += as_material(p.adjoint(field,right,r/scale))
            free = ((material > 0) | (gradient < 0)) & ((material < high_box) | (gradient > 0))
            rhs = -gradient * free
            energy = float(cp.vdot(rhs,rhs).real)
            if energy <= np.finfo(np.float32).tiny:
                return history, "active_set_stationary"

            def normal(direction):
                if perf_counter() >= deadline:
                    raise TimeLimit
                result = regularized_normal(direction)
                d = contrast(direction)
                for p,(field,right,_) in zip(ports,states,strict=True):
                    result += as_material(p.adjoint(field,right,p.tangent(field,right,d)/scale**2))
                return result*free

            if damping is None:
                damping = .05 * max(float(cp.vdot(rhs,normal(rhs)).real)/energy,1e-8)
            for trial in range(5):
                direction, its, ratio = _cg(cp, lambda p: normal(p)+damping*p, rhs, 10, .10)
                candidate = cp.clip(material+direction,0,high_box)
                event = {"step":step,"trial":trial,"damping":damping,"cg_steps":its,"cg_residual":ratio}
                try:
                    next_value,next_error,next_states,next_residual = evaluate(candidate)
                except ArithmeticError as exc:
                    next_value = np.inf
                    event["state_error"] = str(exc)
                keep = perf_counter() < deadline and next_value < value
                event["accepted"] = bool(keep)
                history.append(event)
                if keep:
                    material,value,states,residual = candidate,next_value,next_states,next_residual
                    checkpoints(material,next_error,step,states)
                    damping *= .5
                    break
                damping *= 4.
            else:
                return history,"no_audited_lm_decrease"
    except TimeLimit:
        return history,"wall_limit"
    return history,"iteration_limit"


def fit_cie(ports, observed, n, deadline, checkpoints, sigma, high_box):
    """De-embed the same loaded waves for the paper's linear data equation."""
    blocks = [p.cie_block(y) for p,y in zip(ports,observed,strict=True)]
    empty = cp.zeros((n,n,n),dtype=cp.complex64)
    norm = float(cp.sqrt(sum(cp.linalg.norm(y-p.state(empty)[0])**2
                            for p,y in zip(ports,observed,strict=True))))
    noise_rel = min(.20,sigma*np.sqrt(sum(len(y) for y in observed))/norm)
    best = norm
    checkpoints(as_material(empty),1.,0,())
    audits = []

    def audit(value,event):
        nonlocal best
        step = event["step"]
        if step not in (1,2,3,5) and step%5:
            return
        if perf_counter() >= deadline:
            return
        started = perf_counter()
        try:
            states = [p.state(value.reshape(n,n,n)) for p in ports]
        except ArithmeticError as exc:
            audits.append({"step":step,"rejected":str(exc),"audit_s":perf_counter()-started})
            return
        error = float(cp.sqrt(sum(cp.linalg.norm(z[0]-y)**2 for z,y in zip(states,observed,strict=True))))
        paid = perf_counter() <= deadline
        kept = error < best and paid
        audits.append({"step":step,"fit_contrast_wave_relative_l2":error/norm,"accepted":kept,
                       "audit_s":perf_counter()-started,"completed_in_budget":paid})
        if kept:
            checkpoints(as_material(value.reshape(n,n,n)),error/norm,step,[z[1:] for z in states])
            best = error

    result = solve_cie3d(blocks,(n,n,n),xp=cp,stages=PAPER_HOLLOW_STAGES,
                         bounds=((0.,float(high_box[0,0,0,0])),(0.,float(high_box[1,0,0,0]))),
                         noise_relative=noise_rel,wall_seconds=max(.001,deadline-perf_counter()),
                         host_coefficients=True,return_currents=False,on_iterate=audit)
    result.pop("auxiliary_currents")
    result.pop("contrast")
    return {"cie":result,"audits":audits,"design_noise_relative":noise_rel},result["stop"]


def run(args):
    device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if "T4" not in device:
        raise RuntimeError("Shell voxel benchmarking requires Colab Tesla T4")
    legal = read_packet(args.online)
    identity = str(legal["identity"])
    root = args.out / identity / args.arm
    short = args.prefix_seconds
    limits = sorted(set(x for x in (short, args.budget) if x > 0))
    if not limits or limits[-1] != args.budget:
        raise ValueError("Prefix must be inside the selected wall budget")
    if all((root / f"budget{b:g}" / "SEALED.json").exists() for b in limits):
        return
    root.mkdir(parents=True,exist_ok=True)
    n = 24
    started = perf_counter()
    initial, prepaid, continuation = None, 0., None
    if args.start_material:
        if args.arm!="dbim_tv24" or short:
            raise ValueError("A paid material continuation uses DBIM–TV and one final budget")
        with np.load(args.start_material,allow_pickle=False) as packet:
            if str(packet["identity"])!=identity or str(packet["arm"])!="dbim_tv24_210s":
                raise ValueError("Continuation must start at the same observation's sealed 210-second arm")
            initial,prepaid = packet["epsilon"],float(packet["fit_seconds"])
        continuation = json.loads((args.start_material.parent/"SEALED.json").read_text())
        if continuation["fit_seconds"] != prepaid or not 0. <= prepaid < args.budget:
            raise ValueError("Continuation requires the original paid fit cost")
    points, backend = prepare(n)
    fit_ports = [Ports(g,*group_geometry(legal,g),points,n,backend) for g in FIT]
    v = [cp.asarray(legal[g+"_obs"]) for g in FIT]
    sigma = float(legal["sigma"])
    high_box = cp.asarray([11.,.45],dtype=cp.float32)[:,None,None,None]
    best = {}

    def checkpoints(material,error,step,states):
        cp.cuda.get_current_stream().synchronize()
        elapsed = prepaid+perf_counter()-started
        row = {"elapsed_s":elapsed,"step":step,"fit_contrast_wave_rel_l2":float(error),
               "original_vie_residual_max":max(((s[-1]) for s in states),default=0.)}
        if not any(elapsed <= b for b in limits):
            return
        print(json.dumps({"kind":"checkpoint","identity":identity,"arm":args.arm,**row}),flush=True)
        candidate = 1 + cp.asnumpy(contrast(material))
        for b in limits:
            if elapsed <= b:
                best[b] = (candidate,row)
                atomic_npz(root/f"budget{b:g}"/"candidate_checkpoint.npz",epsilon=candidate,identity=identity)
                atomic_json(root/f"budget{b:g}"/"checkpoint.json",row)

    if args.arm == "cie24":
        history, stop = fit_cie(fit_ports,v,n,started+args.budget,checkpoints,sigma,high_box)
    else:
        history, stop = fit_dbim(fit_ports,v,n,started+args.budget-prepaid,checkpoints,high_box,
                                 args.arm=="born24",initial=initial,max_steps=args.max_steps)
    elapsed = prepaid+perf_counter()-started
    fit_counts = {str(k): value.stats() for k,value in backend.items()}
    sealed_materials = {}
    for b, (epsilon, checkpoint) in best.items():
        directory = root / f"budget{b:g}"
        arm = f"{args.arm}_{b:g}s"
        spent = min(elapsed, b) if b < args.budget else elapsed
        header = {"identity":identity,"arm":arm,"device":device,"fit_budget_s":b,"fit_seconds":spent,
                  "last_audited_prefix_s":checkpoint["elapsed_s"],"fit_checkpoint":checkpoint,
                  "fit_stop":stop if elapsed <= b else "budget_prefix",
                  "fit_mvp_ledger_total_trajectory":fit_counts,"trajectory_fit_s":elapsed,
                  "initial_fit_s_paid":prepaid,"geometry_n":n,"physical_width_lambda":2*CUBE_HALF}
        if continuation:
            header["continued_from_fit_receipt"] = continuation
        atomic_npz(directory/"material.npz",epsilon=epsilon,identity=identity,arm=arm,fit_seconds=spent)
        atomic_json(directory/"material_seal.json",header)
        sealed_materials[b] = directory, arm, header, epsilon
    query = read_packet(args.query,kind="query")
    if str(query["identity"]) != identity:
        raise ValueError("Training and query refer to different specimens")
    hold_ports = [Ports(g,*group_geometry(query,g),points,n,backend) for g in HELD]
    for directory, arm, header, epsilon in sealed_materials.values():
        begin = perf_counter()
        candidate = cp.asarray(epsilon-1.)
        wave, residuals = {}, {}
        try:
            for p in (*fit_ports,*hold_ports):
                measurement, _, _, residuals[p.name] = p.state(candidate)
                wave[p.name] = cp.asnumpy(measurement)
        except ArithmeticError as exc:
            atomic_json(directory/"prediction_failure.json",{**header,"error":str(exc),"history":history})
            continue
        readout = perf_counter()-begin
        atomic_npz(directory/"predictions.npz",**wave,identity=identity,arm=arm,readout_seconds=readout)
        atomic_json(directory/"SEALED.json",{**header,"fit_history":history,"readout_s":readout,
                                             "raw_state_residual_max":max(residuals.values()),
                                             "state_residuals":residuals})
        print(json.dumps({"kind":"sealed",**header,"readout_s":readout}),flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--online",type=Path,required=True)
    parser.add_argument("--query",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--arm",choices=ARMS,required=True)
    parser.add_argument("--budget",type=float,default=210.)
    parser.add_argument("--prefix-seconds",type=float,default=0.)
    parser.add_argument("--start-material",type=Path)
    parser.add_argument("--max-steps",type=int,default=200)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
