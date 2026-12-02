"""Per-object optimization through one state and one adjoint per first derivative."""
from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.optimize import minimize
import torch

from baselines_tv import TV
from em import PhysicsError
from fields import Field, ParameterMap, Sampling


@dataclass(frozen=True)
class Design:
    field: str
    optimizer: str = "lbfgs"
    progression: bool = True
    matched: bool = False
    q: int = 1
    tv: bool = True
    fixed_trunk: bool = False


DESIGNS = {
    "rff": Design("rff"),
    "rff_fixed": Design("rff", progression=False),
    "rff_frozen": Design("rff", fixed_trunk=True, matched=True),
    "rff_no_tv": Design("rff", tv=False),
    "rff_q3": Design("rff", q=3),
    "rff_matched": Design("rff", matched=True),
    "fourier_matched": Design("fourier", matched=True),
    "pixel_tv": Design("pixel", progression=False),
    "siren": Design("siren"),
    "levelset": Design("levelset", q=3),
    "adam": Design("rff", optimizer="adam"),
    "gn": Design("rff", optimizer="gn"),
    "gn_pc": Design("rff", optimizer="gn_pc"),
}


def schedule(design, steps):
    if not design.progression:
        return [(steps, (1., 12., None))]
    cuts = [0, ceil(.08*steps), ceil(.24*steps), ceil(.48*steps), steps]
    settings = zip((0., 2/7, 4/7, 1.), (4., 7., 12., 20.), (1, 3, 5, 8))
    return [(hi-lo, (band, sharpness, cutoff if design.matched else None))
            for lo, hi, (band, sharpness, cutoff) in zip(cuts, cuts[1:], settings) if hi > lo]


def fit(name, wave, report, *, steps, seed, initial=.1):
    design = DESIGNS[name]
    device = wave.device
    field = Field(design.field, wave.chi_max, seed, initial, n=wave.n).to(device)
    mapping = ParameterMap(field, Sampling.build(wave.n, design.q, device=device),
                           fixed_trunk=design.fixed_trunk, cache_encoding=(device == "cuda"))
    penalties = TV(wave.n, weight=3e-4 if design.tv else 0.)
    vector = mapping.initial.detach().cpu().numpy().copy()
    options = {"parameters": len(vector), "q": design.q, "stages": []}
    phase_number = attempt = 0

    def audit(x, phase, algorithm_step):
        nonlocal attempt
        report.check_time()
        params = torch.as_tensor(x, dtype=torch.float64, device=device).detach().requires_grad_(True)
        material = mapping.material(params, phase)
        wave.counts["network_forward"] += 1
        stage_data = {"phase": list(phase), "stage": phase_number, "outer": algorithm_step,
                      "method": name}
        array = material.detach().cpu().numpy()
        state = report(array, attempt, vector=x, **stage_data)
        attempt += 1
        if state is None:
            return None
        return params, material, state

    def value_grad(item):
        params, material, state = item
        grad = wave.grad(state) + penalties.grad(state.m)
        gradient = torch.autograd.grad(material, params, torch.as_tensor(grad, device=params.device))[0].cpu().numpy()
        wave.counts["network_vjp"] += 1
        return wave.loss(state) + penalties.value(state.m), gradient

    def objective(x, phase, outer):
        item = audit(x, phase, outer)
        if item is None:
            return 1e6, np.zeros_like(x)
        try:
            return value_grad(item)
        except PhysicsError as error:
            report.failed_derivative(error)
            return 1e6, np.zeros_like(x)

    for phase_number, (iterations, phase) in enumerate(schedule(design, steps)):
        start = report.elapsed
        if design.optimizer == "lbfgs":
            bound = [(0., wave.chi_max)]*len(vector) if design.field == "pixel" else None
            result = minimize(objective, vector, args=(phase, None), method="L-BFGS-B", jac=True,
                              bounds=bound, options={"maxiter": iterations, "maxls": 10,
                                                     "gtol": 1e-7, "ftol": 1e-11, "maxcor": 9})
            vector = result.x
            item = {"outer": int(result.nit), "status": str(result.message)}
        elif design.optimizer == "adam":
            params = torch.nn.Parameter(torch.as_tensor(vector).clone())
            optimizer = torch.optim.Adam([params], lr=.018)
            for index in range(iterations):
                optimizer.zero_grad(set_to_none=True)
                _, grad = objective(params.detach().numpy(), phase, index)
                params.grad = torch.as_tensor(grad)
                if index+1 < iterations or phase_number < 3:
                    optimizer.step()
            vector = params.detach().numpy().copy()
            item = {"outer": iterations, "status": "stage completed"}
        else:
            vector, item = gauss_newton(vector, phase, iterations, mapping, wave, penalties,
                                        audit, value_grad,
                                        preconditioned=(design.optimizer == "gn_pc"))
        options["stages"].append({"wall_start": start, "wall_end": report.elapsed,
                                  "phase": list(phase), **item})
    return options


def gauss_newton(vector, phase, iterations, mapping, wave, tv, audit, value_grad, *, preconditioned=False):
    evaluated = audit(vector, phase, 0)
    accepted = 0
    rng = np.random.default_rng(2026120209)
    for outer in range(iterations):
        if evaluated is None:
            break
        params, material, state = evaluated
        value, grad = value_grad(evaluated)
        damping = max(1e-5, .06 * np.linalg.norm(grad))

        def material_jvp(direction):
            wave.counts["network_jvp"] += 1
            return torch.autograd.functional.jvp(
                lambda v: mapping.material(v, phase), params, torch.as_tensor(direction, device=params.device))[1].cpu().numpy()

        def curvature(direction):
            dm = material_jvp(direction)
            dy = wave.jvp(state, dm)
            vals = wave.vjp(state, dy/wave.y2) + tv.hvp(state.m, dm)
            wave.counts["network_vjp"] += 1
            map_back = torch.autograd.grad(material, params, torch.as_tensor(vals, device=params.device), retain_graph=True)[0]
            return map_back.cpu().numpy() + damping*direction

        # Restore a reverse graph after the objective's one adjoint.
        material = mapping.material(params, phase)
        wave.counts["network_forward"] += 1
        inverse_diagonal = 1.
        if preconditioned:
            diagonal = np.zeros_like(vector)
            physical_scale = np.sqrt(wave.born_diag)
            for _ in range(2):
                signs = rng.choice((-1.,1.), size=wave.size)
                probe = torch.as_tensor(signs * physical_scale, device=params.device)
                lifted = torch.autograd.grad(material, params, probe, retain_graph=True)[0]
                diagonal += lifted.cpu().numpy()**2/2
                wave.counts["network_preconditioner_vjp"] += 1
            inverse_diagonal = 1./(damping + diagonal)
        direction = np.zeros_like(vector)
        r = -grad
        z = inverse_diagonal*r
        p = z.copy()
        rr = float(r @ z)
        for _ in range(3):
            if rr < 1e-18:
                break
            hp = curvature(p)
            denom = float(p @ hp)
            if denom <= 0.:
                break
            alpha = rr / denom
            direction += alpha*p
            r -= alpha*hp
            z = inverse_diagonal*r
            next_rr = float(r @ z)
            p = z + (next_rr / rr)*p
            rr = next_rr
        update_rms = np.max(np.abs(material_jvp(direction)))
        direction *= min(1., .65/max(1e-14, update_rms))
        improvement = False
        for scale in (1., .5, .25, .125):
            candidate = vector+scale*direction
            trial = audit(candidate, phase, outer+1)
            if trial is None:
                continue
            if wave.loss(trial[2])+tv.value(trial[2].m) < value:
                vector, evaluated = candidate, trial
                accepted += 1
                improvement = True
                break
        if not improvement:
            break
    return vector, {"outer": accepted, "status": "stage complete or no decreasing trial"}
