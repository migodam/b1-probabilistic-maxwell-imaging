"""Independent complex128 audits using the original disk matrix, not auxiliary kernels."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import spsolve
import torch

from routeb_data import load_diagnostic
from routeb_operators import HERE, Disk, HelmholtzResponse, fourier, relative
from routeb_online import (
    StageContract, StageSpace, MatchedCurrent, benchmark_case, mask_groups, _tensor,
)
from routeb_diagnostics import write_json
from engine.shared import PhysicalContext, Budget, host


def whitened_value(m, j, e, case, beta, *, prior=None):
    d = np.where(case.mask, case.S@j-case.Y, 0)
    entry = j-m[:,None]*e
    val = .5*((abs(d)**2).sum(axis=0)/(abs(case.Y)**2).sum(axis=0)).sum()
    val += .5*((abs(entry/(1+beta*m[:,None]))**2).sum(axis=0)/(abs(case.B)**2).sum(axis=0)).sum()
    if prior is not None:
        val += float(prior(m))
    return val


def grad_direction(m, j, case, g_exact, jdir, mdir, beta):
    e = case.B+g_exact@j
    r = j-m[:,None]*e
    w = 1./(1+beta*m[:,None])
    a = np.maximum((abs(case.B)**2).sum(axis=0), 1e-30)
    q = w*w*r/a
    rd = np.where(case.mask, case.S@j-case.Y, 0)
    dg = case.S.conj().T@(rd/(abs(case.Y)**2).sum(axis=0))
    dj = dg+q-g_exact.conj().T@(m[:, None]*q)
    dm = -((r.conj()*(e+beta*j)).real*w**3/a).sum(axis=1)
    return np.vdot(dj, jdir).real, np.dot(dm, mdir)


def verify(case_id):
    item = load_diagnostic(case_id)
    blind = item.case
    case = benchmark_case(blind)
    disk = Disk(blind)
    rng = np.random.default_rng(20261202)
    real = rng.normal
    f = fourier(blind.side, 100)
    m = np.clip(item.early_material, blind.lower, blind.upper)
    p0 = HelmholtzResponse(blind, m, Counter())
    native = p0.background@spsolve(p0.operator, f[:, :7])
    adjoint = spsolve(p0.operator.conj().T, p0.background.conj().T@f[:, 7:14])
    p_error = relative(native-p0.apply(f[:, :7]), native)
    h_error = relative(adjoint-p0.apply(f[:, 7:14], adjoint=True), adjoint)
    grid = disk.matrix()
    green = relative(grid@f[:, :7]-blind.G.apply(f[:, :7]), grid@f[:, :7])
    context = PhysicalContext(case, device="cpu", dtype=torch.complex128, budget=Budget())
    jd, original = context._fresh_basis()
    groups = mask_groups(case, jd, original)
    analytical_jd = np.zeros_like(blind.B)
    for gr in groups:
        cols = gr.columns
        s = gr.s
        u, val, v = np.linalg.svd(s, full_matrices=False)
        k = gr.visible.shape[1]
        analytical_jd[:,cols] = v[:k].conj().T@((u[:,:k].conj().T@blind.Y[np.ix_(blind.mask[:,cols[0]],cols)])/val[:k,None])
    receiver_error = relative(analytical_jd-host(jd), analytical_jd)
    physical_j = host(jd)
    jdir = real(size=physical_j.shape)+1j*real(size=physical_j.shape)
    jdir *= np.linalg.norm(physical_j)/np.linalg.norm(jdir)
    mdir = real(size=physical_j.shape[0])
    mdir /= np.linalg.norm(mdir)
    material = .85*m+.15*(.2*blind.upper+.8*blind.lower)
    e = blind.B+grid@physical_j
    beta = 2.
    analytical, gm = grad_direction(material, physical_j, blind, grid, jdir, mdir, beta)
    eps = 8e-6
    finite_j = (whitened_value(material, physical_j+eps*jdir, e+eps*grid@jdir, blind, beta)-
                whitened_value(material, physical_j-eps*jdir, e-eps*grid@jdir, blind, beta))/(2*eps)
    finite_m = (whitened_value(material+eps*mdir, physical_j, e, blind, beta)-
                whitened_value(material-eps*mdir, physical_j, e, blind, beta))/(2*eps)
    errors = dict(original_fft_vs_dense=green, pde_identity_vs_sparse_product=p_error,
                  pde_adjoint_vs_independent_conj_transpose=h_error, receiver_JD=receiver_error,
                  material_directional_fd=abs(finite_m-gm)/max(1., abs(gm)),
                  current_directional_fd=abs(finite_j-analytical)/max(1., abs(analytical)))
    results = []
    for mode in ("hard","soft"):
        numeric_m = _tensor(material, context.device, context.real_dtype)
        native_e = context.B+context.green0.apply(jd)
        test = _tensor(jdir, context.device, context.dtype)
        variants = ("fourier_"+mode, "explicit_fourier_"+mode, "pde_"+mode, "implicit_pde_"+mode,
                    "a_metric_"+mode)
        measurement = []
        for arm in variants:
            space = StageSpace(case, groups, f, 48, 24, material=numeric_m, current=jd, field=native_e,
                               arm=arm, settings=StageContract(), device=context.device,
                               dtype=context.dtype, counts=Counter())
            try:
                solver = MatchedCurrent(space, context.green0, context.ports, context.ws)
                solver.factor_metric(numeric_m, beta)
                c = space.adjoint(test)
                projection = space.apply(c)
                dj_source = real(size=c.shape)+1j*real(size=c.shape)
                xt = _tensor(dj_source, context.device, context.dtype)
                inner_l, inner_r = np.vdot(host(space.apply(xt)), jdir), np.vdot(dj_source, host(c))
                adjoint = abs(inner_l-inner_r)/max(1., abs(inner_l))
                passed_j, passed_e, _, capture, _, pre, post, _ = solver.step(jd, native_e, numeric_m, beta)
                current, e2 = host(passed_j), host(passed_e)
                calc = whitened_value(material, current, blind.B+grid@current, blind, beta)
                line_error = abs(calc-float(post))/max(1., abs(calc))
                field_error = relative(e2-blind.B-grid@current, e2)
                fit = np.real(np.vdot(jdir, host(projection)))
                row = dict(arm=arm, adjoint=float(adjoint), line_objective_error=line_error,
                           field_transport_error=field_error, before=float(pre), after=calc,
                           descent=bool(calc <= float(pre)+1e-12), capture=float(capture),
                           current_norm=projection.norm().item(), captured_norm_sq=float(fit))
                measurement.append((row, host(projection), current))
            finally:
                space.close()
        fft, exp, pde, implicit, metric = measurement
        errors["explicit_fft_projection_"+mode] = relative(fft[1]-exp[1], exp[1])
        errors["explicit_implicit_projection_"+mode] = relative(pde[1]-implicit[1], pde[1])
        errors["explicit_fft_first_step_"+mode] = relative(fft[2]-exp[2], exp[2])
        errors["explicit_implicit_first_step_"+mode] = relative(pde[2]-implicit[2], pde[2])
        errors["positive_metric_same_projection_"+mode] = relative(exp[1]-metric[1], exp[1])
        results.extend(row for row, _, _ in measurement)
    limit = max(list(errors.values())+
                [a[k] for a in results for k in ("adjoint", "line_objective_error", "field_transport_error")])
    return dict(observation=case_id, inverse_grid=case.shape, dtype="complex128", source_masks=len(groups),
                errors=errors, comparisons=results, max_error=limit,
                passed=bool(limit < 1e-9 and all(x["descent"] for x in results)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"verification/independent_double.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    items = [verify(k) for k in ("austria_eps4_400MHz",
                                "austria_eps3p5_400MHz_limited180",
                                "fresnel_2005_FoamTwinDielTM_6GHz__interleaved")]
    write_json(args.out, dict(cases=items, passed=all(x["passed"] for x in items),
                              max_error=max(x["max_error"] for x in items)))
    print([(x["observation"], x["max_error"], x["passed"]) for x in items], flush=True)
    if not all(x["passed"] for x in items):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
