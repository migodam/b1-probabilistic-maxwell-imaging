"""Independent double-precision checks of current metrics, masks, and line steps."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import linalg
import torch

from pcie_core import CurrentStep, MetricSettings, PDEMetric, current_value_grad
from pcie_data import load_case
from pcie_restricted import RestrictedMetric
from pcie_single import HERE, geometry, load_original
from engine.va_cie import VisibleCurrentSpace
from gpu_solver import TorchGreen, TorchPorts
from large_helmholtz import _components
from part1_io import write_json
from physics_avl_cie import CurrentSpace, receiver_modes


def relative(actual, reference):
    return float(np.linalg.norm(actual-reference)/max(np.linalg.norm(reference), 1e-300))


def numerical_checks(case_id, device):
    torch.set_num_threads(1)
    source = load_original(case_id)
    case = load_case(case_id)
    counts = Counter()
    option = dict(device=device, dtype=torch.complex128)
    g = TorchGreen(source._kernel0, source.shape, counts, **option)
    ports = TorchPorts(case.S, case.Y, case.M, counts, **option)
    b = torch.as_tensor(case.B.copy(), **option)
    weights = torch.linalg.vector_norm(b, dim=0).square().reciprocal()
    side = case.side
    rng = np.random.default_rng(5307)
    m0 = np.clip(rng.normal(2, .55, side**2), 0, case.upper)
    middle = ((case.centers-case.centers.mean(0))/case.roi_L)
    m0 *= (middle**2).sum(axis=1) < .12
    m = torch.as_tensor(m0, device=device)
    beta = 3.
    gt = case.G.dense_matrix()
    l0, lm = _components(case.shape, m0, case.k, case.roi_L, case.radius, 4)
    clear, lossy = l0.toarray(), lm.toarray()
    fd = linalg.solve(clear.T, lossy.T, check_finite=False).T
    pinv = linalg.solve(lossy.T, clear.T, check_finite=False).T
    wt = (m0+1./beta)**-2
    hfd_state = fd.conj().T@(wt[:, None]*fd)
    j0 = rng.standard_normal(case.B.shape)+1j*rng.standard_normal(case.B.shape)
    d0 = rng.standard_normal(case.B.shape)+1j*rng.standard_normal(case.B.shape)
    raw = torch.as_tensor(d0, **option)
    pde = PDEMetric(geometry(source), ports, weights, counts, MetricSettings("woodbury"))
    pde.update(m, beta)
    p = pde.engine.precondition(raw).cpu().numpy()
    ph = pde.engine.precondition(raw, adjoint=True).cpu().numpy()
    wood = pde.apply(raw).cpu().numpy()
    ws = weights.cpu().numpy()
    wd = ports.wd.cpu().numpy()
    reference = []
    for tx in range(case.ns):
        s = case.S[case.M[:, tx]]
        h = ws[tx]*hfd_state+wd[tx]*(s.conj().T@s)
        reference.append(linalg.solve(h, d0[:, tx], assume_a="pos", check_finite=False))
    report = dict(P_forward=relative(p, pinv@d0), P_adjoint=relative(ph, pinv.conj().T@d0),
                  woodbury_all_masked_source_actions=relative(wood, np.stack(reference, axis=1)))
    pde.close()
    jt = torch.as_tensor(j0, **option)
    et = b+g.apply(jt)
    _, gradient, _ = current_value_grad(jt, et, m, beta, weights, g, ports)

    def exact_value(j):
        z = j-m0[:, None]*(case.B+gt@j)
        d = np.where(case.M, case.S@j-case.Y, 0)
        return .5*(np.sum(ws*(wt[:, None]*abs(z)**2).sum(0))+np.sum(wd*(abs(d)**2).sum(0)))

    h = .001
    exact_grad = (exact_value(j0+h*d0)-exact_value(j0-h*d0))/(2*h)
    measured = float((gradient.conj()*raw).sum().real)
    report["current_directional_FD"] = abs(exact_grad-measured)/max(abs(measured), 1.)
    determine, groups = receiver_modes(source, 5, counts)
    for mode in ("hard", "soft"):
        setup = dict(counts=counts, **option)
        space = (CurrentSpace(case.shape, 3, groups, coefficient=True, **setup)
                 if mode == "hard" else VisibleCurrentSpace(case.shape, 3, groups, **setup))
        rows = len(space.frequencies)+getattr(space, "n_eta", 0)
        coeff = torch.as_tensor(rng.standard_normal((rows, case.ns))+
                                1j*rng.standard_normal((rows, case.ns)), **option)
        model = RestrictedMetric(geometry(source), g, ports, weights, counts,
                                 MetricSettings("restricted_exact", restricted_work=180_000_000))
        want = space.apply(coeff).cpu().numpy()
        model.apply_coeff(space, space.adjoint(raw), m, beta, 1)
        actual = np.zeros_like(want)
        for piece in model.blocks:
            tx = piece["sources"]
            t = piece["synthesis"]
            selected = coeff[:t.shape[1]].index_select(1, tx)
            actual[:, tx.cpu().numpy()] = (t@selected).cpu().numpy()
        report[mode+"_native_basis_match"] = relative(actual, want)
        model.close()
        baseline = CurrentStep(g, ports, weights, geometry(source), counts, MetricSettings())
        metric = CurrentStep(g, ports, weights, geometry(source), counts,
                             MetricSettings("restricted", augmented_every=8))
        init = torch.as_tensor(determine.copy(), **option)+space.apply(coeff)
        e = b+g.apply(init)
        a = baseline.step(init, e, m, beta, space)[0]
        z = metric.step(init, e, m, beta, space)[0]
        j_init, j_line, j_two = (x.cpu().numpy() for x in (init, a, z))
        fa, f0, f2 = exact_value(j_line), exact_value(j_init), exact_value(j_two)
        report[mode+"_augmented_line_relative_gain"] = float((fa-f2)/max(abs(f0-fa), 1e-300))
        if f2 > fa+1e-11*max(1.,fa):
            raise AssertionError((mode, fa, f2))
        if mode == "hard":
            errors = [np.linalg.norm(v.conj().T@(j_two-j_init)[:, columns])
                      for columns, v in groups]
            report["hard_visible_relative_leak"] = float(max(errors)/np.linalg.norm(j_two-j_init))
        baseline.close()
        metric.close()
    errors = [value for key, value in report.items() if not key.endswith("_gain")]
    if max(errors) >= 1e-9:
        raise AssertionError(report)
    return dict(observation=case_id, device=device, dtype="complex128",
                tested_masks=len({column.tobytes() for column in case.M.T}),
                sources=case.ns, observation_shape=list(case.Y.shape), max_relative_error=max(errors),
                errors=report, counted_actions=dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"verification/current_math_fp64.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--case", default="fresnel_2001_dielTM_dec8f_2GHz__continuous")
    args = parser.parse_args()
    receipt = numerical_checks(args.case, args.device)
    write_json(args.output, receipt)
    print(receipt["max_relative_error"], receipt["tested_masks"])
