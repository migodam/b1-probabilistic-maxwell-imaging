"""Causal engine checks using new numerical probes and online arrays only."""
from __future__ import annotations

from collections import Counter
import json

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import solve
from scipy.special import hankel1
import torch

from .shared import Budget, host, run_budgeted
from .va_cie import ARMS, SOFT_ARMS, VisibleCurrentSpace, _run, run_timed

from campaign_inputs import _kernel, _make_case, load_case
from physics_avl_cie import Budget as ArchiveBudget, CurrentSpace, PhysicalContext
from synthetic_forward import make_acquisition


def probe_case():
    rng = np.random.default_rng(20261201)
    b, s, mask, centers, radius, k0 = make_acquisition(
        12, 1.37, "missing", rng, tx=4, rx=16,
    )
    current = rng.normal(size=b.shape) + 1j * rng.normal(size=b.shape)
    y = np.where(mask, s @ current, 0)
    return _make_case("numerical_probe", "numerical_probe", "verification", "verification",
                      b, s, y, centers, (12, 12), radius, k0, mask=mask)


def quadrature_green(k, radius, distance):
    angular_nodes = 2 * np.pi * np.arange(256) / 256
    cosines = np.cos(angular_nodes)

    def integrand(rho):
        to_cell = np.sqrt(distance**2 + rho**2 - 2 * distance * rho * cosines)
        return rho * np.mean(hankel1(0, k * to_cell))

    integral, _ = quad_vec(integrand, 0.0, radius, epsabs=1e-12)
    return 0.5j * np.pi * k**2 * integral


def check_green(case):
    side = case.shape[0]
    offset = np.linalg.norm(case.centers[side + 2] - case.centers[0])
    errors = []
    for alpha in (0.0, 0.41, 1.64):
        k = case.k0 + 1j * alpha
        kernel = _kernel(case.centers, case.shape, case.radius, k)
        for index, distance in (((0, 0), 0), ((1, 2), offset)):
            integrated = quadrature_green(k, case.radius, distance)
            errors.append(abs(kernel[index] - integrated))
    assert max(errors) < 2e-12
    return max(errors)


def check_coordinates(case, device):
    context = PhysicalContext(case, device=device, dtype=torch.complex128)
    _, groups = context._fresh_basis()
    hard = CurrentSpace(case.shape, 4, groups, coefficient=True, device=device,
                        dtype=context.dtype, counts=Counter())
    soft = VisibleCurrentSpace(case.shape, 4, groups, device=device, dtype=context.dtype,
                               counts=Counter())
    rng = np.random.default_rng(810)

    def tensor(shape):
        value = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        return torch.as_tensor(value, dtype=context.dtype, device=device)

    gamma = tensor((soft.n_gamma, case.ns))
    eta = tensor((soft.n_eta, case.ns))
    coef = torch.cat((gamma, eta), dim=0)
    field = tensor(case.B.shape)
    locked = torch.cat((gamma, torch.zeros_like(eta)), dim=0)
    assert torch.equal(soft.apply(locked), hard.apply(gamma))
    assert torch.equal(soft.adjoint(field)[:soft.n_gamma], hard.adjoint(field))
    inner_difference = (torch.vdot(soft.apply(coef).reshape(-1), field.reshape(-1)) -
                        torch.vdot(coef.reshape(-1), soft.adjoint(field).reshape(-1)))
    assert abs(complex(inner_difference)) < 2e-12
    for cols, basis in groups:
        difference = host(soft.apply(coef) - hard.apply(gamma))
        visible = basis @ host(eta[:basis.shape[1]])[:, cols]
        np.testing.assert_allclose(difference[:, cols], visible, rtol=1e-13, atol=1e-13)
    enlarged = VisibleCurrentSpace(case.shape, 6, groups, device=device, dtype=context.dtype,
                                   counts=Counter())
    np.testing.assert_allclose(host(enlarged.apply(enlarged.transport(coef, soft))),
                               host(soft.apply(coef)), rtol=1e-13, atol=1e-13)
    return float(abs(complex(inner_difference)))


def dense_origin_green(case):
    rows, cols = np.indices(case.shape).reshape(2, -1)
    deltas_y = rows[:, None] - rows[None, :]
    deltas_x = cols[:, None] - cols[None, :]
    return case._kernel0[deltas_y, deltas_x]


def check_paid_candidates(case, results):
    green = dense_origin_green(case)
    eye = np.eye(case.n)
    errors = []
    for prediction, receipt, trace in results.values():
        assert np.all(np.diff(trace["candidate_step"]) > 0)
        assert np.all(np.diff(trace["candidate_wall_s"]) > 0)
        assert receipt["wall_s"] >= trace["candidate_wall_s"][-1]
        assert len(trace["update_step"]) == receipt["updates"]
        feasible = []
        for i, (row, chi) in enumerate(zip(receipt["audits"], trace["candidate_chi"], strict=True)):
            assert row["qualified"]
            assert row["candidate_index"] == i and row["step"] == trace["candidate_step"][i]
            current = solve(eye - chi[:, None] * green, chi[:, None] * case.B)
            port = np.where(case.mask, case.S @ current, 0)
            rel = np.linalg.norm(port - case.Y) / np.linalg.norm(case.Y)
            phi = 0.5 * rel**2 + case.reg.evaluate(chi)[0]
            feasible.append(phi)
            errors.append(abs(phi - row["phi"]))
            np.testing.assert_allclose(trace["candidate_training_prediction"][i], port,
                                       rtol=3e-7, atol=1e-7)
        best = int(np.argmin(feasible))
        assert receipt["best_index"] == best
        np.testing.assert_array_equal(prediction, trace["candidate_chi"][best])
    assert max(errors) < 1e-8
    return max(errors)


def check_trajectory(case, device):
    budget = Budget(per_stage=12, audit_stride=6, use_graph=torch.device(device).type == "cuda")
    kwargs = dict(device=device, dtype=torch.complex128, budget=budget)
    archive_kwargs = dict(kwargs, budget=ArchiveBudget(per_stage=budget.per_stage,
                          audit_stride=budget.audit_stride, use_graph=budget.use_graph))
    arms = {arm: run_timed(case, arm, alpha0=0.0, **kwargs) for arm in ARMS}
    for hard, shifted in (("hard_cie", "vl_hard_cie"), ("soft_cie", "vl_soft_cie")):
        for key in ("candidate_chi", "candidate_training_prediction", "coeff_delta"):
            np.testing.assert_array_equal(arms[hard][2][key], arms[shifted][2][key])
        assert arms[hard][1]["best_step"] == arms[shifted][1]["best_step"]
    for arm in ("hard_cie", "soft_cie"):
        reference = PhysicalContext(case, **archive_kwargs).run(arm)
        if arm in SOFT_ARMS:
            def old_soft(context, ledger):
                return _run(context, ledger, arm, 0.0, historical_soft=True)
            replay = run_budgeted(case, "archived_soft_reference", old_soft, **kwargs)
        else:
            replay = arms[arm]
        np.testing.assert_array_equal(host(reference["material_final"]), replay[2]["material_final"])
        np.testing.assert_array_equal(host(reference["material"]), replay[0])
    for arm in ("vl_hard_cie", "vl_soft_cie"):
        shifted = run_timed(case, arm, alpha0=1.60, **kwargs)
        assert shifted[1]["planned_alpha"] == [1.60, 0.40, 0.0]
        assert not np.array_equal(shifted[2]["material_final"], arms[arm][2]["material_final"])
        arms[arm] = shifted
    return check_paid_candidates(case, arms)


def check_public_limits():
    observation_ids = (
        "r13_fresh_0000",
        "r14_new_0000",
        "s2d_001__pw360_10x20",
        "austria_eps7_400MHz",
        "FoamTwinDielTM_8GHz_13tx",
        "fresnel_2005_FoamTwinDielTM_8GHz__continuous",
        "fresnel_2001_dielTM_dec8f_2GHz__continuous",
    )
    errors = {}
    for obs in observation_ids:
        case = load_case(obs)
        analytic = _kernel(case.centers, case.shape, case.radius, case.k0)
        errors[obs] = float(np.linalg.norm(case._kernel0 - analytic) / np.linalg.norm(case._kernel0))
    assert max(errors.values()) < 1e-12
    return errors


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-online-archive", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    case = probe_case()
    result = dict(
        device=args.device,
        complex_kernel_quadrature_max_abs=check_green(case),
        extended_coordinates_adjoint_abs=check_coordinates(case, args.device),
        candidate_phi_max_abs=check_trajectory(case, args.device),
        zero_alpha_bitwise_pairs=True,
        eta_lock_bitwise_apply_adjoint=True,
        archived_lossless_hard_and_soft_bitwise=True,
    )
    if not args.skip_online_archive:
        result["public_archive_analytic_limit_rel"] = check_public_limits()
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
