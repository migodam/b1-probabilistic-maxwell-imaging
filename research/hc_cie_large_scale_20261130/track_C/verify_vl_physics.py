"""Independent CPU qualification on an analytic TM grid and procedural validation data."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from time import perf_counter
from copy import deepcopy
from unittest.mock import patch

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
import torch
from scipy import special
from scipy.spatial.distance import cdist

from implicit_maxwell import predict_all, solve_state, support_adjoint, support_factor
from train_current import TRAIN_ARMS, loss_terms, relative_error, training_problem
from train_data import SyntheticDataset, collate_samples, tm_kernel
from vl_current import (
    CurrentNet,
    Problem,
    current_step,
    learned_scale,
    local_features,
    material_readout,
    physical_quantities,
)

ROOT = Path(__file__).resolve().parent
SEED = 7311021
EPS = 1e-30


def rel(x, y):
    return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), EPS))


def array(x):
    return x.detach().cpu().numpy()


class Evidence:
    def __init__(self):
        self.checks = {}

    def check(self, name, error, limit, **info):
        self.checks[name] = dict(
            error=float(error),
            max_allowed=float(limit),
            passed=bool(np.isfinite(error) and error <= limit),
            **info,
        )


def fresh():
    rng = np.random.default_rng(SEED)
    side, width, k = 7, 0.55, 14.0
    h = width / side
    ax = h * (np.arange(side) + 0.5) - width / 2.0
    xx, yy = np.meshgrid(ax, ax)
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    angles = np.arange(7) * 2 * np.pi / 7 + 0.13
    B = np.exp(1j * k * (xy @ np.stack([np.cos(angles), np.sin(angles)])))
    angles = np.arange(11) * 2 * np.pi / 11 + 0.037
    xy_rx = width * np.stack([np.cos(angles), np.sin(angles)], axis=1) * 1.8
    radius = h / np.sqrt(np.pi)
    pref = 0.5j * np.pi * k * radius * special.jv(1, k * radius)
    S = pref * special.hankel1(0, k * cdist(xy_rx, xy))
    d = cdist(xy, xy)
    np.fill_diagonal(d, h)
    G = pref * special.hankel1(0, k * d)
    np.fill_diagonal(
        G, 0.5j * np.pi * k * radius * special.hankel1(1, k * radius) - 1.0
    )
    chi = 0.48 + 0.9 * np.exp(
        -((xx.ravel() - 0.04) ** 2 + (yy.ravel() + 0.03) ** 2) / 0.011
    )
    J = np.linalg.solve(np.eye(len(xy)) - chi[:, None] * G, chi[:, None] * B)
    true_y = S @ J
    noise = rng.standard_normal(true_y.shape) + 1j * rng.standard_normal(true_y.shape)
    y = true_y + 0.02 * np.linalg.norm(true_y) * noise / np.linalg.norm(noise)
    seen_tx = np.array([0, 1, 3, 5, 6])
    seen_rx = np.array([0, 1, 2, 3, 4, 6, 7, 9])
    observed = np.zeros(y.shape, bool)
    observed[np.ix_(seen_rx, seen_tx)] = (
        rng.uniform(size=(len(seen_rx), len(seen_tx))) > 0.19
    )
    source = np.ones(y.shape, bool)
    source[:, seen_tx] = False
    receiver = ~source
    receiver[seen_rx, :] = False
    missing = ~observed & ~source & ~receiver
    target = dict(
        chi=torch.tensor(chi.reshape(1, side, side)),
        B=torch.tensor(B[None]),
        S=torch.tensor(S[None]),
        Y_target=torch.tensor(y[None]),
        target_mask=torch.ones((1, *y.shape), dtype=torch.bool),
        held_source_mask=torch.tensor(source[None]),
        held_receiver_mask=torch.tensor(receiver[None]),
        missing_pair_mask=torch.tensor(missing[None]),
    )
    mask = observed[np.ix_(seen_rx, seen_tx)]
    args = (
        B[:, seen_tx],
        S[seen_rx],
        y[np.ix_(seen_rx, seen_tx)],
        mask,
        side,
        width,
        k,
    )
    return G, chi, target, args


def problem(B, S, y, mask, side, width, k):
    real_args = [
        torch.tensor([v], dtype=torch.float64)
        for v in (k * width / side, k * width, 0, 20)
    ]
    return Problem(
        *(torch.as_tensor(np.ascontiguousarray(x))[None] for x in (B, S, y, mask)),
        torch.tensor(tm_kernel(side, width, k)[None]),
        torch.tensor(tm_kernel(side, width, k + 0.9j / width)[None]),
        (side, side),
        *real_args,
        torch.zeros((1, side**2), dtype=torch.float64),
    )


def dense_derivative_tests(ev, G, truth, target, p):
    rng = np.random.default_rng(SEED + 1)
    x = 0.67 * truth + 0.09
    A = np.eye(len(x)) - x[:, None] * G
    B, S, y = [array(target[k])[0] for k in ("B", "S", "Y_target")]
    dense = np.linalg.solve(A, x[:, None] * B)
    mask = array(target["held_source_mask"])[0]
    q = torch.tensor(x[None], requires_grad=True)
    pred, reported = predict_all(q, target["B"], target["S"], p.lossless)
    err = relative_error(pred, target["Y_target"], target["held_source_mask"]).mean()
    grad = array(torch.autograd.grad(err, q)[0])[0]
    residual = np.where(mask, S @ dense - y, 0)
    residual /= np.linalg.norm(y[mask]) ** 2
    lam = np.linalg.solve(A.conj().T, 2 * S.conj().T @ residual)
    dense_grad = np.real((B + G @ dense).conj() * lam).sum(axis=1)
    ev.check(
        "held_source_adjoint_gradient_vs_independent_dense",
        rel(grad, dense_grad),
        2e-7,
        hidden_source_columns=int(mask.any(axis=0).sum()),
        used_visible_ports=False,
    )
    ev.check(
        "all_physical_fields_vs_independent_dense",
        rel(array(pred)[0], S @ dense),
        2e-8,
        original_residual_reported=float(reported.max()),
    )
    h = grad / np.linalg.norm(grad) + rng.normal(size=len(x)) * 0.01

    def value(v):
        f, _ = predict_all(torch.tensor(v[None]), target["B"], target["S"], p.lossless)
        return float(
            relative_error(f, target["Y_target"], target["held_source_mask"]).mean()
        )

    fd = []
    directional = float(h @ grad)
    for delta in (0.002, 0.0005, 0.000125):
        numeric = (value(x + delta * h) - value(x - delta * h)) / (2 * delta)
        fd.append(
            dict(
                step=delta,
                central_difference=numeric,
                relative_error=abs(numeric - directional) / abs(directional),
            )
        )
    ev.check(
        "held_source_material_gradient_central_difference",
        fd[-1]["relative_error"],
        2e-6,
        directional_derivative=directional,
        sequence=fd,
    )
    for adj in (False, True):
        rhs = rng.standard_normal((len(x), 3)) + 1j * rng.standard_normal((len(x), 3))
        rhs[:, 2] = 0
        matrix = A.conj().T if adj else A
        reference = np.linalg.solve(matrix, rhs)
        for count in (36, 0):
            state, re = solve_state(
                p.lossless,
                q.detach(),
                torch.tensor(rhs[None]),
                adjoint=adj,
                tol=3e-10,
                iters=count,
            )
            v = array(state)[0]
            relative = rel(matrix @ v, rhs)
            label = f"{'adjoint' if adj else 'forward'}_{'fallback' if count == 0 else 'iterative'}"
            ev.check(
                label + "_dense_original_residual",
                max(relative, rel(v, reference)),
                1e-8,
                independent_original_residual=relative,
                relative_solution_error=rel(v, reference),
                zero_rhs_norm=float(np.linalg.norm(v[:, 2])),
                production_max_reported=float(re.max()),
            )


def invariance_tests(ev, args, target):
    B, S, Y, mask, side, width, k = args
    rng = np.random.default_rng(SEED + 2)
    # Synthetic collate uses zero to pad absent source and receiver columns.
    B = np.pad(B, ((0, 0), (0, 1)))
    S = np.pad(S, ((0, 1), (0, 0)))
    Y = np.pad(Y, ((0, 1), (0, 1)))
    mask = np.pad(mask, ((0, 1), (0, 1)))
    r, t = rng.permutation(len(S)), rng.permutation(B.shape[1])
    p = problem(B, S, Y, mask, side, width, k)
    pq = problem(
        B[:, t],
        S[r],
        np.where(mask, Y, 1e4 + 1e4j)[np.ix_(r, t)],
        mask[np.ix_(r, t)],
        side,
        width,
        k,
    )
    x = rng.standard_normal(B.shape) + 1j * rng.standard_normal(B.shape)
    field = torch.tensor(x[None])
    vis = array(p.visibility.project(field))[0]
    for s in range(B.shape[1]):
        sub = S[mask[:, s]]
        if not len(sub):
            expected = np.zeros_like(x[:, s])
            expected_j = np.zeros_like(x[:, s])
            rank = 0
        else:
            U, sig, Vh = np.linalg.svd(sub, full_matrices=False)
            rank = int((sig >= 0.12 * sig[0]).sum())
            V = Vh[:rank].conj().T
            expected = V @ (V.conj().T @ x[:, s])
            expected_j = V @ ((U[:, :rank].conj().T @ Y[mask[:, s], s]) / sig[:rank])
        ev.check(
            f"masked_visible_independent_svd_source_{s}",
            max(
                np.linalg.norm(vis[:, s] - expected) / np.linalg.norm(x[:, s]),
                np.linalg.norm(array(p.visibility.current)[0, :, s] - expected_j)
                / max(np.linalg.norm(expected_j), 1.0),
                abs(int(p.visibility.rank[0, s]) - rank),
            ),
            2e-10,
            retained_rank=rank,
        )
    dark = x - vis
    overlap = abs(np.vdot(vis, dark)) / (np.linalg.norm(vis) * np.linalg.norm(dark))
    ev.check(
        "visible_dark_orthogonality_and_idempotence",
        max(overlap, rel(array(p.visibility.project(torch.tensor(vis[None])))[0], vis)),
        2e-10,
        normalized_complex_inner_product=float(overlap),
        masked_empty_source=True,
        masked_empty_receiver=True,
    )
    heldnet = {}
    for name in TRAIN_ARMS:
        net = CurrentNet(name, width=8).double()
        out = net(p, trace=True)
        perm = net(pq, trace=True)
        v = max(
            rel(array(out["material"]), array(perm["material"])),
            rel(array(out["current"])[:, :, t], array(perm["current"])),
            rel(array(out["data"])[:, r][:, :, t], array(perm["data"])),
        )
        ev.check(
            name + "_source_receiver_permutation_and_masked_sentinel",
            v,
            2e-8,
            actual_masked_pairs=int((~mask).sum()),
            layers=net.depth,
        )
        # The actual training held-source loss must reach the learned weights through chi.
        total, metrics, _ = loss_terms(p, out, target)
        w = net.local.conv[-1].bias
        g = torch.autograd.grad(metrics["held_source"].mean(), w)[0]
        direction = g.detach() / g.detach().norm().clamp_min(EPS)
        projected = float((g * direction).sum())
        original = w.detach().clone()
        h = 2e-5
        vals = []
        with torch.no_grad():
            for sign in (-1, 1):
                w.copy_(original + sign * h * direction)
                changed = net(p)
                _, met, _ = loss_terms(p, changed, target)
                vals.append(float(met["held_source"].mean()))
            w.copy_(original)
        finite = (vals[1] - vals[0]) / (2 * h)
        error = abs(finite - projected) / max(abs(projected), 1e-15)
        ev.check(
            name + "_training_held_source_head_derivative",
            error if projected > 1e-10 else 1.0,
            0.004,
            central_difference=finite,
            autograd=projected,
            step=h,
            loss=float(total.detach()),
        )
        heldnet[name] = float(metrics["held_source"].detach().mean())
    return heldnet


def shared_physics_step(ev, G, truth, p):
    chi = 0.67 * truth + 0.09
    beta = 0.24
    m = torch.tensor(chi[None])
    bt = torch.full_like(p.kh, beta)
    old = p.visibility.current
    wave = physical_quantities(p, old, m)
    new, _, _ = current_step(p, old, m, wave, bt, 0.56)
    B, S, Y, mask = (array(a)[0] for a in (p.B, p.S, p.Y, p.mask))
    after = array(new)[0]
    jstep = after - array(old)[0]
    E = B + G @ after
    pscale = 1 / (1 + beta * chi[:, None])

    def residual(j):
        data = np.where(mask, S @ j - Y, 0) / np.linalg.norm(Y)
        state = pscale * (j - chi[:, None] * (B + G @ j)) / np.linalg.norm(B)
        return np.concatenate((data.ravel(), state.ravel()))

    r0, r1 = residual(array(old)[0]), residual(after)
    dr = r1 - r0
    normalized_slope = abs(np.vdot(r1, dr).real) / (
        np.linalg.norm(r1) * np.linalg.norm(dr)
    )
    ev.check(
        "original_quadratic_virtual_line_minimizer",
        normalized_slope,
        1e-9,
        objective_before=float(np.vdot(r0, r0).real / 2),
        objective_after=float(np.vdot(r1, r1).real / 2),
        current_update_norm=float(np.linalg.norm(jstep)),
    )
    mf = array(material_readout(p, new, torch.tensor(E[None]), m, bt))[0]
    # Exhaust a dense mesh in the public box, independently of the readout formula.
    grid = np.linspace(0, 20, 4001)
    cost = (
        np.sum(abs(after[:, :, None] - E[:, :, None] * grid) ** 2, axis=1)
        / (1 + beta * grid) ** 2
    )
    chosen_cost = (
        np.sum(abs(after - E * mf[:, None]) ** 2, axis=1) / (1 + beta * mf) ** 2
    )
    gap = float(np.max(np.maximum(0, chosen_cost - cost.min(axis=1))))
    ev.check(
        "box_material_CIE_readout_vs_exhaustive_grid",
        gap,
        1e-11,
        grid_spacing=0.005,
        lower=float(mf.min()),
        upper=float(mf.max()),
    )


def stationarity(ev, G, chi, args):
    B, S, Y, M, side, width, k = args
    S = S.copy()
    S[1] = S[0]
    M = M.copy()
    M[:2] = True
    J = np.linalg.solve(np.eye(len(chi)) - chi[:, None] * G, chi[:, None] * B)
    for noisy in (False, True):
        measured = S @ J
        if noisy:
            # Equal and opposite noise on two identical measured rows is in ker(S*).
            u = 0.04 * np.linalg.norm(measured) / np.sqrt(2 * measured.shape[1])
            measured[0] += u
            measured[1] -= u
        p = problem(B, S, measured, M, side, width, k)
        j, m = torch.tensor(J[None]), torch.tensor(chi[None])
        beta = torch.tensor([[0.21]], dtype=m.dtype)
        wave = physical_quantities(p, j, m)
        next_j, step, back = current_step(p, j, m, wave, beta, 0.6)
        f, r, s = physical_quantities(p, next_j, m)
        _, rel_data, abs_data = local_features(
            p, m, next_j, f, r, s, step, back, beta, 0.5
        )
        gate, _ = learned_scale(p, m, next_j, f, s, step, beta, rel_data, abs_data)
        readout = material_readout(p, next_j, f, m, beta)
        maxgate = float(gate.abs().max())
        maxstep = float(step.abs().max())
        maxread = float((readout - m).abs().max())
        err = max(maxgate, maxstep, maxread)
        if noisy and float(rel_data.item()) < 0.01:
            err = 1.0
        ev.check(
            "stationary_gate_" + ("inconsistent_noisy" if noisy else "exact_clean"),
            err,
            5e-10,
            residual_abs=float(abs_data.item()),
            residual_rel=float(rel_data.item()),
            max_gate=maxgate,
            max_current_step=maxstep,
            max_material_change=maxread,
        )


def transformed_scalar_ls(problem, current, field, old, beta):
    """Counterfactual for cancellation diagnosis only; production files are untouched."""
    V = field + beta[:, :, None] * current
    denominator = V.abs().square().sum(dim=2)
    numerator = (V.conj() * current).real.sum(dim=2)
    flat = denominator == 0
    q = numerator / torch.where(flat, 1.0, denominator)
    lo = problem.lower / (1.0 + beta * problem.lower)
    hi = problem.upper / (1.0 + beta * problem.upper)
    bounded = torch.maximum(lo, torch.minimum(hi, q))
    return torch.where(flat, old, problem.box(bounded / (1.0 - beta * bounded)))


def production_batch(ev):
    ds = SyntheticDataset(ROOT / "train_data_verify", "validation", count=8, views=1)
    batch = collate_samples([ds[0]])
    p, t = training_problem(batch, "cpu")
    matching = next(i for i in range(1, len(ds)) if ds.side(i) == ds.side(0))
    p2, _ = training_problem(collate_samples([ds[matching], ds[0]]), "cpu")
    for name in TRAIN_ARMS:
        net = CurrentNet(name)
        out = net(p, trace=True)
        loss, metrics, res = loss_terms(p, out, t)
        gradients = torch.autograd.grad(
            metrics["held_source"].mean(), tuple(net.parameters())
        )
        gr = float(torch.sqrt(sum(v.square().sum() for v in gradients)))
        rr = float(res.detach())
        ok = bool(torch.isfinite(loss)) and np.isfinite(gr) and gr > 1e-9
        ev.check(
            name + "_production_fp32_synthetic_example",
            rr if ok else 1.0,
            6.1e-5,
            held_source_gradient_norm=gr,
            loss=float(loss.detach()),
            grid=list(p.shape),
            held_source_count=int(t["held_source_mask"].any(dim=1).sum()),
            total_parameter_count=sum(v.numel() for v in net.parameters()),
        )
        with torch.no_grad():
            joint = net(p2, trace=True)
        tx = out["current"].shape[-1]
        material_error = rel(array(joint["material"])[1], array(out["material"])[0])
        current_error = rel(
            array(joint["current"])[1, :, :tx], array(out["current"])[0]
        )
        batch_error = max(material_error, current_error)
        by_layer = [
            rel(array(a)[0], array(b)[1])
            for a, b in zip(
                out["material_history"], joint["material_history"], strict=True
            )
        ]
        ev.check(
            name + "_actual_procedural_ragged_batch_vs_solo",
            batch_error,
            1e-4,
            role="validation",
            first_index=matching,
            second_index=0,
            source_counts=p2.source.sum(dim=1).tolist(),
            visible_counts=p2.mask.sum(dim=(1, 2)).tolist(),
            relative_material=material_error,
            relative_current=current_error,
            material_relative_by_layer=by_layer,
            material_max_absolute=float(
                (out["material"][0] - joint["material"][1]).abs().max().detach()
            ),
        )

        def complex_double(problem):
            args = [v.to(torch.complex128) for v in (problem.B, problem.S, problem.Y)]
            return Problem(
                *args,
                problem.mask,
                problem.lossless.kernel.to(torch.complex128),
                problem.lossy.kernel.to(torch.complex128),
                problem.shape,
                *(
                    v.double()
                    for v in (
                        problem.kh,
                        problem.kL,
                        problem.lower,
                        problem.upper,
                        problem.start,
                    )
                ),
                alpha_L=problem.alpha_L,
            )

        with torch.no_grad():
            dp, dp2 = complex_double(p), complex_double(p2)
            dnet = deepcopy(net).double()
            dx, dx2 = dnet(dp, trace=True), dnet(dp2, trace=True)
        da = rel(array(dx["material"])[0], array(dx2["material"])[1])
        db = rel(array(dx["current"])[0], array(dx2["current"])[1, :, :tx])
        ev.check(
            name + "_same_ragged_batch_decomposition_fp64",
            max(da, db),
            1e-8,
            material_relative_by_layer=[
                rel(array(a)[0], array(b)[1])
                for a, b in zip(
                    dx["material_history"], dx2["material_history"], strict=True
                )
            ],
            relative_material=da,
            relative_current=db,
            initial_current_relative=rel(
                array(dp.visibility.current)[0],
                array(dp2.visibility.current)[1, :, :tx],
            ),
            retained_ranks_equal=bool(
                torch.equal(dp.visibility.rank[0], dp2.visibility.rank[1, :tx])
            ),
        )
        # In this one process only, isolate readout arithmetic; both inputs, CNN
        # parameters, and the visible/ambiguous projectors remain identical.
        with (
            torch.no_grad(),
            patch("vl_current.material_readout", transformed_scalar_ls),
        ):
            sr, sr2 = net(p), net(p2)
        counter_material = rel(array(sr["material"])[0], array(sr2["material"])[1])
        counter_current = rel(array(sr["current"])[0], array(sr2["current"])[1, :, :tx])
        ev.check(
            name + "_counterfactual_stable_readout_ragged_fp32",
            max(counter_material, counter_current),
            1e-4,
            relative_material=counter_material,
            relative_current=counter_current,
            production_file_changed=False,
            used_for_training=False,
            relative_material_vs_production_solo=rel(
                array(sr["material"]), array(out["material"])
            ),
        )


def supported_reuse_tests(ev, G, truth, p, target):
    rng = np.random.default_rng(SEED + 8)
    chi = np.where(truth > np.median(truth), truth, 0.)
    linear = np.eye(chi.size) - chi[:, None] * G
    B = target["B"]
    m = torch.tensor(chi[None])
    rhs = m[:, :, None] * B
    gradient = torch.tensor(rng.normal(size=rhs.shape) + 1j * rng.normal(size=rhs.shape))
    J, state, factors = support_factor(p.lossless, m, rhs, 1e-10)
    adj = support_adjoint(p.lossless, m, gradient, factors, 1e-10)
    primal = np.linalg.solve(linear, array(rhs)[0])
    adjoint = np.linalg.solve(linear.conj().T, array(gradient)[0])
    ev.check("support_LU_forward_original_full_domain", rel(array(J)[0], primal), 2e-12,
             active=int(np.count_nonzero(chi)), residual=float(state.max()))
    ev.check("support_LU_reused_adjoint_with_inactive_pixels", rel(array(adj)[0], adjoint), 2e-12,
             inactive=int(np.count_nonzero(chi == 0.)))


def main():
    timer = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    ev = Evidence()
    G, truth, target, args = fresh()
    p = problem(*args)
    dense_derivative_tests(ev, G, truth, target, p)
    supported_reuse_tests(ev, G, truth, p, target)
    shared_physics_step(ev, G, truth, p)
    held = invariance_tests(ev, args, target)
    stationarity(ev, G, truth, args)
    production_batch(ev)
    forbidden = [
        name
        for name in ("eval_inputs", "baseline_eval", "campaign_inputs", "infer_current")
        if name in sys.modules
    ]
    ev.check("no_official_evaluation_imports", len(forbidden), 0)
    failed = [key for key, c in ev.checks.items() if not c["passed"]]
    result = dict(
        passed=not failed,
        failed=failed,
        checks=ev.checks,
        seed=SEED,
        trained_weights=False,
        prior_measured_run={
            "scope": "Same CPU, seeds, independent cases and gates, before the shared readout and visible-basis revision. These are retained observations from the earlier execution.",
            "checks": 31,
            "failed": ["vl_som_net_actual_procedural_ragged_batch_vs_solo"],
            "fp32_relative_material_ragged_vs_solo": {
                "iclm_vl": 1.9378119304747088e-6,
                "vl_som_net": 4.0897171129472554e-4,
            },
            "vl_som_net_max_absolute_contrast_difference": 1.3384269550442696e-5,
            "vl_som_net_fp64_relative_material": 1.992735641154954e-15,
            "vl_som_net_fp32_error_with_only_transformed_LS_in_process": 6.86297198626562e-7,
            "original_gate_retained": 1e-4,
        },
        examples=[
            "fresh_analytic_7x7",
            "independent_train_data_verify/validation/material_00000/view_00",
            "independent_train_data_verify/validation/material_00003/view_00",
        ],
        fresh_held_source_loss=held,
        device="Mac CPU",
        threads=1,
        torch_version=torch.__version__,
        elapsed_wall_s=perf_counter() - timer,
    )
    path = ROOT / "PHYSICS_VERIFICATION.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"{len(ev.checks)} checks, failures={failed}, elapsed={result['elapsed_wall_s']:.2f}s"
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
