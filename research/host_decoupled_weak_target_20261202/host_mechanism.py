"""Replay fixed physical states and finite host-boundary mismatch outside the solver."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import shift
from threadpoolctl import threadpool_limits

from data_replay import HERE, WORK, read
from online import Settings, TrainingProblem, adaptive_host, load_reading, make_host_basis
from score_single import ITERATIVE, VIEWS, save_csv


TRACES = tuple((case, aperture, method) for case in ("strong_weak", "closed_shell")
               for aperture in VIEWS for method in ITERATIVE)
SETTINGS = Settings()


def host_at(model, chi, A, cutoff=1.):
    _, host, threshold, fraction, valid = adaptive_host(chi, model.n, SETTINGS)
    H = SETTINGS.host_mode_amplitude * A[:, host] if valid else np.empty((len(A), 0))
    return host, H, make_host_basis(H, "hard", atol=cutoff, rtol=0, host_damping=0), fraction, valid


def norm(x):
    return float(np.linalg.norm(x))


def project_scores(P, response, parts):
    v = P.apply(response)
    return {k: -float(v @ P.apply(r)) for k, r in parts.items()}


def historical(job):
    root, case, aperture, method = job
    obs = f"{case}__{aperture}"
    truth = read(root / "data" / "private" / f"{case}.npz")
    path = read(root / "runs" / f"{obs}__{method}.npz")
    fit = load_reading(root / "data" / "public" / f"{obs}.npz")
    fit_problem = TrainingProblem((fit,))
    view = VIEWS[aperture]
    strong, feature, air = (truth[key] for key in ("strong_fraction", "feature_fraction", "cavity_fraction"))
    regional = dict(strong=strong, weak_air=feature+air, background=np.maximum(1-strong-feature-air, 0))
    W = np.sqrt(2) / fit.noise_sigma
    reference = (W*norm(fit.measured))**2 / 2

    def white(x):
        return W*np.r_[x.real.ravel(), x.imag.ravel()]

    signal = {"strong": truth["Y_strong"][view], "weak_air": truth["Y_weak"][view], "background": 0}
    direction = feature / norm(feature)
    air_direction = -air / norm(air) if norm(air) else None
    noise = white(truth["Y_clean"][view] - fit.measured)
    rows = []
    with threadpool_limits(limits=1):
        for t, chi in enumerate(path["chi"]):
            R, current, field = fit.model.forward(chi)
            residual = white(R - fit.measured)
            A = fit_problem.jacobian(chi, (field,))
            parts = {name: white(fit.model.port @ (current * weight[:, None]) - signal[name])
                     for name, weight in regional.items()}
            parts.update(noise=noise, total=residual)
            closure = norm(sum(x for k, x in parts.items() if k != "total") - residual) / max(norm(residual), 1e-250)
            assert closure < 1e-10
            host, H, P, fraction, valid = host_at(fit.model, chi, A)
            for name, d in (("weak_gain", direction), ("air_remove", air_direction)):
                if d is None:
                    continue
                v = A @ d
                projected = P.apply(v)
                outside_response = A @ (d * ~host) if valid else v
                projected_outside = P.apply(outside_response)
                metrics = dict(raw={k: -float(v @ r) for k, r in parts.items()},
                               projected=project_scores(P, v, parts),
                               projected_allowed=project_scores(P, outside_response, parts))
                rows.append(dict(case=case, aperture=aperture, method=method, state_step=t, direction=name,
                                 fitted_host_fraction=fraction, fitted_host_valid=valid, removed_rank=P.rank,
                                 direction_area_blocked=float(abs(d[host]).sum() / abs(d).sum()) if valid else 0.,
                                 target_retained=norm(projected) / max(norm(v), 1e-250),
                                 target_retained_allowing_only_weak_pixels=norm(projected_outside) / max(norm(v), 1e-250),
                                 host_derivative_tail=norm(P.apply(H)) / max(norm(H), 1e-250), port_closure=closure,
                                 **{f"{mode}_{k}": value / reference for mode, by_part in metrics.items()
                                    for k, value in by_part.items()}))
    return rows


def finite_host(root, case, aperture):
    truth = read(root / "data" / "private" / f"{case}.npz")
    fit = load_reading(root / "data" / "public" / f"{case}__{aperture}.npz")
    problem = TrainingProblem((fit,))
    view = VIEWS[aperture]
    chi_h, chi_all = truth["chi_null"], truth["chi_true"]
    side = fit.model.n
    sigma = fit.noise_sigma

    def white(x):
        return np.sqrt(2) / sigma * np.r_[x.real.ravel(), x.imag.ravel()]

    R, _, U = fit.model.forward(chi_h)
    A = problem.jacobian(chi_h, (U,))
    host, H, P, fraction, valid = host_at(fit.model, chi_h, A)
    delta_w = chi_all - chi_h
    local_target = A @ delta_w
    np.testing.assert_allclose(fit.model.forward(chi_all)[0], truth["Y_coarse"][view], rtol=1e-9, atol=1e-10)
    target = P.apply(local_target)
    var = norm(target)
    train_direction = local_target / max(norm(local_target), 1e-250)
    rows = []

    def score_delta(label, shift_in_cells, hdelta, rhost, rplus):
        resid_wphi = rplus-rhost
        v_host = P.apply(rhost)
        v_full = P.apply(rplus)
        leaky_score = float(target @ v_host) / max(var, 1e-250)
        geom = dict(path=label, case=case, aperture=aperture, shift_cells=shift_in_cells,
                    direction_d_full=norm(local_target), direction_d_kept=var,
                    precision_fraction=var/max(norm(local_target), 1e-250),
                    data_nuisance_norm=norm(rhost), projected_nuisance_norm=norm(v_host),
                    projected_host_signed_z=leaky_score,
                    projected_positive_signed_z=float(target @ v_full) / max(var, 1e-250),
                    projected_target_signature_d=norm(P.apply(resid_wphi)),
                    raw_host_signed_z=float(train_direction @ rhost), raw_positive_signed_z=float(train_direction @ rplus),
                    current_host_found=valid, current_mask_fraction=fraction, removed_rank=P.rank,
                    tangent_host_residual=norm(P.apply(H)) / max(norm(H), 1e-250))
        if hdelta is not None:
            linear = A @ hdelta
            geom.update(linear_nuisance=norm(linear), projected_linear_nuisance=norm(P.apply(linear)),
                        exact_minus_linear=norm(rhost-linear), projected_exact_minus_linear=norm(P.apply(rhost-linear)),
                        host_leaking_material_fraction=norm(hdelta[~host])/max(norm(hdelta), 1e-250))
        rows.append(geom)

    for distance in (0., .05, .10, .25, .50):
        moved = shift(chi_h.reshape(side, side), (0, distance), order=1, prefilter=False,
                      mode="constant", cval=0).ravel()
        p0 = fit.model.forward(moved)[0]
        p1 = fit.model.forward(moved + delta_w)[0]
        score_delta("same_grid_shift", distance, moved - chi_h, white(p0-R), white(p1-R))
    score_delta("fine_grid_frozen", None, None, white(truth["Y_null"][view] - R),
                white(truth["Y_clean"][view] - R))
    return rows


def finite_job(job):
    with threadpool_limits(limits=1):
        return finite_host(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=WORK / "single")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        replay = list(executor.map(historical, ((args.root, *case) for case in TRACES)))
        finite = list(executor.map(finite_job, ((args.root, case, aperture) for case in
                      ("strong_weak", "closed_shell") for aperture in VIEWS)))
    save_csv(args.out / "matched_state_projection.csv", [r for table in replay for r in table])
    save_csv(args.out / "finite_host_mismatch.csv", [r for table in finite for r in table])


if __name__ == "__main__":
    main()
