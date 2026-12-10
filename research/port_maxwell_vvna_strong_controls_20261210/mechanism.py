"""Diagnose raw-wave likelihood shape and physical projection using legal observations."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from campaign import GEOMETRIES, HERE, OUT, PARENT_ART, archive_payload, observation, open_legal, path_for, schedule
from score import read_result, save_csv

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

from estimators import original
from network import load, load_transfer, passive_indices

CHORD_PARAMETERS = (-1., -.5, -.1, 0., .1, .5, 1.)
LOCAL_PARAMETERS = (-1., -.5, -.1, 0., .1, .5, 1.)
LOCAL_FROBENIUS_CAP = 1e-2
PASSIVITY_LIMIT = 1. + 1e-12
NEAR_WALL_TOL = 1e-4
FREE_BOX_TOL = 1e-8
LOCAL_RANK_RTOL = 1e-9


def norm_ratio(numerator, denominator):
    return float(numerator / max(denominator, 1e-30))


def sqnorm(vector):
    return float(vector @ vector)


def spectral_norm(matrix):
    return float(linalg.svdvals(matrix, check_finite=False)[0])


class Likelihood:
    """The frozen regime-I loaded-wave likelihood in real component sigma units."""

    def __init__(self, center, active, gamma, data, sigma):
        self.center = center
        self.active = np.asarray(active)
        self.gamma = gamma
        self.passive = passive_indices(len(center), active)
        self.waves = original._Waves(data, sigma, len(active))
        self.residual = self.residual_at(center)
        self.center_sse = sqnorm(self.residual)

        # M = (I-G S_BB)^(-1) G S_BA is the passive incident wave.
        bb = np.ix_(self.passive, self.passive)
        aa = np.ix_(self.active, self.active)
        ba = np.ix_(self.passive, self.active)
        ab = np.ix_(self.active, self.passive)
        self.aa, self.ab, self.ba, self.bb = aa, ab, ba, bb
        transfer = load_transfer(center, active, gamma)
        self.incident = transfer[:, self.passive, :]
        eye = np.eye(len(self.passive))
        feedback = eye - gamma[:, :, None] * center[bb]
        self.response = np.linalg.solve(feedback, gamma[:, :, None] * eye)

    def residual_at(self, scattering):
        return self.waves.residual(load(scattering, self.active, self.gamma)[0])

    def derivatives(self, direction):
        # Solve both derivatives using the same center feedback matrix.
        # M' = A^-1 G (D_BA + D_BB M) and M'' = 2 A^-1 G D_BB M'.
        incident_prime = self.response @ (direction[self.ba] + direction[self.bb] @ self.incident)
        incident_second = 2 * self.response @ (direction[self.bb] @ incident_prime)
        first = direction[self.aa] + direction[self.ab] @ self.incident + self.center[self.ab] @ incident_prime
        second = 2 * direction[self.ab] @ incident_prime + self.center[self.ab] @ incident_second
        return (self.waves.jacobian(first[..., None])[:, 0],
                self.waves.jacobian(second[..., None])[:, 0])


@dataclass(frozen=True)
class Direction:
    name: str
    change: np.ndarray
    parameters: tuple
    unit_singular_value: float | None = None


def singular_direction(stage, coordinates, index, label):
    vector = stage["retained_right_vectors"][index].copy()
    vector *= np.sign(vector[np.argmax(np.abs(vector))])
    singular = float(stage["singular_values"][:stage["rank"]][index])
    direction = coordinates.unpack(vector)
    step = min(1. / singular, LOCAL_FROBENIUS_CAP / np.linalg.norm(direction))
    return Direction(label, step * direction, LOCAL_PARAMETERS, singular)


def last_feasible(center, direction, requested):
    """Intersect a signed line from a feasible center with the contraction ball."""
    if spectral_norm(center + requested * direction) <= PASSIVITY_LIMIT:
        return requested
    if spectral_norm(center) > PASSIVITY_LIMIT:
        raise ValueError("passivity clipping requires a feasible center")
    inside, outside = 0., 1.
    for _ in range(44):
        fraction = (inside + outside) / 2
        if spectral_norm(center + fraction * requested * direction) <= PASSIVITY_LIMIT:
            inside = fraction
        else:
            outside = fraction
    return requested * inside


def boundary_metrics(singular, left, right_h, direction):
    # For a degenerate leading singular value the first variations are the
    # eigenvalues of this Hermitian block. For nearby but distinct values it
    # characterizes coupling within the selected near-wall cluster.
    active = singular >= 1. - NEAR_WALL_TOL
    block = left[:, active].conj().T @ direction @ right_h[active].conj().T
    hermitian = (block + block.conj().T) / 2
    eigenvalues = linalg.eigvalsh(hermitian, check_finite=False)
    return dict(
        center_sigma_max=float(singular[0]),
        center_gaps_to_one=" ".join(f"{gap:.17g}" for gap in 1. - singular),
        near_wall_1e_8=int(np.count_nonzero(singular >= 1. - 1e-8)),
        near_wall_1e_6=int(np.count_nonzero(singular >= 1. - 1e-6)),
        near_wall_1e_4=int(np.count_nonzero(active)),
        near_wall_hermitian_eigenvalues=" ".join(f"{x:.17g}" for x in eigenvalues),
        near_wall_forward_leading=float(eigenvalues[-1]) if len(eigenvalues) else None,
        near_wall_backward_leading=-float(eigenvalues[0]) if len(eigenvalues) else None,
        leading_simple_direction=float(np.real(left[:, 0].conj() @ direction @ right_h[0].conj())),
    )


def profile_direction(keys, direction, stage, coordinates, likelihood, singular, left, right_h):
    center = likelihood.center
    change = direction.change
    tangent, second = likelihood.derivatives(change)
    delta = coordinates.pack(change)
    fisher = stage["gls_whitener"] @ delta
    score = stage["score_offset"]
    start = likelihood.center_sse
    slope = 2. * float(likelihood.residual @ tangent)
    fisher_slope = 2. * float(score @ fisher)
    linear_curvature = sqnorm(tangent)
    residual_curvature = float(likelihood.residual @ second)
    fisher_curvature = sqnorm(fisher)
    direction_size = float(np.linalg.norm(change))
    common = dict(
        **keys, direction=direction.name,
        direction_frobenius=direction_size,
        direction_frobenius_rel=norm_ratio(direction_size, np.linalg.norm(center)),
        unit_singular_value=direction.unit_singular_value,
        unit_fisher_step=np.sqrt(fisher_curvature), center_sse=start,
        exact_sse_slope=slope, retained_fisher_slope=fisher_slope,
        raw_gauss_newton_half_curvature=linear_curvature,
        residual_hessian_half_curvature=residual_curvature,
        exact_sse_half_curvature=linear_curvature + residual_curvature,
        fisher_half_curvature=fisher_curvature,
    )
    directions_to_wall = {
        signed: last_feasible(center, change, signed)
        for signed in (direction.parameters[0], direction.parameters[-1])
    }
    boundary = dict(
        **common, **boundary_metrics(singular, left, right_h, change),
        backward_requested=direction.parameters[0], forward_requested=direction.parameters[-1],
        backward_feasible=directions_to_wall[direction.parameters[0]],
        forward_feasible=directions_to_wall[direction.parameters[-1]],
    )
    rows = []
    requested_residual = {
        t: likelihood.residual_at(center + t * change) for t in direction.parameters
    }

    def profile_point(t_requested, t, kind, residual, opposite_residual):
        matrix = center + t * change
        radius = spectral_norm(matrix)
        sse = sqnorm(residual)
        fisher_centered = start + t * t * fisher_curvature
        fisher_with_score = fisher_centered + t * fisher_slope
        shift = residual - likelihood.residual
        wave_remainder = np.linalg.norm(shift - t * tangent)
        post_slope = sse - start - t * slope
        opposite_radius = spectral_norm(center - t * change)
        return dict(
            **common, profile_point=kind, t_requested=t_requested, t_evaluated=t,
            sigma_max=radius, feasible=radius <= PASSIVITY_LIMIT,
            clipped=t != t_requested, raw_sse=sse,
            symmetric_pair_feasible=max(radius, opposite_radius) <= PASSIVITY_LIMIT,
            raw_rms_per_real_component_sigma=np.sqrt(sse / len(residual)),
            raw_sse_delta=sse - start, fisher_centered_sse=fisher_centered,
            fisher_with_score_sse=fisher_with_score,
            centered_fisher_error=sse - fisher_centered,
            retained_score_fisher_error=sse - fisher_with_score,
            raw_exact_second_order_sse=start + t * slope + t * t * (linear_curvature + residual_curvature),
            wave_linearization_error=float(wave_remainder),
            wave_linearization_relative_error=norm_ratio(wave_remainder, np.linalg.norm(shift)),
            raw_sse_after_linear_slope=post_slope,
            raw_sse_cubic_asymmetry=.5 * (sse - sqnorm(opposite_residual)) - t * slope,
        )

    low, high = directions_to_wall[direction.parameters[0]], directions_to_wall[direction.parameters[-1]]
    for t, residual in requested_residual.items():
        rows.append(profile_point(t, t, "requested", residual, requested_residual[-t]))
        feasible_t = float(np.clip(t, low, high))
        if feasible_t != t:
            feasible_residual = likelihood.residual_at(center + feasible_t * change)
            opposite_residual = likelihood.residual_at(center - feasible_t * change)
            rows.append(profile_point(t, feasible_t, "clipped", feasible_residual, opposite_residual))
    return rows, boundary


def projection_metrics(keys, fit, receipt, model, coordinates, likelihood, sigma):
    values = fit["x"].ravel()
    scattering, derivative = original._scattering(model, values, True)
    raw_projection = likelihood.residual_at(fit["S"])
    at_lower = values <= FREE_BOX_TOL
    at_upper = values >= 4. - FREE_BOX_TOL
    free = ~(at_lower | at_upper)
    # Frobenius metric on complex reciprocal coordinates.
    weights = np.tile(np.where(coordinates.rows == coordinates.cols, 1., np.sqrt(2.)), 2)
    physical_tangent = weights[:, None] * coordinates.real_jac(derivative)
    displacement = weights * coordinates.pack(fit["S"] - likelihood.center)
    tangent = np.zeros_like(displacement)
    rank = 0
    if np.any(free):
        left, singular, _ = linalg.svd(physical_tangent[:, free], full_matrices=False, check_finite=False)
        visible = singular > singular[0] * LOCAL_RANK_RTOL
        rank = int(np.count_nonzero(visible))
        basis = left[:, visible]
        tangent = basis @ (basis.T @ displacement)
    normal = displacement - tangent
    gradient = physical_tangent.T @ displacement
    kkt_violation = np.concatenate((np.abs(gradient[free]), np.maximum(-gradient[at_lower], 0.),
                                    np.maximum(gradient[at_upper], 0.)))
    before = np.sqrt(likelihood.center_sse / len(likelihood.residual))
    after = np.sqrt(sqnorm(raw_projection) / len(raw_projection))
    distance = np.linalg.norm(displacement)
    return dict(
        **keys, box_feasible=bool(np.all((values >= 0.) & (values <= 4.))),
        fit_in_budget=bool(receipt["in_budget"]),
        x_lower=int(np.count_nonzero(at_lower)), x_upper=int(np.count_nonzero(at_upper)),
        x_free=int(np.count_nonzero(free)), free_tangent_rank=rank, tangent_rank_rtol=LOCAL_RANK_RTOL,
        projection_sigma_max=spectral_norm(fit["S"]),
        frobenius_upper_bound=float(distance),
        frobenius_upper_bound_relative=norm_ratio(distance, np.linalg.norm(likelihood.center)),
        local_tangent_frobenius=float(np.linalg.norm(tangent)),
        local_normal_frobenius=float(np.linalg.norm(normal)),
        local_normal_fraction=norm_ratio(np.linalg.norm(normal), distance),
        projected_gradient_inf=float(np.max(kkt_violation)),
        recorded_S_forward_check_frobenius=float(np.linalg.norm(scattering - fit["S"])),
        stage1_raw_sse=likelihood.center_sse, projection_raw_sse=sqnorm(raw_projection),
        stage1_raw_rms_per_real_component_sigma=before,
        projection_raw_rms_per_real_component_sigma=after,
        stage1_raw_complex_rms=float(np.sqrt(2.) * sigma * before),
        projection_raw_complex_rms=float(np.sqrt(2.) * sigma * after),
        raw_rms_ratio_after_before=norm_ratio(after, before),
        physical_solver_seconds=receipt["solver_seconds"], stop=receipt["stop"], nfev=receipt["nfev"],
        prefix_fallback=receipt["prefix_fallback"], success=receipt["success"],
    )


def case_paths(out, case):
    return (path_for(out, case, "passive", kind="stage1"),
            path_for(out, case, "vvna_passive_cov"),
            path_for(out, case, "vvna_passive_projection", "projection"))


def compare_endpoint_costs(keys, model, native, cov, coordinates, likelihood, stage, variant):
    _, _, _, center, regularizer = original._material_problem(model, .12, (0., 4.), .75, .55)
    costs = {}
    for method, fit in (("pm_one_stage", native), ("vvna_passive_cov", cov)):
        prior = sqnorm(regularizer @ (fit["x"] - center))
        costs[f"prior_sse_{method}"] = prior
        direction = fit["S"] - likelihood.center
        tangent, second = likelihood.derivatives(direction)
        fisher = stage["gls_whitener"] @ coordinates.pack(direction)
        costs[f"raw_{method}"] = sqnorm(likelihood.residual_at(fit["S"])) + prior
        costs[f"centered_{method}"] = likelihood.center_sse + sqnorm(fisher) + prior
        costs[f"retained_score_{method}"] = costs[f"centered_{method}"] + 2. * (stage["score_offset"] @ fisher)
        costs[f"exact_second_order_{method}"] = (likelihood.center_sse + prior + sqnorm(tangent)
                                               + likelihood.residual @ (2. * tangent + second))
    for label in ("raw", "centered", "retained_score", "exact_second_order"):
        costs[f"{label}_two_stage_minus_direct"] = costs[f"{label}_vvna_passive_cov"] - costs[f"{label}_pm_one_stage"]
    return dict(**keys, variant=variant, **costs)


def diagnose_case(study, case, paths, out):
    stage_path, cov_path, projection_path = paths
    values, receipt = read_result(stage_path)
    stage = {**values, **receipt}
    cov, _ = read_result(cov_path)
    native = archive_payload(study, case, "pm_one_stage")
    active, gamma, data, sigma, _ = observation(study, case)
    coordinates = original._ReciprocalCoordinates(len(stage["S"]))
    likelihood = Likelihood(stage["S"], active, gamma, data, sigma)
    left, singular, right_h = linalg.svd(likelihood.center, check_finite=False)
    settings = study.contract["conditions"][case.condition]
    keys = dict(geometry=case.geometry, condition=case.condition, index=case.index,
                snr=settings["snr"], ron=settings["ron"], loss=settings["loss"])
    endpoints = [("pm_one_stage", native["S"]), ("vvna_passive_cov", cov["S"])]
    projected = None
    if projection_path.is_file():
        projection, projection_receipt = read_result(projection_path)
        endpoints.append(("vvna_passive_projection", projection["S"]))
        projected = projection_metrics(
            keys, projection, projection_receipt, study.model, coordinates, likelihood, sigma,
        )
    directions = [Direction(label, scattering - likelihood.center, CHORD_PARAMETERS)
                  for label, scattering in endpoints]
    directions.extend((singular_direction(stage, coordinates, 0, "strong_fisher"),
                       singular_direction(stage, coordinates, -1, "weak_fisher")))
    rows, boundaries = [], []
    for direction in directions:
        profile, boundary = profile_direction(keys, direction, stage, coordinates, likelihood, singular, left, right_h)
        rows.extend(profile)
        boundaries.append(boundary)
    cost_rows = [compare_endpoint_costs(keys, study.model, native, cov, coordinates, likelihood, stage, "default")]
    long_paths = [path_for(out, case, method, "long_material") for method in ("pm_one_stage", "vvna_passive_cov")]
    if all(path.exists() for path in long_paths):
        native_long, cov_long = [read_result(path)[0] for path in long_paths]
        cost_rows.append(compare_endpoint_costs(keys, study.model, native_long, cov_long, coordinates, likelihood,
                                                stage, "long_material"))
    return rows, boundaries, projected, cost_rows


def run(parent, out, evidence, geometries, preview=0):
    planned = {geometry: schedule(parent, geometry, anchors_only=True) for geometry in geometries}
    missing = [path for cases in planned.values() for case in cases for path in case_paths(out, case)
               if not path.is_file()]
    if missing and not preview:
        raise FileNotFoundError(f"{len(missing)} diagnostic checkpoints are pending, starting with {missing[0]}")
    profiles, projections, boundaries, endpoint_costs = [], [], [], []
    with threadpool_limits(1):
        for geometry, cases in planned.items():
            if preview:
                cases = [case for case in cases if all(path.is_file() for path in case_paths(out, case)[:2])][:preview]
            if not cases:
                continue
            study = open_legal(parent, geometry)
            for case in cases:
                profile, boundary, projection, costs = diagnose_case(study, case, case_paths(out, case), out)
                profiles.extend(profile)
                boundaries.extend(boundary)
                endpoint_costs.extend(costs)
                if projection is not None:
                    projections.append(projection)
    if preview:
        print(f"Preview evaluated {len(profiles)} profile points, {len(boundaries)} directions and "
              f"{len(projections)} physical projections")
        return profiles, boundaries, projections
    evidence.mkdir(parents=True, exist_ok=True)
    save_csv(evidence / "likelihood_profiles.csv", profiles)
    save_csv(evidence / "boundary.csv", boundaries)
    save_csv(evidence / "projection.csv", projections)
    save_csv(evidence / "likelihood_pair_costs.csv", endpoint_costs)
    print(f"Saved {len(profiles)} likelihood points, {len(boundaries)} boundary directions, "
          f"and {len(projections)} physical projections in {evidence}")
    return profiles, boundaries, projections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=PARENT_ART)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--geometry", choices=GEOMETRIES)
    parser.add_argument("--preview", type=int, default=0, help="Check up to N ready cases per geometry without writing files")
    args = parser.parse_args()
    run(args.parent, args.out, args.evidence, (args.geometry,) if args.geometry else GEOMETRIES, args.preview)


if __name__ == "__main__":
    main()
