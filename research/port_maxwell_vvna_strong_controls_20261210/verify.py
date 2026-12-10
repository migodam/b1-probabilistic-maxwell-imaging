"""Recompute metrics from endpoints and verify local Fisher/Cayley derivatives."""

import argparse
import csv
from pathlib import Path

from campaign import ARCHIVE_ARMS, GEOMETRIES, MAIN_ARMS, OUT, PARENT_ART, Case, anchor, open_legal, observation, path_for, schedule
from campaign import prior_window

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

from acquire import rms
from design import HOLDOUT_SIGMA
from estimators import PassiveCoordinates, cayley_evaluator, material_objective
from evaluate import holdout_metrics, material_metrics
from inverse import (_LoadedData, _ReciprocalCoordinates, _Waves, _background_branch, _material_problem, _scattering,
                     raw_waves)
from network import upper
from score import read_result, safe_ratio
from score_window import save_csv


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def assert_passive(matrix):
    np.testing.assert_allclose(matrix, matrix.T, rtol=0., atol=1e-12)
    if linalg.svdvals(matrix, check_finite=False)[0] > 1. + 1e-12:
        raise AssertionError("nonpassive matrix")


def fd(evaluate, point, direction, step=2e-6):
    residual, jac = evaluate(point, True)
    plus = evaluate(point + step * direction, False)[0]
    minus = evaluate(point - step * direction, False)[0]
    numerical = (plus - minus) / (2. * step)
    analytic = jac @ direction
    jacobian_error = safe_ratio(linalg.norm(numerical - analytic), max(linalg.norm(numerical), linalg.norm(analytic)))
    numerical_sse = ((plus - minus) @ (plus + minus)) / (2. * step)
    analytic_sse = 2. * residual @ analytic
    normalized = abs(numerical_sse - analytic_sse) / max(abs(analytic_sse), linalg.norm(residual) * linalg.norm(analytic), 1e-30)
    return jacobian_error, normalized


def stage_arrays(path):
    array, receipt = read_result(path)
    return {**array, **receipt}


def verify_network(study, case, stage, passive):
    active, gamma, data, sigma, _ = observation(study, case)
    coordinates = _ReciprocalCoordinates(study.model.ports)
    estimate = stage["S"]
    model = _LoadedData(active, gamma, data, sigma, 1, None, None)
    residual, derivative, _, prediction, _ = model.evaluate(estimate, coordinates.jacobian, np.empty(0))
    np.testing.assert_allclose(stage["prediction"], prediction, rtol=0., atol=2e-14)
    np.testing.assert_allclose(stage["wave_residual"], residual, rtol=0., atol=1e-10)
    canonical = _background_branch(estimate, stage["background_S"], active, gamma, coordinates)[0]
    np.testing.assert_allclose(estimate, canonical, rtol=0., atol=1e-13)
    signs = np.ones(study.model.ports)
    hidden = np.setdiff1d(np.arange(len(signs)), active)
    signs[hidden[::2]] = -1.
    transformed = signs[:, None] * estimate * signs[None, :]
    np.testing.assert_allclose(raw_waves(transformed, active, gamma), prediction, rtol=0., atol=2e-13)
    left, spectrum, right = linalg.svd(derivative, full_matrices=False, check_finite=False)
    keep = spectrum > spectrum[0] * stage["rank_rtol"]
    np.testing.assert_allclose(spectrum, stage["singular_values"], rtol=2e-11, atol=2e-10)
    assert stage["rank"] == int(keep.sum())
    comparison = spectrum[keep, None] * right[keep]
    weight = stage["gls_whitener"]
    error = safe_ratio(linalg.norm(weight.T @ weight - comparison.T @ comparison), linalg.norm(comparison.T @ comparison))
    cov = stage["covariance_factor"]
    retained = spectrum[keep]
    basis = weight / retained[:, None]
    cov_basis = cov * retained[None, :]
    np.testing.assert_allclose(basis.T, cov_basis, rtol=2e-11, atol=2e-13)
    np.testing.assert_allclose(basis @ cov_basis, np.eye(len(weight)), rtol=0., atol=2e-12)
    covariance_identity_error = np.max(np.abs(weight @ cov - np.eye(len(weight))))
    np.testing.assert_allclose(weight.T @ stage["score_offset"], comparison.T @ (left[:, keep].T @ residual),
                               rtol=1e-8, atol=1e-8)
    if passive:
        assert_passive(estimate)
        exact = PassiveCoordinates(coordinates).evaluate(stage["cayley_parameters"])[0]
        assert_passive(exact)
        expected = stage["gauge_signs"][:, None] * exact * stage["gauge_signs"][None, :]
        np.testing.assert_allclose(expected, estimate, rtol=0., atol=3e-13)
    return error, float(covariance_identity_error)


def eval_stage1(study, case, stage, rng):
    active, gamma, data, sigma, _ = observation(study, case)
    initial, evaluate = cayley_evaluator(stage["background_S"], active, gamma, data, sigma=sigma)

    def wrap(value, _):
        item = evaluate(value)
        return item.residual, item.jacobian

    for name, point in (("blank", initial), ("passive_endpoint", stage["cayley_parameters"])):
        for sample in range(2):
            direction = rng.standard_normal(len(point))
            yield name, sample, fd(wrap, point, direction / np.linalg.norm(direction))


def eval_stage2(study, case, stages, out, rng):
    _, _, _, center, regularizer = _material_problem(study.model, .12, (0., 4.), .75, .55)
    for method, mode, branch in (("vvna_free", "exact", "free"), ("vvna_passive", "exact", "passive"),
                                  ("vvna_cov", "exact", "free"), ("vvna_passive_cov", "exact", "passive"),
                                  ("vvna_cov", "damped", "free"), ("vvna_passive_cov", "damped", "passive"),
                                  ("vvna_cov", "cut", "free"), ("vvna_passive_cov", "cut", "passive")):
        objective = material_objective(stages[branch], method, mode)

        def evaluate(x, jac):
            scattering, derivative = _scattering(study.model, x, jac)
            if not jac:
                derivative = np.empty((*scattering.shape, 0), dtype=complex)
            residual, matrix, _ = objective(scattering, derivative)
            return np.concatenate((residual, regularizer @ (x - center))), (
                np.concatenate((matrix, regularizer), axis=0) if jac else None)

        if method == "vvna_free":
            path = prior_window.checkpoint(study.directory, case.condition, "virtual", case.index)
        else:
            path = path_for(out, case, method, "default" if mode == "exact" else mode)
        material = np.clip(read_result(path)[0]["x"], .01, 3.99)
        direction = rng.standard_normal(len(material))
        yield method, mode, fd(evaluate, material, direction / np.linalg.norm(direction))


def reference_lookup(directory):
    originals = csv_rows(directory / "scores" / "objects.csv")
    archive = {(row["condition"], row["method"], int(row["index"])): row for row in originals}
    violations = sum(row["method"] == "virtual" and float(row["stage1_max_sv"]) > 1. for row in originals)
    return archive, violations


def verify(parent, out, evidence):
    summaries, audit_rows, largest_metric_errors = {}, [], []
    for geometry in GEOMETRIES:
        study = open_legal(parent, geometry)
        sealed = prior_window.read_npz(study.directory / "sealed.npz")
        references, old_violations = reference_lookup(study.directory)
        cases = schedule(parent, geometry)
        rng = np.random.default_rng(692610)
        closed_checks = {"n_cases": len(cases), "old_window_free_violations": old_violations,
                         "free_violations": 0, "passive_violations": 0, "max_fisher_relative_error": 0.,
                         "max_direct_covariance_identity_error": 0.,
                         "max_passive_sigma": 0., "std_ranks": set(), "extended_passive_checked": 0}
        for case in cases:
            assert str(study.arrays["objects"][case.index]) == study.contract["observations"][case.index]
            stages = {branch: stage_arrays(path_for(out, case, branch, kind="stage1")) for branch in ("free", "passive")}
            archive = prior_window.checkpoint(study.directory, case.condition, "virtual", case.index)
            np.testing.assert_array_equal(stages["free"]["S"], read_result(archive)[0]["S_stage1"])
            for branch, stage in stages.items():
                passive = branch == "passive"
                rel, identity_error = verify_network(study, case, stage, passive)
                closed_checks["max_fisher_relative_error"] = max(rel, closed_checks["max_fisher_relative_error"])
                closed_checks["max_direct_covariance_identity_error"] = max(
                    identity_error, closed_checks["max_direct_covariance_identity_error"])
                closed_checks[f"{branch}_violations"] += int(stage["sigma_max"] > 1.)
                closed_checks["std_ranks"].add(stage["rank"])
                if passive:
                    closed_checks["max_passive_sigma"] = max(stage["sigma_max"], closed_checks["max_passive_sigma"])
            if anchor(study.contract["conditions"][case.condition]):
                extended = stage_arrays(path_for(out, case, "passive_extended", kind="stage1"))
                rel, identity_error = verify_network(study, case, extended, True)
                closed_checks["max_fisher_relative_error"] = max(rel, closed_checks["max_fisher_relative_error"])
                closed_checks["max_direct_covariance_identity_error"] = max(
                    identity_error, closed_checks["max_direct_covariance_identity_error"])
                closed_checks["extended_passive_checked"] += 1
            if anchor(study.contract["conditions"][case.condition]) and case.index in (0, 3):
                items = [("stage1", place, str(sample), values)
                         for place, sample, values in eval_stage1(study, case, stages["passive"], rng)]
                items.extend(("stage2", method, variant, values)
                             for method, variant, values in eval_stage2(study, case, stages, out, rng))
                for stage_name, test, variant, (residual_error, objective_error) in items:
                    audit_rows.append(dict(geometry=geometry, condition=case.condition, object_index=case.index,
                                           stage=stage_name, test=test, variant=variant, jac_error=residual_error,
                                           sse_gradient_error=objective_error))
        closed_checks["std_ranks"] = sorted(closed_checks["std_ranks"])
        summaries[geometry] = closed_checks

        data = [row for row in csv_rows(evidence / "scores.csv") if row["geometry"] == geometry]
        cv_lookup = {(row["condition"], row["method"], row["variant"], row["object_index"]): row for row in data}
        with np.load(out / "predictions.npz", allow_pickle=False) as predictions:
            for row in data:
                index = int(row["object_index"])
                case = Case(geometry, row["condition"], index)
                method, variant = row["method"], row["variant"]
                if variant == "loocv":
                    selected_weight = float(row["lambda_weight"])
                    source_variant = "default" if selected_weight == 1. else f"lambda_{selected_weight:g}"
                    selected = cv_lookup[case.condition, method, source_variant, row["object_index"]]
                    for field in ("l2", "iou", "h1_rms_sigma", "h2_rms_sigma", "seconds"):
                        assert row[field] == selected[field]
                    assert row["object_id"] not in row["selection_pool"].split(",")
                    continue
                elif variant == "default" and method in ARCHIVE_ARMS:
                    archived = references[row["input_condition"], ARCHIVE_ARMS[method], index]
                    for field in ("rel_l2", "iou", "inside_rel_l2", "bg_rms", "h1_clean_rms", "h2_clean_rms",
                                  "h1_noisy_rms", "h2_noisy_rms", "train_rms"):
                        np.testing.assert_allclose(float(row[field]), float(archived[field]), rtol=0., atol=5e-12)
                    path = prior_window.checkpoint(study.directory, row["input_condition"], ARCHIVE_ARMS[method], index)
                else:
                    path = path_for(out, case, method, variant)
                fit, receipt = read_result(path)
                if method in MAIN_ARMS:
                    assert_passive(fit["S"])
                assert receipt["in_budget"] and 0 <= fit["x"].min() <= fit["x"].max() <= 4.
                key = f"{geometry}__{case.condition}__{index}__{method}__{variant}"
                np.testing.assert_array_equal(fit["x"], predictions[key])
                cell_volume = np.prod(np.diff(study.arrays["axes"], axis=1)[:, 0])
                calculated = material_metrics(fit["x"], sealed["truth"][index].ravel(), cell_volume)
                for name in ("h1", "h2"):
                    calculated.update(holdout_metrics(name, predictions[f"{key}__{name}"], sealed, index, triangle=name == "h2"))
                    calculated[f"{name}_rms_sigma"] = calculated[f"{name}_clean_rms"] / (np.sqrt(2) * HOLDOUT_SIGMA)
                active, gamma, target, sigma, _ = observation(study, case, method)
                expected = raw_waves(fit["S"], active, gamma) if gamma is not None else fit["S"]
                np.testing.assert_allclose(expected, fit["prediction"], rtol=3e-13, atol=2e-15)
                estimated_residual = _Waves(target, sigma, target.shape[-1]).residual(expected)
                np.testing.assert_allclose(estimated_residual @ estimated_residual, receipt["data_sse"], rtol=3e-11, atol=2e-9)
                calculated["train_rms"] = rms(upper(fit["prediction"] - target))
                delta = max(abs(float(row[field]) - score) for field, score in calculated.items())
                largest_metric_errors.append(delta)
        summaries[geometry]["rows_recounted"] = len(data)

    largest_fd = max(row["jac_error"] for row in audit_rows)
    largest_sse = max(row["sse_gradient_error"] for row in audit_rows)
    if largest_fd > 2e-5 or largest_sse > 2e-5 or max(largest_metric_errors) > 5e-12:
        raise AssertionError((largest_fd, largest_sse, max(largest_metric_errors)))
    save_csv(evidence / "derivative_checks.csv", audit_rows)
    details = {"geometries": summaries, "max_metric_recount_error": max(largest_metric_errors),
               "fd_records": len(audit_rows), "max_fd_residual_jac_error": largest_fd,
               "max_fd_sse_gradient_error": largest_sse}
    prior_window.write_json(evidence / "verification.json", details)
    print(details, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=PARENT_ART)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).resolve().parent / "evidence")
    args = parser.parse_args()
    if not (args.out / "endpoints_sealed.json").exists():
        raise FileNotFoundError("Run campaign.py seal before offline verification")
    with threadpool_limits(limits=1):
        verify(args.parent, args.out, args.evidence)


if __name__ == "__main__":
    main()
