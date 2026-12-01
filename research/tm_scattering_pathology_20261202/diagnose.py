"""Offline physical audit on saved iterates and independent forward controls."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.stats import norm

from baselines import CHECKPOINTS, METHODS
from physics import CoarseTM, load_model
from specimens import CASES, COARSE, K, OPPOSITE, PROBE, VIEWS, WIDTH, acquisition


def norm2(values):
    return float(np.linalg.norm(values))


def divide(numerator, denominator):
    return numerator / max(float(denominator), 1e-300)


def l2(values, reference):
    return divide(norm2(values - reference), norm2(reference))


def weight_view(values, weights):
    return weights.reshape((len(weights),) + (1,) * (values.ndim - 1))


def rms(values, weights):
    if weights.sum() == 0:
        return None
    return float(np.sqrt(np.sum(weight_view(values, weights) * abs(values)**2) / (
        weights.sum() * np.prod(values.shape[1:]))))


def weighted_relative(values, reference, weights):
    w = np.sqrt(weight_view(values, weights))
    return divide(norm2(w * (values - reference)), norm2(w * reference))


def material_mean(values, weights):
    return float(values @ weights / weights.sum()) if weights.sum() else None


def prominence(values, truth):
    feature, ring = truth["feature_fraction"], truth["annulus_fraction"]
    known = truth["chi_true"]
    difference = material_mean(values, feature) - material_mean(values, ring)
    reference = material_mean(known, feature) - material_mean(known, ring)
    return float(difference / reference)


def weak_trace(chi, truth):
    trajectory = [prominence(material, truth) for material in chi]
    appeared = next((index for index, value in enumerate(trajectory) if value >= .5), None)
    erased = None
    if appeared is not None:
        erased = next((index for index in range(appeared + 1, len(trajectory) - 2)
                       if max(trajectory[index:index + 3]) < .25), None)
    if len(trajectory) == 2:
        status = "single_backprojection"
    elif appeared is None:
        status = "never_appeared"
    elif erased is not None:
        status = "erased"
    elif min(trajectory[-2:]) < .25:
        status = "no_confirmed_erasure_at_final_step"
    else:
        status = "not_erased"
    return trajectory, appeared, erased, status


def residual_gap(chi, current, field, incident):
    contrast_field = chi[:, None] * field
    return divide(norm2(current - contrast_field), norm2(current) + norm2(chi[:, None] * incident))


def test_alternate(case, aperture, test, data, true_fine, null_fine, true_coarse, null_coarse, sigma, full_sigma):
    delta = true_fine - null_fine
    delta_coarse = true_coarse - null_coarse
    standard_deviation = sigma / np.sqrt(2)
    directional_snr = norm2(delta) / standard_deviation
    common_snr = norm2(delta) / (full_sigma / np.sqrt(2))
    physical_inner = float(np.vdot(delta, delta_coarse).real)
    cos_similarity = (divide(physical_inner, norm2(delta) * norm2(delta_coarse))
                      if norm2(delta_coarse) > 1e-13 * norm2(true_coarse) else None)
    return dict(case=case, aperture=aperture, test=test, data_norm=norm2(data), sigma=sigma,
                sigma_over_full_sigma=sigma/full_sigma, directional_snr=directional_snr,
                directional_snr_at_full_sigma=common_snr, equal_prior_error=float(norm.cdf(-directional_snr / 2)),
                power_at_size_005=float(norm.cdf(directional_snr - norm.ppf(.95))),
                power_at_size_005_full_sigma=float(norm.cdf(common_snr - norm.ppf(.95))),
                fine_signal_fraction=divide(norm2(delta), norm2(true_fine)),
                coarse_signal_fraction=divide(norm2(delta_coarse), norm2(true_coarse)),
                coarse_truth_to_fine_relative=l2(true_coarse, true_fine),
                fine_coarse_template_cosine=cos_similarity,
                coarse_mismatch_on_template_noise_sd=divide(float(np.vdot(delta, true_coarse - true_fine).real),
                                                           norm2(delta) * standard_deviation),
                fine_true_relative_to_observed=l2(true_fine, data), fine_alt_relative_to_observed=l2(null_fine, data),
                coarse_true_relative_to_observed=l2(true_coarse, data),
                coarse_alt_relative_to_observed=l2(null_coarse, data),
                fine_log_likelihood_ratio=(norm2(data-null_fine)**2 - norm2(data-true_fine)**2) / sigma**2,
                coarse_log_likelihood_ratio=(norm2(data-null_coarse)**2 - norm2(data-true_coarse)**2) / sigma**2,
                fine_matched_observed=divide(float(np.vdot(delta, data-null_fine).real),
                                             norm2(delta) * standard_deviation))


def separate_radiation(case, aperture, truth, view):
    rows, cols = view
    strong, weak, clean, host = (truth[key][view] for key in ("Y_strong", "Y_weak", "Y_clean", "Y_host_delta"))
    weak_alone = truth["Y_weak_alone"][view]
    finite = clean - truth["Y_null"][view]
    js, jw, jwa = [float(truth[key][cols].sum()) for key in ("J2_strong", "J2_weak", "J2_weak_alone")]
    strong_area, weak_area = [np.count_nonzero(truth[f"{key}_fine"]) for key in ("strong", "feature")]
    return dict(case=case, aperture=aperture, coupled_split_relative_error=l2(strong + weak, clean),
                finite_split_relative_error=l2(weak + host, finite),
                strong_power_fraction=(norm2(strong)/norm2(clean))**2,
                weak_power_fraction=(norm2(weak)/norm2(clean))**2,
                interference_fraction=2 * float(np.vdot(strong, weak).real) / norm2(clean)**2,
                weak_to_strong_field_norm=norm2(weak)/norm2(strong),
                weak_to_strong_current_energy=jw/js, weak_to_strong_current_rms=np.sqrt((jw/weak_area)/(js/strong_area)),
                strong_current_energy=js, weak_current_energy=jw,
                air_current_energy=0 if case == "closed_shell" else None,
                weak_to_isolated_current_energy=jw/jwa, weak_to_isolated_field_norm=norm2(weak)/norm2(weak_alone),
                finite_to_isolated_field_norm=norm2(finite)/norm2(weak_alone), host_to_weak_field_norm=norm2(host)/norm2(weak),
                host_weak_radiation_cosine=float(np.vdot(host, weak).real)/(norm2(host)*norm2(weak)),
                host_core_incident_intensity=float(np.mean(truth["E2_host_core"][cols]/truth["E2_incident_core"][cols])),
                total_core_incident_intensity=float(np.mean(truth["E2_core"][cols]/truth["E2_incident_core"][cols])),
                air_incident_intensity=float(np.mean(truth["E2_air"][cols]/truth["E2_incident_air"][cols]))
                if case == "closed_shell" else None)


def split_gradient(record, model, chi, current, field, data, truth, view, run, step):
    strong = truth["strong_fraction"]
    feature = truth["feature_fraction"]
    cavity = truth["cavity_fraction"]
    inner = feature + cavity
    background = np.maximum(0, 1 - strong - inner)
    weights = {"strong": strong, "weak": feature, "air": cavity, "weak_or_air": inner}
    components = {
        "physical_strong_residual": model.port @ (strong[:, None] * current) - truth["Y_strong"][view],
        "physical_weak_air_residual": model.port @ (inner[:, None] * current) - truth["Y_weak"][view],
        "physical_background_residual": model.port @ (background[:, None] * current),
        "physical_noise_residual": truth["Y_clean"][view] - data,
    }
    reference = model.port @ current - data
    power = norm2(data)**2
    receiver = model.solve(chi, model.port.T)

    def gradient(residual):
        return 2 * np.sum(field * (receiver @ residual.conj()), axis=1).real / power

    physical = gradient(reference)
    direction = feature / norm2(feature)
    gradients = {label: gradient(residual) for label, residual in components.items()}
    grad_closure = divide(norm2(sum(gradients.values()) - physical), norm2(physical))
    port_closure = divide(norm2(sum(components.values()) - reference), norm2(reference))
    gradients.update(physical_total=physical, native_after=run[f"cp_{step}_gradient"])
    prior = f"cp_{step}_gradient_before_material"
    if prior in run:
        gradients["native_before_material"] = run[prior]
    table = []
    for label, values in gradients.items():
        metrics = {f"rms_{part}": rms(values, region) for part, region in weights.items()}
        table.append(dict(**record, gradient=label, **metrics, descent_weak_unit=float(-values @ direction),
                          weak_over_strong_rms=divide(metrics["rms_weak"], metrics["rms_strong"]),
                          grad_l2=norm2(values), port_split_relative_error=port_closure,
                          gradient_split_relative_error=grad_closure))
    return table


def write_csv(path, rows):
    if not rows:
        return
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root):
    start_wall, start_cpu = perf_counter(), process_time()
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    states, gradients, weak_steps, erasure, screening, detectability, timing, vacuum = [], [], [], [], [], [], [], []
    tx, rx = acquisition()
    probe = CoarseTM(COARSE, WIDTH, K, tx[PROBE[1]], rx[PROBE[0]])
    opposite = CoarseTM(COARSE, WIDTH, K, tx[OPPOSITE[1]], rx[OPPOSITE[0]])
    for case in CASES:
        with np.load(root / "data" / "private" / f"{case}.npz") as file:
            truth = dict(file)
        weak_case = case in ("strong_weak", "closed_shell")
        for aperture, view in VIEWS.items():
            prefix = f"{case}__{aperture}"
            public_path = root / "data" / "public" / f"{prefix}.npz"
            with np.load(public_path) as public:
                observed = public["Y"]
            model = load_model(public_path)
            clean = truth["Y_clean"][view]
            external = truth["Y_clean"][PROBE]
            vacuum_gradient = model.physical_gradient(np.zeros(model.size), -observed, model.incident, norm2(observed)**2)
            vacuum.append(dict(case=case, aperture=aperture, minimum_gradient=float(vacuum_gradient.min()),
                               maximum_gradient=float(vacuum_gradient.max()),
                               positive_coordinates=int(np.count_nonzero(vacuum_gradient > 0)),
                               ray_derivative_at_zero=float(vacuum_gradient @ truth["chi_true"])))
            full_sigma = .1 * norm2(truth["Y_clean"][VIEWS["full"]]) / np.sqrt(32 * 16)
            alternatives = [("primary_feature", "Y_null", "Y_null_coarse")]
            if case == "closed_shell":
                alternatives.extend([("air_cavity_filled", "Y_filled", "Y_filled_coarse"),
                                     ("core_subcell_redistribution", "Y_micro", "Y_micro_coarse")])
            for test, alt, alt_coarse in alternatives:
                detectability.append(test_alternate(case, aperture, test, observed, clean, truth[alt][view],
                                                    truth["Y_coarse"][view], truth[alt_coarse][view],
                                                    model.noise_sigma, full_sigma))
            if weak_case:
                screening.append(separate_radiation(case, aperture, truth, view))
            support, feature = truth["support_fraction"], truth["feature_fraction"]
            true_field, true_current = truth["U_true"][:, view[1]], truth["J_true"][:, view[1]]
            for method in METHODS:
                run_path = root / "runs" / f"{prefix}__{method}.npz"
                with np.load(run_path) as run:
                    chi_trajectory = run["chi"]
                    metadata = json.loads(str(run["run_metadata"]))
                    final_step = len(chi_trajectory) - 1
                    id_fields = dict(case=case, aperture=aperture, method=method)
                    timing.append(dict(**id_fields, **{key: metadata.get(key) for key in (
                        "steps", "wall_seconds", "cpu_seconds", "model_setup_wall_s", "model_setup_cpu_s",
                        "coarse_factorizations", "coarse_rhs", "full_wave_solves", "accepted_steps", "fallback_steps",
                        "rejected_forward_solves", "coefficient_delta_first_below_0p001", "discrepancy_first_step",
                        "receiver_svd_rank", "stop_reason")}))
                    if weak_case:
                        path, first, erase, status = weak_trace(chi_trajectory, truth)
                        weak_steps.extend(dict(**id_fields, step=step, prominence=value) for step, value in enumerate(path))
                        erasure.append(dict(**id_fields, appearance_step=first, erasure_step=erase, status=status,
                                            max_prominence=max(path), final_prominence=path[-1]))
                    for step in CHECKPOINTS:
                        if step > final_step:
                            continue
                        chi = chi_trajectory[step]
                        aux = run[f"cp_{step}_J"]
                        aux_ports = model.port @ aux
                        aux_field = model.incident + model.G(aux)
                        pred, physical_current, physical_field = model.forward(chi)
                        probe_field = model.solve(chi, probe.incident)
                        probe_ports = probe.port @ (chi[:, None] * probe_field)
                        back_error = None
                        if aperture == "half":
                            other = model.solve(chi, opposite.incident)
                            back_error = l2(opposite.port @ (chi[:, None] * other), truth["Y_clean"][OPPOSITE])
                        chi_true = truth["chi_true"]
                        record = dict(**id_fields, step=step)
                        states.append(dict(**record, auxiliary_noisy_port=l2(aux_ports, observed),
                                           auxiliary_clean_port=l2(aux_ports, clean),
                                           auxiliary_state_gap=residual_gap(chi, aux, aux_field, model.incident),
                                           auxiliary_support_field_l2=weighted_relative(aux_field, true_field, support),
                                           auxiliary_support_current_l2=weighted_relative(aux, true_current, support),
                                           exact_noisy_port=l2(pred, observed), exact_clean_port=l2(pred, clean),
                                           exact_state_gap=residual_gap(chi, physical_current,
                                                                      model.incident+model.G(physical_current), model.incident),
                                           exact_support_field_l2=weighted_relative(physical_field, true_field, support),
                                           exact_support_current_l2=weighted_relative(physical_current, true_current, support),
                                           auxiliary_to_exact_port_gap=l2(aux_ports, pred),
                                           exact_heldout_port=l2(probe_ports, external), exact_opposite_port=back_error,
                                           material_l2=l2(chi, chi_true), material_support_l2=weighted_relative(chi, chi_true, support),
                                           material_background_rms=rms(chi-chi_true, 1-support),
                                           feature_material_rmse=rms(chi-chi_true, feature),
                                           feature_material_mean=material_mean(chi, feature),
                                           feature_true_mean=material_mean(chi_true, feature),
                                           cavity_material_mean=material_mean(chi, truth["cavity_fraction"]),
                                           weak_prominence=prominence(chi, truth) if weak_case else None,
                                           solver_cpu_s=float(run["cpu_seconds"][step]),
                                           solver_wall_s=float(run["wall_seconds"][step])))
                        if weak_case and step in (1, 50):
                            gradients.extend(split_gradient(record, model, chi, physical_current, physical_field,
                                                            observed, truth, view, run, step))
            print(f"audited {prefix}", flush=True)

    for name, table in dict(checkpoints=states, gradients=gradients, weak_steps=weak_steps, erasure=erasure,
                            radiation=screening, detectability=detectability, timings=timing, vacuum=vacuum).items():
        write_csv(results / f"{name}.csv", table)
    summary = dict(observations=len(CASES)*len(VIEWS), completed_runs=len(timing), checkpoints=len(states),
                   max_exact_state_gap=max(row["exact_state_gap"] for row in states),
                   max_coupled_split_error=max(row["coupled_split_relative_error"] for row in screening),
                   max_finite_split_error=max(row["finite_split_relative_error"] for row in screening),
                   max_physical_gradient_split_error=max(row["gradient_split_relative_error"] for row in gradients),
                   offline_wall_s=perf_counter()-start_wall, offline_cpu_s=process_time()-start_cpu)
    (results / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    evaluate(parser.parse_args().root)
