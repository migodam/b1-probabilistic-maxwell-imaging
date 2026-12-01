"""Independent replay of immutable MIMO measurements and audited candidate arrays."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter

for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import solve, svdvals
from scipy.ndimage import binary_fill_holes, generate_binary_structure, label
from scipy.signal import fftconvolve
from scipy.special import hankel1, j1


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REVIEW = ROOT / "review"
CORE = ("blind", "joint", "explicit", "oracle", "implicit", "implicit_gls", "raw_profile")
NATIVE = ("blind_native", "oracle_native")
ID = re.compile(r"mimo_(.+)__r(16|24)__n(01|03|05|10)__(random|empty_tuned)")
OBJECTS = ("austria_eps4_400MHz", "austria_eps5p5_400MHz", "new_double_rings",
           "new_eccentric_shell") + tuple(f"s2d_{i:03}" for i in range(5, 17))


def archive(path):
    with np.load(path, allow_pickle=False) as result:
        return dict(result)


def scalar(v):
    return v.item() if isinstance(v, np.ndarray) else v


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(v):
    return float(np.linalg.norm(v))


def relative(v, target):
    return norm(v) / max(norm(target), 1e-300)


def close(name, actual, expected, atol=3e-11, rtol=3e-10):
    if not np.allclose(actual, expected, rtol=rtol, atol=atol):
        raise ValueError(f"{name}: max abs difference {np.max(abs(actual - expected)):.6g}")


def green(x, y, k):
    radii = np.linalg.norm(x[:, None] - y[None, :], axis=-1)
    nonzero = radii > 0
    result = np.full(radii.shape, 0.25j, complex)
    result[nonzero] = 1j / 4 * hankel1(0, k * radii[nonzero])
    return result


class DiskReplay:
    """Use a fresh dense I-XG solve without self absorption or iterative fallback."""
    def __init__(self, public, heldout):
        self.side = scalar(public["coarse_side"])
        width = scalar(public["domain_width"])
        k = scalar(public["wavenumber"])
        spacing = width / self.side
        self.coeff = k**2 * spacing**2
        axis = np.linspace((-width + spacing) / 2, (width - spacing) / 2, self.side)
        x, y = np.meshgrid(axis, axis)
        self.centers = np.c_[x.ravel(), y.ravel()]
        radius = k * spacing / np.sqrt(np.pi)
        self.g = green(self.centers, self.centers, k) * 2 * j1(radius) / radius
        self.g.flat[::len(self.g) + 1] = (1j * np.pi * radius / 2 * hankel1(1, radius) - 1) / self.coeff
        ports = public["port_positions"]
        probes = heldout["probe_positions"]
        self.go = green(ports, ports, k)
        self.gho = green(probes, ports, k)
        self.gi = green(self.centers, ports, k)
        self.ghi = green(probes, self.centers, k)
        self.c = public["rx_coupling"]
        self.ch = scalar(heldout["probe_coupling"])
        self.a = scalar(public["incident_amplitude"])
        self.eye = np.eye(len(ports))
        close("independent G_oo", self.go, public["Goo"])
        close("independent G_ho", self.gho, heldout["Gho"])

    def current(self, chi, *, evaluate_total=False):
        strength = self.coeff * chi.ravel()
        active = np.flatnonzero(strength)
        q = np.zeros_like(self.gi)
        if len(active):
            q[active] = solve(np.eye(len(active)) - strength[active, None] * self.g[np.ix_(active, active)],
                              strength[active, None] * self.gi[active], check_finite=False)
        if not evaluate_total:
            return q, None, None
        total = self.gi + self.g @ q
        current_residual = np.linalg.norm(q - strength[:, None] * total, axis=0)
        current_residual /= np.maximum(np.linalg.norm(q, axis=0), 1e-300)
        return q, total, float(current_residual.max())

    def response(self, ports_increment, probe_increment, d):
        m = np.diag(d) - self.go - ports_increment
        k = solve(m, self.eye, check_finite=False)
        b = self.a * (self.eye + 1j * self.c[:, None] * k * self.c)
        probe = 1j * self.a * self.ch * (self.gho + probe_increment) @ (k * self.c)
        return b, probe, k

    def replay(self, chi, d, *, evaluate_total=False):
        q, total, residual = self.current(chi, evaluate_total=evaluate_total)
        h, ph = self.gi.T @ q, self.ghi @ q
        b, probe, k = self.response(h, ph, d)
        return b, probe, k, h, total, residual


def load_observation(row, data_dir):
    obs_id = row["observation_id"]
    files = {name: data_dir / name / (obs_id + ".npz") for name in ("public", "heldout", "audit", "oracle")}
    files = {name: archive(path) for name, path in files.items()}
    for name, arrays in files.items():
        if scalar(arrays["observation_id"]) != obs_id:
            raise ValueError(f"{name} observation ID mismatch: {obs_id}")
    return files["public"], files["heldout"], files["audit"], files["oracle"]


def identifiability(engine, b, k, total, sigma):
    left = engine.c[:, None] * k
    right = k * engine.c
    nuisance = -1j * engine.a * (left[:, :, None] * right[None, :, :]).transpose(0, 2, 1)
    nuisance = nuisance.reshape(b.size, len(k))
    nuisance_real = np.block([[nuisance.real, -nuisance.imag],
                              [nuisance.imag, nuisance.real]]) / sigma
    q, _ = np.linalg.qr(nuisance_real, mode="reduced")
    e = total @ right
    material = (1j * engine.a * engine.coeff * e.T[:, None, :] * e.T[None, :, :]).reshape(b.size, -1)
    stacked = np.vstack((material.real, material.imag)) / sigma
    projected = stacked - q @ (q.T @ stacked)
    sv = svdvals(projected, check_finite=False)
    return {
        "nuisance_singular_values": svdvals(nuisance_real, check_finite=False).tolist(),
        "projected_material_singular_values": sv.tolist(),
        "projected_material_rank_rtol_1e_9": int(sum(sv > 1e-9 * sv[0])),
        "projected_material_singular_values_gt_1": int(sum(sv > 1)),
        "projected_frobenius_ratio": relative(projected, stacked),
        "rank_limit_real_reciprocal_after_nuisance": len(k) * (len(k) - 1),
    }


def audit_fine(truth, geometry):
    side = scalar(geometry["fine_side"])
    chi = truth["chi_fine"].ravel()
    small = truth["chi_coarse"]
    check = chi.reshape(small.shape[0], 3, small.shape[1], 3).mean((1, 3))
    close("fine area restriction", check, small)
    current = truth["current_per_unit_outer"]
    active = truth["fine_active_indices"]
    if not np.array_equal(np.flatnonzero(chi), active):
        raise ValueError("saved fine active indices disagree with nonzero truth")
    io = geometry["fine_Gio"][active]
    ih = geometry["fine_Gih"][active]
    shift = abs(np.arange(1 - side, side))
    kernel = geometry["fine_Gii_pair_kernel"][np.ix_(shift, shift)]
    field = np.zeros((side**2, current.shape[1]), complex)
    field[active] = current
    field = fftconvolve(field.reshape(side, side, -1), kernel[..., None], mode="same", axes=(0, 1))
    field = field.reshape(side**2, -1)[active] + io
    strength = (scalar(geometry["wavenumber"]) * scalar(geometry["fine_cellwidth"]))**2 * chi[active]
    residuals = np.linalg.norm(current - strength[:, None] * field, axis=0)
    residuals /= np.linalg.norm(strength[:, None] * io, axis=0)
    close("fine state relative residual per incident port", residuals, truth["gmres_relative_residual"],
          atol=1e-14, rtol=1e-4)
    close("fine G_oi q feedback", io.T @ current, truth["material_port_interaction"])
    close("fine G_hi q feedback", ih.T @ current, truth["material_probe_interaction"])
    return {"fine_state_relative_residual_max": float(max(residuals)),
            "fine_state_rhs_count": current.shape[1],
            "fine_active_cell_count": len(active)}


def replay_observation(row, public, heldout, audit, oracle, truth, geometry, engine, truth_state, data_dir):
    obs_id, object_id, r, noise, drift = parse_row(row)
    d = oracle["d_true"]
    d_loss = -d.imag - 0.035
    material_index = int(truth["material_index"])
    physical_ids = public["port_ids"]
    close("training physical port index", physical_ids, np.arange(0, 48, 48 // r))
    angles = 2 * np.pi / 48 * (physical_ids + 0.5)
    close("training physical port coordinate", public["port_positions"], 1.48 * np.c_[np.cos(angles), np.sin(angles)])
    angles = 2 * np.pi / 8 * (np.arange(8) + 0.375)
    close("probe position", heldout["probe_positions"], 1.68 * np.c_[np.cos(angles), np.sin(angles)])
    close("feed constants", public["rx_coupling"], np.sqrt(0.07))
    close("reference norm", engine.a * np.sqrt(r), 1.0)
    if drift == "random":
        rng = np.random.default_rng(np.random.SeedSequence([2026120101, material_index]))
        expected = rng.uniform(-0.2, 0.22, 48) - 1j * (0.035 + rng.uniform(0.01, 0.045, 48))
        close("frozen random drift", d, expected[physical_ids])
    else:
        scan = archive(data_dir / "audit" / f"stress_scan_r{r}.npz")
        close("stress d absorption", d_loss, 0.0)
        close("stress d argmin", d.real, scan["reactance_scan"][np.argmin(scan["empty_sigma_min"])])
    slots = np.searchsorted(geometry["port_ids"], physical_ids)
    fine_h = truth["material_port_interaction"][np.ix_(slots, slots)]
    fine_probe = truth["material_probe_interaction"][:, slots]
    b, h, k = engine.response(fine_h, fine_probe, d)
    b0, h0, k0 = engine.response(0, 0, d)
    for key, expect, actual in (
        ("training clean", audit["raw_clean"], b), ("training empty", audit["raw_empty"], b0),
        ("K clean", audit["K_clean"], k), ("K empty", audit["K_empty"], k0),
        ("heldout clean", heldout["raw_probe_clean"], h), ("heldout empty", heldout["raw_probe_empty"], h0),
        ("S clean", audit["S_clean"], b / engine.a),
        ("M loaded", audit["impedance_clean"], np.diag(d) - engine.go - fine_h),
        ("M empty", audit["impedance_empty"], np.diag(d) - engine.go),
    ):
        close(key, actual, expect)

    sigma = scalar(public["raw_sigma"])
    close("raw noise sigma", sigma, noise / (100 * r))
    for seed, shape, key, sigma_noise, difference in (
        (2026120102, (r, r), "standard_noise", audit["raw_noise"], public["raw_obs"] - b),
        (2026120103, (8, r), "standard_probe_noise", heldout["raw_probe_noise"], heldout["raw_probe_obs"] - h),
    ):
        rng = np.random.default_rng(np.random.SeedSequence([seed, material_index, r, int(drift != "random")]))
        z = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)
        close(key, audit[key], z)
        close(key + " scaled", sigma_noise, sigma * z)
        close(key + " difference", difference, sigma * z)
    close("raw-to-K transformation", public["K_obs"],
          (public["raw_obs"] / engine.a - engine.eye) / (1j * engine.c[:, None] * engine.c))
    bc, hc, _ = truth_state[:3]
    emitted = engine.a * engine.eye
    k_noise = public["K_obs"] - k
    explicit_error = solve(public["K_obs"], np.eye(r), check_finite=False) - np.asarray(audit["impedance_clean"])
    explicit_error = explicit_error - np.diag(np.diag(explicit_error))
    offdiag_target = fine_h - np.diag(np.diag(fine_h))
    return dict(observation_id=obs_id, object_id=object_id, r=r, noise_percent=noise, drift=drift,
                family=row["family"], raw_sigma=sigma,
                fine_projected_coarse_truth_clean_mismatch=relative(bc - b, b),
                fine_projected_coarse_truth_target_mismatch=relative(bc - b, b - b0),
                fine_projected_coarse_truth_clean_mismatch_incident=norm(bc - b),
                fine_projected_coarse_truth_heldout_clean_mismatch=relative(hc - h, h),
                fine_projected_coarse_truth_heldout_target_mismatch=relative(hc - h, h - h0),
                actual_training_noise_incident=relative(audit["raw_noise"], emitted),
                actual_training_noise_total=relative(audit["raw_noise"], b),
                actual_training_noise_scattered=relative(audit["raw_noise"], b - emitted),
                actual_training_noise_target=relative(audit["raw_noise"], b - b0),
                actual_holdout_noise_total=relative(heldout["raw_probe_noise"], h),
                actual_holdout_noise_target=relative(heldout["raw_probe_noise"], h - h0),
                Kobs_condition=float(np.linalg.cond(public["K_obs"])),
                training_K_noise_relative=relative(k_noise, k),
                noise_offdiagonal_inverse_relative_target=relative(explicit_error, offdiag_target),
                noise_antisymmetric_relative_energy=norm(audit["raw_noise"] - audit["raw_noise"].T)**2 /
                    (4 * norm(audit["raw_noise"])**2),
                M_loaded_condition=float(np.linalg.cond(audit["impedance_clean"])),
                M_empty_condition=float(np.linalg.cond(audit["impedance_empty"])),
                M_loaded_sigma_min=float(svdvals(np.diag(d) - engine.go - fine_h)[-1]),
                M_empty_sigma_min=float(svdvals(np.diag(d) - engine.go)[-1]),
                d_re_min=float(d.real.min()), d_re_max=float(d.real.max()),
                absorption_min=float(d_loss.min()), absorption_max=float(d_loss.max()),
                clean_S_max_singular=float(svdvals(b / engine.a)[0]),
                clean_K_reciprocity=relative(k - k.T, k))


def parse_row(row):
    obs_id = row["observation_id"]
    match = ID.fullmatch(obs_id)
    object_id, r, noise, drift = match.groups()
    keys = ("object_id", "array_size", "noise_percent", "drift")
    values = (object_id, int(r), int(noise), drift)
    if any(row[k] != v for k, v in zip(keys, values)):
        raise ValueError(f"manifest observation metadata mismatch {obs_id}")
    return (obs_id,) + values


def train_metrics(b, k, feedback, d, public, engine, chi, total):
    residual = b - public["raw_obs"]
    raw_loss = 0.5 * norm(residual)**2
    sigma = scalar(public["raw_sigma"])
    d_box = (abs(d.real) <= .3 + 1e-12) & (d.imag >= -.115 - 1e-12) & (d.imag <= -.035 + 1e-12)
    d_coordinate = np.r_[d.real / .3, (d.imag + .075) / .04]
    d_jacobian = ((-1j * engine.a) * (engine.c[:, None] * k)[:, :, None]
                  * (k * engine.c)[None, :, :]).transpose(0, 2, 1).reshape(-1, len(d))
    g = d_jacobian.conj().T @ residual.ravel()
    d_gradient = np.r_[.3 * g.real, .04 * g.imag]
    projected = d_coordinate - np.clip(d_coordinate - d_gradient, -1, 1)
    e = (total @ (k * engine.c)).T
    gradient = np.sum((residual.conj() @ e) * e, axis=0) * (1j * engine.a * engine.coeff)
    flat = chi.ravel()
    projected_chi = flat - np.clip(flat - gradient.real, 0, 20)
    return dict(raw_loss=raw_loss, raw_relative_fit=relative(residual, public["raw_obs"]),
                raw_absolute_fit=norm(residual),
                reduced_noise_energy=norm(residual)**2 / (b.size * sigma**2),
                S_max_singular=float(svdvals(b / engine.a, check_finite=False)[0]),
                K_reciprocity=relative(k - k.T, k),
                port_equilibrium=norm((np.diag(d) - engine.go - feedback) @ k - engine.eye) / np.sqrt(len(d)),
                d_box_violations=int(np.count_nonzero(~d_box)),
                d_bound_fraction=float(np.mean(abs(d_coordinate) >= 1 - 1e-10)),
                independent_d_projected_gradient=float(np.max(abs(projected))),
                independent_chi_raw_projected_gradient=float(np.max(abs(projected_chi))))


def disk_score(chi, target, threshold):
    inside = target > 0
    threshold *= target.max()
    true_support = target >= threshold
    pred_support = chi >= threshold
    side_connectivity = generate_binary_structure(2, 1)
    corner_connectivity = generate_binary_structure(2, 2)
    def topology(mask):
        components = label(mask, side_connectivity)[1]
        holes = label(binary_fill_holes(mask, structure=corner_connectivity) & ~mask, corner_connectivity)[1]
        return components, holes
    true_components, true_holes = topology(true_support)
    pred_components, pred_holes = topology(pred_support)
    union = true_support | pred_support
    return dict(whole=relative(chi - target, target),
                inside=relative(chi[inside] - target[inside], target[inside]),
                background=norm(chi[~inside]) / max(norm(target), 1e-300),
                background_fraction_of_true_inside_rms=(norm(chi[~inside]) /
                    max(norm(target[inside]) * np.sqrt(sum((~inside).ravel()) / max(sum(inside.ravel()), 1)), 1e-300)),
                iou=float(np.sum(true_support & pred_support) / max(np.sum(union), 1)),
                truth_peak=float(target.max()), support_threshold=float(threshold),
                true_components=true_components, true_holes=true_holes,
                pred_components=pred_components, pred_holes=pred_holes,
                target_mean_inside=float(target[inside].mean()), chi_mean_inside=float(chi[inside].mean()),
                target_peak_inside=float(target[inside].max()), chi_peak_inside=float(chi[inside].max()),
                chi_max=float(np.max(chi)), chi_min=float(np.min(chi)),
                chi_at_lower_fraction=float(np.mean(chi <= 1e-12)),
                chi_at_upper_fraction=float(np.mean(chi >= 20 - 1e-12)))


def projected_load_from_columns(z, q, port_gain):
    diagonal_gain = np.diag(port_gain)
    y = np.eye(len(z)) + z @ (q / port_gain)
    scaled_d = np.sum(z.conj() * y, axis=0) / np.sum(abs(z)**2, axis=0)
    return load_box(scaled_d * diagonal_gain)


def load_box(d):
    return np.clip(d.real, -.30, .30) + 1j * np.clip(d.imag, -.115, -.035)


def implicit_explicit_audit(arm, public, engine, feedback, d, candidate):
    if arm not in ("implicit", "implicit_gls", "explicit"):
        return dict(replay_optimized_objective=candidate["raw_loss"])
    q = engine.go + feedback
    port_gain = np.outer(engine.c, engine.c)
    z = (public["raw_obs"] / engine.a - engine.eye) / 1j
    if arm == "explicit":
        observed = z / port_gain
        full_inverse_residual = solve(observed, engine.eye, check_finite=False) + q
        close("explicit endpoint diagonal readout", d, load_box(np.diag(full_inverse_residual)), atol=2e-8)
        offdiag = full_inverse_residual - np.diag(np.diag(full_inverse_residual))
        gain = engine.a * np.sqrt(np.mean(port_gain**2)) * (norm(observed)**2 / len(observed))
        value = .5 * (gain * norm(offdiag))**2
        close("replay explicit objective", value, candidate["data_objective"], atol=5e-8)
        return dict(replay_optimized_objective=value)
    r = len(z)
    left = z @ ((np.diag(d) - q) / port_gain) - np.eye(r)
    if arm == "implicit":
        close("implicit endpoint diagonal profile", d,
              projected_load_from_columns(z, q, port_gain), atol=2e-8)
        value = .5 * (engine.a * norm(left))**2
        close("replay implicit objective", value, candidate["data_objective"], atol=5e-8)
        return dict(replay_optimized_objective=value)

    d_reference = projected_load_from_columns(z, engine.go, port_gain)
    whitener = solve((np.diag(d_reference) - engine.go) / port_gain, np.eye(r), check_finite=False)
    err = left @ whitener
    grad = np.diag(z.conj().T @ err @ whitener.conj().T) / np.diag(port_gain) * engine.a**2
    coord = np.r_[d.real / .3, (d.imag + .075) / .04]
    real_grad = np.r_[.3 * grad.real, .04 * grad.imag]
    projected = coord - np.clip(coord - real_grad, -1, 1)
    value = .5 * (engine.a * norm(err))**2
    close("replay feasible GLS objective", value, candidate["data_objective"], atol=5e-8)
    max_projected_gradient = float(np.max(abs(projected)))
    close("feasible GLS nuisance box KKT", max_projected_gradient, 0., atol=2e-8)
    return dict(replay_optimized_objective=value,
                independent_gls_projected_d_gradient=max_projected_gradient)


def read_candidates(row, public, heldout, audit, oracle, truth, engine, path, arm, threshold,
                    public_sha, data_dir, expected_budget):
    result = archive(path)
    receipt = json.loads(scalar(result["receipt"]))
    obs_id, object_id, r, noise, drift = parse_row(row)
    if (receipt["observation_id"], receipt["object_id"], receipt["arm"]) != (obs_id, object_id, arm):
        raise ValueError(f"unmatched endpoint receipt {path}")
    if receipt["resume_identity"][1] != public_sha:
        raise ValueError(f"endpoint used unmatched public observation {path}")
    expected_oracle_sha = sha(data_dir / "oracle" / (obs_id + ".npz")) if arm.startswith("oracle") else None
    if receipt["resume_identity"][2] != expected_oracle_sha:
        raise ValueError(f"endpoint Oracle access mismatch {path}")
    trajectory = receipt["trajectory"]
    identity = receipt["resume_identity"]
    official_budget = expected_budget
    close("budget", receipt["time_limit_wall_seconds"], official_budget)
    if receipt["time_limit_cpu_seconds"] is not None or identity[4] != official_budget or identity[5] is not None:
        raise ValueError(f"budget identity mismatch {path}")
    close("zero common initial contrast", receipt["options"]["chi_initial"], 0.)
    close("common material upper bound", receipt["options"]["chi_upper"], 20.)
    close("zero priors", (receipt["options"]["prior_smooth"], receipt["options"]["prior_tv"]), (0., 0.))
    if arm in NATIVE:
        expected = dict(fourier_sides=[4, 7, 10], beta=[4., 1., .25], cycles_per_stage=100,
                        max_iterations=300, dpcs_rtol=.01, audit_every=8, coefficient_tol=1e-6)
        if receipt["native_options"] != expected:
            raise ValueError(f"native CIE options differ from frozen ones {path}")
    if arm == "raw_profile":
        close("profile sweep count configured", receipt["options"]["profile_sweeps"], 5)
        close("profile tolerance configured", receipt["options"]["profile_pgtol"], 2e-7)
    late = [x for x in trajectory if x["wall_seconds"] > receipt["time_limit_wall_seconds"]]
    if any(curr["wall_seconds"] < prev["wall_seconds"] for prev, curr in zip(trajectory, trajectory[1:])):
        raise ValueError(f"unordered trajectory {path}")
    cache = None
    rows = []
    for prefix, selection, proportion in (("", "selected", 1), ("half_", "selected_half", .5)):
        candidate = receipt[selection]
        budget = proportion * receipt["time_limit_wall_seconds"]
        eligible = [x for x in trajectory if x["wall_seconds"] <= budget]
        expected = min(eligible, key=lambda x: x["objective"]) if eligible else None
        candidate_late = candidate is not None and candidate["wall_seconds"] > budget
        if candidate != expected and not candidate_late:
            raise ValueError(f"endpoint is not selected by accepted objective within deadline {path}/{prefix}")
        late_selection_s = candidate["wall_seconds"] if candidate_late else None
        if candidate_late:
            candidate = None
        out = dict(observation_id=obs_id, object_id=object_id, r=r, noise_percent=noise, drift=drift,
                   family=row["family"], method=arm, budget_seconds=budget, status=receipt["status"],
                   stop_reason=receipt["stop_reason"], wall_seconds=receipt["wall_seconds"],
                   cpu_seconds=receipt["cpu_seconds"], accepted=len(eligible),
                   optimizer_iterations=receipt["optimizer_iterations"],
                   profile_incomplete_evaluations=receipt["method_counts"].get("raw_profile_incomplete_evaluations"),
                   profile_sweep_count=receipt["method_counts"].get("raw_profile_sweeps"),
                   profile_failed_linear_steps=receipt["method_counts"].get("raw_profile_failed_linear_steps"),
                   profile_rejected_steps=receipt["method_counts"].get("raw_profile_rejected_steps"),
                   highest_reported_current_residual=receipt["highest_current_residual"],
                   process_timing_late_evals=receipt["budget_checks"]["evaluated_after_deadline"],
                   receipt_late_accepted_count=len(late), receipt_late_selected_wall_seconds=late_selection_s,
                   last_eligible_best_iteration=(expected["iteration"] if expected else None),
                   prediction_source=path.parents[1].name)
        if candidate_late:
            out["status"] = "OUT_OF_BUDGET_SELECTED_ARRAY"
        if candidate is not None:
            chi = result[prefix + "chi"]
            d = result[prefix + "d"]
            if chi.min() < -1e-12 or chi.max() > 20 + 1e-12:
                raise ValueError(f"material box violated {path}/{prefix}")
            if arm.startswith("oracle"):
                close("Oracle endpoint d", d, oracle["d_true"], atol=1e-13)
            if arm.startswith("blind"):
                close("nominal endpoint d", d, public["d_nominal"], atol=1e-13)
            if cache is not None and np.array_equal(cache[0], chi) and np.array_equal(cache[1], d):
                b, probe, k, feedback, total, current_residual = cache[2]
            else:
                replay = engine.replay(chi, d, evaluate_total=True)
                b, probe, k, feedback, total, current_residual = replay
                cache = chi, d, replay
            replay_deltas = {}
            for key, live in (("b_pred", b), ("K_pred", k), ("H_pred", feedback)):
                saved = result[prefix + key]
                replay_deltas["replay_" + key + "_relative"] = relative(saved - live, live)
                close(f"{path.name}/{prefix + key}", saved, live, atol=5e-7, rtol=1e-6)
            _, empty_probe, _ = engine.response(0, 0, d)
            clean = heldout["raw_probe_clean"]
            expected_innovation = clean - heldout["raw_probe_empty"]
            metrics = train_metrics(b, k, feedback, d, public, engine, chi, total)
            close("recomputed raw loss", metrics["raw_loss"], candidate["raw_loss"], atol=5e-8)
            if arm == "raw_profile":
                close("independent nuisance projected gradient", metrics["independent_d_projected_gradient"],
                      candidate["profile_projected_gradient"], atol=2e-8)
            if arm not in ("implicit", "implicit_gls", "explicit"):
                gradient = metrics["independent_chi_raw_projected_gradient"]
                if arm == "joint":
                    gradient = max(gradient, metrics["independent_d_projected_gradient"])
                close("independent raw projected gradient", gradient, candidate["projected_gradient_inf"],
                      atol=2e-8)
            objective_audit = implicit_explicit_audit(arm, public, engine, feedback, d, candidate)
            out.update(disk_score(chi, truth["chi_coarse"], threshold), **metrics, **replay_deltas, **objective_audit,
                       has_candidate=True, selected_wall_seconds=candidate["wall_seconds"],
                       selected_cpu_seconds=candidate["cpu_seconds"], selected_iteration=candidate["iteration"],
                       training_objective=candidate["objective"],
                       reported_profile_projected_gradient=candidate["profile_projected_gradient"],
                       reported_projected_gradient=candidate["projected_gradient_inf"],
                       reported_current_residual=candidate["current_residual"],
                       independent_current_residual=current_residual,
                       holdout_clean=relative(probe - clean, clean),
                       holdout_noisy=relative(probe - heldout["raw_probe_obs"], heldout["raw_probe_obs"]),
                       holdout_innovation=relative((probe - empty_probe) - expected_innovation, expected_innovation),
                       training_clean=relative(b - audit["raw_clean"], audit["raw_clean"]),
                       d_relative_error=relative(d - oracle["d_true"], oracle["d_true"]))
        else:
            out["has_candidate"] = False
        rows.append(out)
    return rows


def dump_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def dump_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="independent")
    parser.add_argument("--threshold", type=float, default=.5, help="fraction of offline peak real contrast χ")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--skip-rank", action="store_true")
    parser.add_argument("--select", default=".*")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--expected-budget", type=float, default=4.)
    parser.add_argument("--prediction-dir", action="append", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    data_dir = args.data_dir.resolve()
    generation = json.loads((data_dir / "audit/generation_receipt.json").read_text())
    public_rows = json.loads((data_dir / "public/observations.json").read_text())
    full_rows = {row["observation_id"]: row for row in generation["observations"]}
    expected = {f"mimo_{object_id}__r{r}__n{noise:02d}__{drift}"
                for object_id in OBJECTS for r in (16, 24) for noise in (1, 3, 5, 10)
                for drift in (("random", "empty_tuned") if object_id == "new_eccentric_shell" else ("random",))}
    for folder in ("public", "oracle", "heldout", "audit"):
        found = {path.stem for path in (data_dir / folder).glob("mimo_*.npz")}
        if found != expected:
            raise ValueError(f"{folder}: unexpected observations {sorted(found ^ expected)}")
    if set(full_rows) != expected or {row["observation_id"] for row in public_rows} != expected:
        raise ValueError("generation/public manifests disagree with pre-specified observations")
    if {path.stem for path in (data_dir / "truth").glob("*.npz")} != set(OBJECTS):
        raise ValueError("unexpected materials")
    selected = re.compile(args.select)
    geo = archive(data_dir / "audit/fine_geometry.npz")
    paths = args.prediction_dir or [ROOT / "predictions_core", ROOT / "predictions_native"]
    chunkdir = REVIEW / f"{args.label}_chunks"
    chunkdir.mkdir(exist_ok=True)
    cases, rows, fine, rank = [], [], {}, {}
    candidate_counts = {}
    schedule_checks = {}
    for path in paths:
        schedule_path = path / "schedule.json"
        if not schedule_path.is_file():
            continue
        schedule = json.loads(schedule_path.read_text())
        if (schedule["workers"] != 4 or schedule["wall_budget_seconds"] != args.expected_budget or
                schedule["cpu_budget_seconds"] is not None or
                any(value != "1" for value in schedule["env"].values())):
            raise ValueError(f"schedule differs from common timing configuration {path}")
        schedule_checks[path.name] = schedule
    replay_identity = [sha(Path(__file__)), args.threshold, args.skip_rank, str(data_dir),
                       args.expected_budget, [str(path.resolve()) for path in paths]]
    allowed_public = {"observation_id", "object_id", "frequency_hz", "wavenumber", "domain_width",
                      "coarse_side", "port_positions", "port_ids", "Goo", "d_nominal", "K_obs",
                      "raw_obs", "rx_coupling", "incident_amplitude", "raw_sigma", "noise_fraction"}
    for obj in OBJECTS:
        cohort = [row for row in full_rows.values()
                  if row["object_id"] == obj and selected.search(row["observation_id"])]
        if not cohort:
            continue
        truth = archive(data_dir / "truth" / f"{obj}.npz")
        fine[obj] = audit_fine(truth, geo)
        engines = {}
        states = {}
        for row in cohort:
            obs_id, object_id, r, noise, drift = parse_row(row)
            public_path = data_dir / "public" / (obs_id + ".npz")
            expected_sha = row["public_sha256"]
            if expected_sha != sha(public_path):
                raise ValueError(f"public data SHA mismatch {public_path}")
            found = dict((f.stem, f) for path in paths for f in (path / obs_id).glob("*.npz"))
            if args.data_only:
                found = {}
            candidate_counts[obs_id] = sorted(found)
            candidate_hashes = {arm: sha(path) for arm, path in found.items()}
            chunkpath = chunkdir / (obs_id + ".json")
            old = json.loads(chunkpath.read_text()) if args.resume and chunkpath.exists() else {}
            if old.get("replay_identity") != replay_identity:
                old = {}
            previous = {arm: values for arm, values in old.get("scores", {}).items()
                        if old.get("candidate_hashes", {}).get(arm) == candidate_hashes.get(arm)}
            if sorted(previous) == sorted(found) and old:
                cases.append(old["case"])
                rows.extend(v for arm in found for v in previous[arm])
                rank.update(old.get("rank", {}))
                continue
            public, heldout, audit, oracle = load_observation(row, data_dir)
            if set(public) != allowed_public or set(oracle) != {"observation_id", "d_true"}:
                raise ValueError(f"unexpected public/Oracle field {obs_id}")
            if r not in engines:
                engines[r] = DiskReplay(public, heldout)
            engine = engines[r]
            drift_key = r, drift
            if drift_key not in states:
                states[drift_key] = engine.replay(truth["chi_coarse"], oracle["d_true"], evaluate_total=True)
            truth_state = states[drift_key]
            ck = replay_observation(row, public, heldout, audit, oracle, truth, geo, engine, truth_state, data_dir)
            cases.append(ck)
            rank_row = {}
            if not args.skip_rank and noise == 3 and (
                obj in ("austria_eps4_400MHz", "s2d_005", "new_eccentric_shell")
            ):
                rank_row[obs_id] = identifiability(engine, truth_state[0], truth_state[2], truth_state[4],
                                                  scalar(public["raw_sigma"]))
            rank.update(rank_row)
            scores = {arm: previous.get(arm) or read_candidates(
                row, public, heldout, audit, oracle, truth, engine, path, arm, args.threshold,
                    expected_sha, data_dir, args.expected_budget)
                for arm, path in found.items()}
            for arm, scored in scores.items():
                for result in scored:
                    result["prediction_sha256"] = candidate_hashes[arm]
            rows.extend(v for arm in found for v in scores[arm])
            dump_json(chunkpath, dict(case=ck, scores=scores, rank=rank_row, replay_identity=replay_identity,
                                      candidate_hashes=candidate_hashes))
        print(f"{obj}: {len(cohort)} cases, cumulative {len(rows)} candidate score rows", flush=True)
    dump_csv(REVIEW / f"{args.label}_cases.csv", cases)
    dump_csv(REVIEW / f"{args.label}_metrics.csv", rows)
    dump_json(REVIEW / f"{args.label}_rank.json", rank)
    dump_json(REVIEW / f"{args.label}_audit.json", dict(
        fine=fine, candidate_arms=candidate_counts, data_rows=len(cases), candidate_rows=len(rows),
        support_threshold=args.threshold, replay_wall_seconds=perf_counter() - start,
        selected=args.select, schedules=schedule_checks,
    ))


if __name__ == "__main__":
    main()
