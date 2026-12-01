"""Independent support-restricted dense TM square-pulse verification."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve
from scipy.special import hankel1, j1


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
PRIOR = HERE.parent / "tm_scattering_pathology_20261202"
CASES = ("strong_weak", "closed_shell")
VIEWS = {
    "full": np.s_[:32, :16], "half": np.s_[:16, :8],
    "independent_probe": np.s_[32:48, 16:24], "opposite_half": np.s_[16:32, 8:16],
}


def nodes_01(order):
    nodes, weights = leggauss(order)
    return (nodes + 1) / 2, weights / 2


def norm(array):
    return float(np.linalg.norm(array))


def rel(test, reference):
    return norm(test - reference) / norm(reference)


def centrosymmetric_kernel(side, h, k):
    """Cell-pair integral via displacement density and a Duffy self rule."""
    iy, ix = np.indices((side, side))
    ix, iy = ix.ravel(), iy.ravel()
    g = np.zeros(side * side, complex)
    unit_nodes, unit_weights = nodes_01(144)
    u, t = np.meshgrid(unit_nodes, unit_nodes, indexing="ij")
    weights = unit_weights[:, None] * unit_weights[None, :]
    self_radius = k * h * u * np.sqrt(1 + t**2)
    g[0] = np.sum(8 * weights * u * (1 - u) * (1 - u * t) * hankel1(0, self_radius))
    for mask, order in (((np.maximum(ix, iy) == 1), 52), ((np.maximum(ix, iy) >= 2), 9)):
        nodes, weights = nodes_01(order)
        distances = np.r_[-nodes, nodes]
        weighted_density = np.tile(weights * (1 - nodes), 2)
        values = np.zeros(mask.sum(), complex)
        for dx, wx in zip(distances, weighted_density, strict=True):
            radius = k * h * np.hypot(ix[mask, None] + dx, iy[mask, None] + distances[None, :])
            values += wx * (hankel1(0, radius) @ weighted_density)
        g[mask] = values
    g = g.reshape(side, side)
    return ((g + g.T) / 2) * (0.25j * (k * h)**2)


def coarse_disk_kernel(side, h, k):
    iy, ix = np.indices((side, side))
    radii = (k * h) * np.hypot(ix, iy)
    radii[0, 0] = 1
    ka = k * h / np.sqrt(np.pi)
    factor = 0.5j * np.pi * ka * j1(ka)
    kernel = factor * hankel1(0, radii)
    kernel[0, 0] = 0.5j * np.pi * ka * hankel1(1, ka) - 1
    return kernel, factor


class DenseTM:
    def __init__(self, side, width, k, tx, rx, square=True):
        start, cpu = perf_counter(), process_time()
        self.side = side
        self.h = width / side
        self.k = k
        axis = (np.arange(side) + .5) * self.h - width / 2
        self.x = np.tile(axis, side)
        self.y = np.repeat(axis, side)
        cx, cy = np.cos(tx), np.sin(tx)
        self.incident = np.exp(-1j * k * (self.x[:, None] * cx + self.y[:, None] * cy))
        rel_x = self.x[None, :] - rx[:, :1]
        rel_y = self.y[None, :] - rx[:, 1:]
        if square:
            self.kernel = centrosymmetric_kernel(side, self.h, k)
            self.incident *= np.sinc(k * self.h * cx / (2 * np.pi)) * np.sinc(k * self.h * cy / (2 * np.pi))
            nodes, weights = leggauss(12)
            self.port = np.zeros_like(rel_x, dtype=complex)
            for dx, wx in zip(nodes, weights, strict=True):
                for dy, wy in zip(nodes, weights, strict=True):
                    radial = k * np.hypot(rel_x + dx * self.h / 2, rel_y + dy * self.h / 2)
                    self.port += (wx * wy) * hankel1(0, radial)
            self.port *= 0.25j * (k * self.h)**2 / 4
        else:
            self.kernel, factor = coarse_disk_kernel(side, self.h, k)
            self.port = factor * hankel1(0, k * np.hypot(rel_x, rel_y))
        self.setup_wall_s = perf_counter() - start
        self.setup_cpu_s = process_time() - cpu

    def green(self, rows, cols):
        row_y, row_x = np.divmod(rows, self.side)
        col_y, col_x = np.divmod(cols, self.side)
        return self.kernel[abs(row_y[:, None] - col_y), abs(row_x[:, None] - col_x)]

    def full_state(self, chi, rhs=None):
        """Independent dense solve of (I-G diag(chi)) E = rhs."""
        start, cpu = perf_counter(), process_time()
        chi = np.asarray(chi).ravel()
        active = np.flatnonzero(chi)
        drive = self.incident if rhs is None else rhs
        restricted = np.diag(np.ones(len(active))) - self.green(active, active) * chi[active]
        interior = drive[active].copy()
        if len(active):
            interior = solve(restricted, interior, assume_a="gen", check_finite=False)
        current = np.zeros_like(drive)
        current[active] = chi[active, None] * interior
        prediction = self.port[:, active] @ current[active]
        interaction = self.green(np.arange(chi.size), active) @ current[active]
        field = drive + interaction
        field[active] = interior
        defect = field - drive - interaction
        relative = np.linalg.norm(defect, axis=0) / np.linalg.norm(drive, axis=0)
        current_defect = chi[:, None] * defect
        current_scale = np.linalg.norm(chi[:, None] * drive, axis=0)
        current_relative = np.linalg.norm(current_defect, axis=0) / np.maximum(current_scale, np.finfo(float).tiny)
        return prediction, field, current, {
            "restricted_size": int(active.size),
            "field_residual_max_full_incident_normalization": float(relative.max(initial=0)),
            "current_residual_max": float(current_relative.max(initial=0)),
            "wall_s": perf_counter() - start, "cpu_s": process_time() - cpu,
        }


def material(case, model):
    x, y = model.x, model.y
    if case == "strong_weak":
        host = np.hypot(x + .46, y + .07) <= .55
        feature = np.hypot(x - .47, y + .07) <= .18
        return 5 * host.astype(float), .4 * feature, host, feature
    radius = np.hypot(x, y)
    host = (radius >= .70) & (radius <= .94)
    feature = np.hypot(x - .14, y + .14) <= .16
    return 4.5 * host, .6 * feature, host, feature


def check(prior, results, arrays):
    records = {"cases": {}, "comparison_tolerances": {
        "saved_port_relative_l2": 1e-7, "reconstructed_label_linf": 1e-14, "relative_equilibrium_residual": 1e-11,
    }}
    for case in CASES:
        with np.load(prior / "data" / "private" / f"{case}.npz", allow_pickle=False) as archive:
            saved = dict(archive)
        with np.load(prior / "data" / "public" / f"{case}__full.npz", allow_pickle=False) as archive:
            k, width = float(archive["k"]), float(archive["width"])
            sigma_full = float(archive["noise_sigma"])
        fine = DenseTM(96, width, k, saved["source_angles"], saved["receivers_xy"])
        host, weak, host_mask, weak_mask = material(case, fine)
        truth = host + weak
        y_with, e_with, j_with, with_work = fine.full_state(truth)
        y_host, e_host, j_host, host_work = fine.full_state(host)
        y_weak_only, _, _, weak_work = fine.full_state(weak)
        displacement = y_with - y_host
        direct_weak = fine.port[:, weak_mask] @ j_with[weak_mask]
        feedback = fine.port[:, host_mask] @ (j_with - j_host)[host_mask]
        block = lambda x: x.reshape(32, 3, 32, 3).mean((1, 3)).ravel()
        labels = {
            "fine_truth_linf": float(np.max(abs(truth.reshape(96, 96) - saved["chi_fine"]))),
            "fine_feature_mask_different": int(np.count_nonzero(weak_mask.reshape(96, 96) != saved["feature_fine"])),
            "fine_host_mask_different": int(np.count_nonzero(host_mask.reshape(96, 96) != saved["strong_fine"])),
            "coarse_truth_linf": float(np.max(abs(block(truth) - saved["chi_true"]))),
            "coarse_host_linf": float(np.max(abs(block(host) - saved["chi_null"]))),
            "removed_fine_cell_count": int(weak_mask.sum()), "host_fine_cell_count": int(host_mask.sum()),
            "deleted_chi_exact": np.unique(weak[weak_mask]).tolist(),
        }
        coarse = DenseTM(32, width, k, saved["source_angles"], saved["receivers_xy"], square=False)
        cy_true, *_ = coarse.full_state(block(truth))
        cy_host, *_ = coarse.full_state(block(host))
        record = {
            "official_observation_family": "tm_scattering_pathology_20261202",
            "observable_version": "tm96-square-tm32-disk-c28-r087",
            "solver": "96x96 square cell Galerkin, analytic support, dense direct LU",
            "setup_wall_s": fine.setup_wall_s, "setup_cpu_s": fine.setup_cpu_s,
            "with_target": with_work, "host_only": host_work, "isolated_target": weak_work, "label_audit": labels,
            "relative_to_saved": {
                "port_with_l2": rel(y_with, saved["Y_clean"]),
                "port_host_l2": rel(y_host, saved["Y_null"]),
                "port_delta_l2": rel(displacement, saved["Y_clean"] - saved["Y_null"]),
                "port_direct_weak_l2": rel(direct_weak, saved["Y_weak"]),
                "port_feedback_l2": rel(feedback, saved["Y_host_delta"]),
                "coarse_port_with_l2": rel(cy_true, saved["Y_coarse"]),
                "coarse_port_host_l2": rel(cy_host, saved["Y_null_coarse"]),
            },
            "algebraic_port_split_relative": rel(direct_weak + feedback, displacement), "views": {},
        }
        for view, ids in VIEWS.items():
            dy, direct, fb, delta_coarse = displacement[ids], direct_weak[ids], feedback[ids], (cy_true-cy_host)[ids]
            y0 = y_host[ids]
            original_with, original_without = saved["Y_clean"][ids], saved["Y_null"][ids]
            metrics = {
                "port_delta_l2": norm(dy), "port_with_l2": norm(y_with[ids]), "port_host_l2": norm(y0),
                "port_delta_rel_saved_l2": rel(dy, original_with - original_without),
                "weak_direct_to_host_coupled_current_energy": (norm(j_with[weak_mask, ids[1]]) / norm(j_with[host_mask, ids[1]]))**2,
                "feedback_to_weak_direct_port_norm": norm(fb) / norm(direct),
                "feedback_weak_direct_real_cosine": float(np.vdot(fb, direct).real) / (norm(fb) * norm(direct)),
                "host_illumination_intensity_incident_ratio": float(np.mean(
                    np.mean(abs(e_host[weak_mask, ids[1]])**2, axis=0) /
                    np.mean(abs(fine.incident[weak_mask, ids[1]])**2, axis=0))),
                "net_to_isolated_port_norm": norm(dy) / norm(y_weak_only[ids]),
                "coarse_fine_true_port_l2": rel(cy_true[ids], y_with[ids]),
                "coarse_fine_host_port_l2": rel(cy_host[ids], y0),
                "delta_coarse_fine_real_cosine": float(np.vdot(dy, delta_coarse).real) / (norm(dy) * norm(delta_coarse)),
            }
            if view in {"full", "half"}:
                with np.load(prior / "data" / "public" / f"{case}__{view}.npz", allow_pickle=False) as archive:
                    sigma, observed = float(archive["noise_sigma"]), archive["Y"]
                sd = sigma / np.sqrt(2)
                metrics.update(
                    official_observation_id=f"{case}__{view}", sigma_complex=sigma, known_pair_d=norm(dy)/sd,
                    known_pair_d_at_full_sigma=norm(dy)/(sigma_full/np.sqrt(2)),
                    signed_true_coarse_error_over_noise_sd=float(np.vdot(dy, cy_true[ids] - y_with[ids]).real)/(norm(dy)*sd),
                    signed_host_coarse_error_over_noise_sd=float(np.vdot(dy, cy_host[ids] - y0).real)/(norm(dy)*sd),
                    observed_real_matched_score=float(np.vdot(dy, observed-y0).real)/(norm(dy)*sd),
                    observed_fine_log_likelihood_ratio=(norm(observed-y0)**2-norm(observed-y_with[ids])**2)/sigma**2,
                    observed_coarse_log_likelihood_ratio=(norm(observed-cy_host[ids])**2-norm(observed-cy_true[ids])**2)/sigma**2,
                )
            record["views"][view] = metrics
        np.savez_compressed(arrays / f"review_fine_{case}.npz", with_target=y_with, host_only=y_host,
                            target_only=y_weak_only, delta=displacement, feedback=feedback, direct_weak=direct_weak,
                            coarse_with_target=cy_true, coarse_host_only=cy_host,
                            offline_host_chi=host.reshape(96, 96), offline_true_chi=truth.reshape(96, 96))
        assert max(record["relative_to_saved"].values()) < 1e-7, (case, record)
        assert max(labels[key] for key in labels if key.endswith(("_linf", "_different"))) < 1e-14, (case, labels)
        assert max(x["field_residual_max_full_incident_normalization"] for x in (with_work, host_work, weak_work)) < 1e-11
        records["cases"][case] = record

    with (prior / "results" / "detectability.csv").open() as source:
        official = {(row["case"], row["aperture"]): row for row in csv.DictReader(source)
                    if row["test"] == "primary_feature"}
    for case, record in records["cases"].items():
        for view in ("full", "half"):
            measurements = record["views"][view]
            previous = official[case, view]
            for new, old in (
                ("known_pair_d", "directional_snr"),
                ("known_pair_d_at_full_sigma", "directional_snr_at_full_sigma"),
                ("coarse_fine_true_port_l2", "coarse_truth_to_fine_relative"),
                ("signed_true_coarse_error_over_noise_sd", "coarse_mismatch_on_template_noise_sd"),
                ("observed_fine_log_likelihood_ratio", "fine_log_likelihood_ratio"),
            ):
                assert np.isclose(measurements[new], float(previous[old]), atol=1e-6, rtol=1e-7), (case, view, new)
    results.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--results", type=Path, default=HERE / "results" / "review_fine.json")
    parser.add_argument("--arrays", type=Path, default=PROJECT / ".artifacts" / HERE.name / "review")
    args = parser.parse_args()
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.arrays.mkdir(parents=True, exist_ok=True)
    check(args.prior, args.results, args.arrays)
