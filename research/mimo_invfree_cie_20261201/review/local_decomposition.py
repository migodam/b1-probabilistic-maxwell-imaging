"""Split fixed-case grid discrepancy and B material error using local directions."""
import argparse
import json
from pathlib import Path

from replay import DATA, REVIEW, ROOT, DiskReplay, archive, norm
import numpy as np
from scipy.linalg import svd


FIXED_OBJECTS = ("austria_eps4_400MHz", "s2d_005", "new_eccentric_shell")
RTOL = 1e-9


def energy_share(component, full):
    return float(norm(component)**2 / max(norm(full)**2, 1e-300))


def project(q, x):
    return q @ (q.T @ x)


def stacked(matrix, scale):
    return np.concatenate((matrix.real, matrix.imag), axis=0) / scale


def split_case(data_dir, core_dir, obs_id, obj):
    name = obs_id + ".npz"
    public = archive(data_dir / "public" / name)
    heldout = archive(data_dir / "heldout" / name)
    d = archive(data_dir / "oracle" / name)["d_true"]
    fine = archive(data_dir / "audit" / name)["raw_clean"]
    truth = archive(data_dir / "truth" / (obj + ".npz"))["chi_coarse"]
    solver = DiskReplay(public, heldout)
    b, h, k, _, total, _ = solver.replay(truth, d, evaluate_total=True)
    sigma = float(public["raw_sigma"])
    wc, ca = k * solver.c, solver.c[:, None] * k
    derivative_d = (-1j * solver.a * np.einsum("ip,pj->ijp", ca, wc)).reshape(b.size, len(d))
    real_d = np.block([[derivative_d.real, -derivative_d.imag],
                       [derivative_d.imag, derivative_d.real]]) / sigma
    q = np.linalg.qr(real_d, mode="reduced")[0]
    f = (total @ wc).T
    derivative_m = (1j * solver.a * solver.coeff * np.einsum("ik,jk->ijk", f, f)).reshape(b.size, -1)
    jac = stacked(derivative_m, sigma)
    jac_projected = jac - project(q, jac)
    u, s, vh = svd(jac_projected, full_matrices=False, check_finite=False)
    numerically_resolved = s > RTOL * s[0]
    stable = (s > 1.) & numerically_resolved
    weak = numerically_resolved & ~stable

    difference = stacked((fine - b).ravel(), sigma)
    nuisance = project(q, difference)
    projected = difference - nuisance
    stable_e = project(u[:, stable], projected)
    weak_e = project(u[:, weak], projected)
    remainder = projected - stable_e - weak_e
    model_shares = dict(
        nuisance=energy_share(nuisance, difference),
        stable_material=energy_share(stable_e, difference),
        weak_material=energy_share(weak_e, difference),
        remaining=energy_share(remainder, difference),
    )
    discrepancy = abs(sum(model_shares.values()) - 1)
    if discrepancy > 1e-9:
        raise ValueError(f"energy grouping mismatch {obs_id}: {discrepancy}")
    b_raw = archive(core_dir / obs_id / "raw_profile.npz")
    receipt = json.loads(b_raw["receipt"].item())
    if receipt["selected"] is None or receipt["selected"]["wall_seconds"] > 4:
        raise ValueError(f"no valid independent B material at {obs_id}")
    error = (b_raw["chi"] - truth).ravel()
    return dict(
        coarse_to_fine_abs_training_norm=norm(b - fine),
        coarse_to_fine_clean_holdout_relative=norm(h - heldout["raw_probe_clean"]) /
            norm(heldout["raw_probe_clean"]),
        coarse_to_fine_holdout_target_relative=norm(h - heldout["raw_probe_clean"]) /
            norm(heldout["raw_probe_clean"] - heldout["raw_probe_empty"]),
        nuisance_rank=q.shape[1], stable_directions=int(sum(stable)), weak_directions=int(sum(weak)),
        fine_minus_coarse_training_total_squared_share=model_shares,
        fine_minus_coarse_training_postnuisance_squared_share=dict(
            stable_material=energy_share(stable_e, projected),
            weak_material=energy_share(weak_e, projected),
            remaining=energy_share(remainder, projected),
        ),
        B_material_error_stable_fraction=energy_share(vh[stable] @ error, error),
        B_material_error_weak_fraction=energy_share(vh[weak] @ error, error),
        B_material_error_remaining_fraction=max(0., 1. - energy_share(vh[numerically_resolved] @ error, error)),
        B_material_relative_l2=norm(error) / norm(truth),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--core-dir", type=Path, default=ROOT / "predictions_core")
    args = parser.parse_args()
    cases = {}
    for obj in FIXED_OBJECTS:
        for r in (16, 24):
            for drift in (("random", "empty_tuned") if obj == "new_eccentric_shell" else ("random",)):
                obs_id = f"mimo_{obj}__r{r}__n03__{drift}"
                cases[obs_id] = split_case(args.data_dir, args.core_dir, obs_id, obj)
                print(obs_id, cases[obs_id]["B_material_error_stable_fraction"], flush=True)
    out = dict(
        description=("Local real SVD at the 32² true material and true d. Fine-minus-coarse clean raw wave is "
                     "split along nuisance sensitivity, the orthogonalized stable (>1) or weak (<=1) "
                     "material directions, and the residual. This does not attribute nonlinear reconstruction error."),
        sigma_units=("Real and imaginary parts stacked and divided by complex RMS sigma_b; "
                     "componentwise standard deviation in these units is 1/sqrt(2)."),
        nuisance_projector="Full linearized real/imaginary load sensitivity, also at passive stress bounds.",
        stable_singular_threshold_in_complex_RMS_units=1.,
        nonzero_relative_singular_threshold=RTOL,
        cases=cases,
    )
    (REVIEW / "local_decomposition.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
