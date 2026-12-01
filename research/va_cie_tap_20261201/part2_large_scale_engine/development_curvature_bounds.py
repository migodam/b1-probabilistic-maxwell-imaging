"""Offline bounds for all updates in a tested two-direction contrast polygon."""
import argparse
import json
from pathlib import Path

import numpy as np

import assets
from development_curvature import RADII, _minimize, feasible_polygon
from large_data import _atomic_json, coords
from multiband_data import load_offline


def bounds(data, source):
    record = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    case, side = record["case"], record["side"]
    truth = load_offline(data, case, side).material.ravel()
    with np.load(source.with_suffix(".npz"), allow_pickle=False) as arrays:
        material, directions = arrays["initial"], arrays["directions"]
    roi = (coords(side)**2).sum(1) <= .25
    polygon, down, up = feasible_polygon(directions, material, 20.*roi, max(RADII))
    v = np.asarray(polygon)
    minimum = material+(directions@v.T).min(axis=1)
    maximum = material+(directions@v.T).max(axis=1)
    threshold = .5*truth.max()
    support = truth > threshold
    fudge = 1e-10
    possible_true_positive = (support & (maximum >= threshold-fudge)).sum()
    unavoidable_false_positive = (~support & (minimum > threshold+fudge)).sum()
    bound_iou = possible_true_positive/(support.sum()+unavoidable_false_positive)

    def best_error(mask):
        basis = directions[mask]
        initial_diff = (material-truth)[mask]
        delta = _minimize(basis.T@initial_diff, basis.T@basis, polygon, directions, down, up)
        err = np.linalg.norm(basis@delta+initial_diff)/np.linalg.norm(truth[mask])
        return max(0., float(err)-fudge)

    all_pixels = np.ones_like(truth, dtype=bool)
    lower = best_error(all_pixels)
    internal = best_error(truth > .1*truth.max())
    theory = record["theory"]
    gn = np.asarray(theory["gauss_newton"])+np.asarray(theory["prior_hessian"])
    c = np.asarray(theory["residual_weighted_curvature"])
    eig, vectors = np.linalg.eigh(gn)
    relative = None
    if eig.min() > 0:
        inverse_root = (vectors*eig**-.5)@vectors.T
        relative = float(np.linalg.norm(inverse_root@c@inverse_root, ord=2))
    return dict(case=case, side=side, max_contrast_step=max(RADII), polygon_vertices=len(polygon),
                full_material_l2_lower_bound=lower, interior_l2_lower_bound=internal,
                iou_upper_bound=float(bound_iou),
                certified_no_joint_success=bool(lower > .5 or internal > .5 or bound_iou < .7),
                original_training_start=record["starts_from_dbim_phi"],
                comparable_hessian_relative_curvature=relative,
                retained_step_euclidean_angle_deg=record["direction_angle_degrees"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--sources", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = [bounds(args.data, source) for source in args.sources]
    _atomic_json(args.out, {"cases": results})
    print(results)
