"""Audit the frozen scan design on two preceding, public material anchors."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from shell_contract import ARTIFACTS, FIT, atomic_json
from chart_front import layout, predict
from design import GROUPS, design_anchors, real_rows, residualize


POOLS = {
    "repeat_base": ("base", "lo", "hi", "repeat"),
    "oblique_base": ("base", "lo", "hi", "ob1"),
    "repeat_high": ("base", "lo", "hi", "hi"),
    "frozen_oblique_high": FIT,
}


def audit(output):
    cfg, anchors = design_anchors()
    wall = layout(cfg).wall0
    interest = [4, 5, wall]
    nuisance = [i for i in range(len(anchors[0])) if i != wall]
    geometry = [i for i in range(len(anchors[0])) if i not in interest]
    results = {name: [] for name in POOLS}
    with threadpool_limits(limits=1):
        for x in anchors:
            rows = {group: real_rows(predict(x, *GROUPS[group], cfg, jac=True)[1])
                    for group in ("base", "lo", "hi", "ob1", "ob2")}
            rows["repeat"] = rows["base"]
            p = expit(x[wall])
            wall_scale = .10 * (1 - (.32 + .63 * p)) / (.63 * p * (1 - p))
            for name, blocks in POOLS.items():
                jac = np.vstack([rows[key] for key in blocks])
                profile = residualize(jac[:, [wall]], jac[:, nuisance])
                physics = residualize(jac[:, interest], jac[:, geometry]) * [1., .1, wall_scale]
                singular = np.linalg.svd(physics, compute_uv=False)
                results[name].append(dict(profiled_wall_10pct_sigma=float(np.linalg.norm(profile) * wall_scale),
                                          profiled_singular_values=singular.tolist(),
                                          real_rows=len(jac), transmitters=32))
    worst = {name: min(v["profiled_wall_10pct_sigma"] for v in anchors)
             for name, anchors in results.items()}
    atomic_json(output, dict(design_frozen=FIT, public_anchors=2, score=worst, rows=results,
                             strongest_profile_design=max(worst, key=worst.get)))
    print(worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "oed_public.json")
    audit(parser.parse_args().out)
