"""Re-solve four frozen adaptive materials with the independent Cartesian MFS."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from shell_contract import (ARTIFACTS, FRESH, HELD, REFERENCE_GATE, atomic_json, atomic_npz,
                            group_geometry, polar_modes, read_packet)
from chart_front import ChartConfig, surfaces_at
from issue_reference import REFERENCE_ENV, collect_frequency
from vector_reference import frame


class ChartGeometry:
    """Read only the physical geometry from a candidate, independent of its field basis."""

    def __init__(self, x, cfg):
        self.x, self.cfg = x, cfg
        self.cached = {}

    def at(self, u):
        key = u.tobytes()
        if key in self.cached:
            return self.cached[key]
        surfaces, eps, _ = surfaces_at(self.x, self.cfg, directions=u)
        azimuth = np.arctan2(u[:, 1], u[:, 0])
        polar = np.arctan2(np.hypot(u[:, 0], u[:, 1]), u[:, 2])
        ct, st = np.cos(polar), np.sin(polar)
        cp, sp = np.cos(azimuth), np.sin(azimuth)
        spherical = np.stack((np.stack((ct*cp, ct*sp, -st), axis=1),
                              np.stack((-sp, cp, np.zeros(len(u))), axis=1)), axis=1)
        cartesian = frame(u)
        change = np.einsum("qid,qjd->qij", cartesian, spherical)
        radii = []
        for wall in surfaces:
            slope = (change @ wall.slope[..., None])[..., 0]
            radii.append((wall.r, cartesian + slope[..., None] * u[:, None, :]))
        self.cached[key] = radii, eps
        return self.cached[key]

    def as_domains(self, ray):
        geometry, eps = self.at(ray)
        walls = [self.wall(i) for i in range(len(geometry))]
        return dict(kind="shell" if self.cfg.shell else "stress_smooth",
                    center=self.x[:3], surfaces=walls, epsilon=[[v.real, v.imag] for v in eps])

    def wall(self, index):
        return lambda u: self.at(u)[0][index]


def evaluate(task):
    root, identity = task
    output = root / "independent_readout" / identity
    final = output / "receipt.json"
    if final.exists():
        return json.loads(final.read_text())
    candidate = json.loads((root / "retained_inputs" / identity / "trace_dual.json").read_text())
    if (candidate["id"], candidate["arm"]) != (identity, "trace_dual"):
        raise ValueError("Incorrect candidate in independent readout")
    x, cfg = np.asarray(candidate["x"]), ChartConfig(**candidate["cfg"])
    question = read_packet(root / "retained_inputs" / f"{identity}.npz", "query")
    chart = ChartGeometry(x, cfg)
    phantom = chart.as_domains(np.array([[.1, .0, np.sqrt(.99)]]))
    data = {}
    pairs = {}
    levels = {}
    start = perf_counter()
    with threadpool_limits(limits=1):
        for name in HELD:
            f, directions = group_geometry(question, name)
            tx, pol = polar_modes(directions)
            batch = (f, [(name, directions, slice(None))], tx, pol)
            current, previous, trail = collect_frequency(root, identity, phantom, batch,
                                                          "independent_readout/reference")
            data[name] = current[name]
            data[name + "_coarser"] = previous[name]
            pairs[name] = trail[-1]["raw_wave_pair_rms_sigma"][name]
            levels[name] = trail
    qualified = max(pairs.values()) <= REFERENCE_GATE
    cost = perf_counter() - start
    atomic_npz(output / "predictions.npz", identity=identity, arm="trace_dual", readout_seconds=cost, **data)
    receipt = dict(id=identity, arm="trace_dual", qualified=qualified, pairs_sigma=pairs,
                   levels=levels, platform=REFERENCE_ENV, elapsed_seconds=cost)
    atomic_json(final, receipt)
    print(identity, "candidate reference gate", max(pairs.values()), "seconds", cost, flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ARTIFACTS)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--ids", nargs="+", choices=FRESH, default=FRESH)
    args = parser.parse_args()
    if not Path("/content").is_dir() or not Path("/dev/nvidia0").exists():
        raise RuntimeError("High-order independent readout belongs to an allocated Colab GPU runtime")
    with ProcessPoolExecutor(args.jobs) as workers:
        list(workers.map(evaluate, [(args.root, identity) for identity in args.ids]))
