"""Compute local train-to-hold amplification using sealed candidate and query geometry."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from shell_contract import (ARTIFACTS, FIT, HELD, atomic_json, group_geometry, read_packet)
from chart_front import ChartConfig, predict
from design import real_rows


def rank_diagnostic(task):
    root, identity = task
    fit = read_packet(root / "online" / f"{identity}.npz")
    queries = read_packet(root / "query" / f"{identity}.npz", "query")
    rows = []
    with threadpool_limits(limits=1):
        for arm in ("trace_dual", "trace_conformal"):
            source = root / "candidates" / identity / (arm + ".json")
            if not (root / "predictions" / identity / (arm + ".npz")).is_file():
                raise FileNotFoundError(f"Missing frozen output for {identity}/{arm}")
            candidate = json.loads(source.read_text())
            cfg, x = ChartConfig(**candidate["cfg"]), np.asarray(candidate["x"])
            jacobian = [
                real_rows(predict(x, *group_geometry(packet, name), cfg, jac=True)[1])
                for packet, names in ((fit, FIT), (queries, HELD)) for name in names
            ]
            train = np.vstack(jacobian[:len(FIT)])
            _, s, vh = np.linalg.svd(train, full_matrices=False)
            keep = s > s[0] * 1.e-11
            row = dict(id=identity, arm=arm, directions=len(x), rank=int(keep.sum()),
                       relative_min_singular=float(s[-1]/s[0]))
            for name, j in zip(HELD, jacobian[len(FIT):], strict=True):
                held = j @ vh.T
                null_sensitive = bool(np.any(np.abs(held[:, ~keep]) > 1.e-8))
                propagated = held[:, keep] / s[keep]
                row[name + "_null_sensitive"] = null_sensitive
                row[name + "_peak_gain"] = None if null_sensitive else float(np.linalg.norm(propagated, ord=2))
                row[name + "_rms_noise_gain"] = float(np.linalg.norm(propagated, ord="fro") / np.sqrt(len(j)))
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ARTIFACTS)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    ids = [f.stem for f in sorted((args.root / "online").glob("*.npz"))]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for result in pool.map(rank_diagnostic, ((args.root, identity) for identity in ids)) for row in result]
    atomic_json(args.root / "sealed_ranks.json", rows)
