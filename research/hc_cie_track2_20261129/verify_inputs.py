"""Independently replay archived train/holdout channels and FFT Green actions."""
from collections import Counter
import json
import sys
from pathlib import Path

from solver import HERE, dense_green, norm2
from inputs_model import (CASE_IDS, CLEAN, LEGACY, MEASURED, R13, TOP_RUNS, _path,
                          load, load_heldout, load_truth)

import numpy as np
from scipy.special import hankel1, jv

sys.path.insert(0, str(HERE/"inputs/reference"))
from research.research_max_struct_r8.src.fresnel_adapter import load_file
from research.research_max_struct_r8.src.paper_physics import EqualAreaGreen


def err(actual, expected):
    return np.sqrt(norm2(actual-expected) / max(norm2(expected), 1e-300))


def direct_rows(case, k, indices):
    x = case.centers[indices, None, :] - case.centers[None, :, :]
    radius = np.linalg.norm(x, axis=2)
    rows = (.5j*np.pi*k*case.radius*jv(1, k*case.radius)
            * hankel1(0, k*np.where(radius == 0, 1, radius)))
    rows[radius == 0] = (.5j*np.pi*k*case.radius*hankel1(1, k*case.radius) - 1)
    return rows


def main():
    rng = np.random.default_rng(2026112904)
    records = {}
    case0 = load(LEGACY)
    archived_top = TOP_RUNS/"public/austria_eps3p5_400MHz_limited180.npz"
    with np.load(_path(LEGACY), allow_pickle=False) as initial, np.load(archived_top, allow_pickle=False) as top:
        if not all(np.array_equal(initial[k], top[k]) for k in ("E", "S", "Y", "k", "centers", "radius", "delta")):
            raise ValueError("Legacy and TOP half-aperture observations differ")
    for key in CASE_IDS:
        case = load(key)
        j = rng.standard_normal((case.n, 3)) + 1j*rng.standard_normal((case.n, 3))
        noise = rng.standard_normal(j.shape) + 1j*rng.standard_normal(j.shape)
        if key in R13:
            with np.load(_path(key), allow_pickle=False) as data:
                native = data["G"] @ j
        else:
            native = EqualAreaGreen(case.centers, case.shape, case.radius, case.k0, Counter()).apply(j)
        alpha = .22 * case.k0
        g0, ga = case.green(), case.green(alpha)
        rows = rng.choice(case.n, size=16, replace=False)
        adjoint_errors = [abs(np.vdot(g.apply(j), noise)-np.vdot(j,g.adjoint(noise))) /
                          max(abs(np.vdot(g.apply(j), noise)), 1e-300) for g in (g0, ga)]
        record = {"real_green_relative_error": err(g0.apply(j), native),
                  "complex_green_relative_error": err(ga.apply(j)[rows], direct_rows(case, case.k0+1j*alpha, rows)@j),
                  "max_adjoint_relative_error": max(adjoint_errors)}
        if key == CLEAN:
            x = load_truth(key)
            A = -x[:, None]*dense_green(g0)
            A[np.diag_indices(case.n)] += 1
            reconstructed = case.S @ np.linalg.solve(A, x[:,None]*case.B)
            record["clean_observation_replay_error"] = err(reconstructed, case.Y)
            if not np.array_equal(case0.B, case.B) or not np.array_equal(case0.S, case.S):
                raise ValueError("Clean counterfactual altered acquisition")
        if key in MEASURED:
            _, original, _ = load_file(Path(case.metadata["measurement_source"]), float(case.metadata["frequency"])/1e9)
            held = load_heldout(key)
            seen = case.metadata["train_sources"]
            unseen = case.metadata["held_sources"]
            for data, sources in ((case, seen), (held, unseen)):
                values = original[:, np.asarray(sources) - 1]
                if not np.array_equal(np.isfinite(values), data.mask):
                    raise ValueError(f"Measured mask mismatch: {key}")
                if not np.array_equal(values[data.mask], data.Y[data.mask]):
                    raise ValueError(f"Complex port mismatch: {key}")
            if set(seen) & set(unseen):
                raise ValueError(f"Training source reused for holdout: {key}")
            record["raw_receivers_and_values_exact"] = True
        for name, value in record.items():
            if name.endswith("error") and value > 1e-9:
                raise ValueError(f"Error in {key} {name}: {value}")
        records[key] = record
    path = HERE/"results/verify_inputs.json"
    path.write_text(json.dumps({"conditions": records, "status": "passed"}, indent=2)+"\n")
    print(path)


if __name__ == "__main__":
    main()
