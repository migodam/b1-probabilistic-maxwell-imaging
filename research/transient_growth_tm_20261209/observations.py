"""Freeze the paired Austria measurements and evaluate the original TM model."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
PARENT = ROOT / "research/tm_scattering_pathology_20261202"
sys.path.append(str(PARENT))

from physics import CoarseTM, points
from specimens import acquisition, material, WIDTH, K

GRID = 64
FINE = 96
CASES = {"austria_c0p5": 0.5, "austria_c2": 2.0, "austria_c4": 4.0}
LEVELS = (0.001, 0.01, 0.02)
SEEDS = (8301, 8302, 8303)
KS = (3, 40, 130)
HORIZONS = (1, 3, 5, 10)
STEPS = 200
MF = 5
RTOL = 0.10
BETA = 2.0
TRAIN = np.s_[:32, :16]
HELD = np.s_[32:, 16:]


def project(values):
    """Conservative piecewise-constant averages from 96² onto 64²."""
    coarse = np.linspace(0, 1, GRID + 1)
    fine = np.linspace(0, 1, FINE + 1)
    overlap = np.minimum(coarse[1:, None], fine[None, 1:])
    overlap -= np.maximum(coarse[:-1, None], fine[None, :-1])
    overlap = np.maximum(overlap, 0) * GRID
    field = values.reshape(FINE, FINE, -1)
    out = np.einsum("ai,ijs,bj->abs", overlap, field, overlap, optimize=True)
    return out.reshape(GRID**2, *values.shape[1:])


def prepare(path):
    path.mkdir(parents=True, exist_ok=True)
    from fine import FineTM

    tx, rx = acquisition()
    parent_path = PARENT / "data/private/austria.npz"
    with np.load(parent_path, allow_pickle=False) as parent:
        shape = parent["chi_fine"].ravel() / 4.0
        assert np.array_equal(parent["source_angles"], tx)
        assert np.array_equal(parent["receivers_xy"], rx)
        assert np.array_equal(shape, material("austria", points(FINE, WIDTH))["chi"] / 4)
        y_parent = parent["Y_clean"]
    source_info = json.loads((PARENT / "data/manifest.json").read_text())
    parent_receipt = source_info["solves"]["austria"]["coupled"]
    model = FineTM(FINE, WIDTH, K, tx, rx)
    for key, contrast in CASES.items():
        result = model.solve(contrast * shape)
        y = result["Y"]
        parent_rel = None
        if contrast == 4.0:
            parent_rel = np.linalg.norm(y - y_parent) / np.linalg.norm(y_parent)
            if parent_rel > 3e-10:
                raise ValueError(f"Historical Austria replay differs by {parent_rel}")
            y = y_parent
        np.savez_compressed(path / f"{key}.npz", x=project(contrast * shape),
                            j=project(result["J"]), e=project(result["U"]), y=y,
                            angles=tx, receivers=rx, width=WIDTH, k=K, contrast=contrast)
        print(key, "96-grid original residual", result["max_relative_residual"],
              "historical wave difference", parent_rel, flush=True)
        detail = dict(contrast=contrast, reference_grid=FINE, inversion_grid=GRID,
                      source="parent clean wave" if contrast == 4.0 else "96² paired reference solve",
                      parent="tm_scattering_pathology_20261202/austria__full",
                      parent_residual=parent_receipt["max_relative_residual"] if contrast == 4.0 else None,
                      historical_replay_relative_difference=parent_rel,
                      max_reference_residual=result["max_relative_residual"],
                      reference_wall_s=result["wall_s"], reference_iterations=result["gmres_iterations"],
                      seeds=SEEDS, noise_levels=LEVELS)
        (path / f"{key}.json").write_text(json.dumps(detail, indent=2) + "\n")


def load(path, case):
    with np.load(path / f"{case}.npz", allow_pickle=False) as source:
        return dict(source)


def model_for(observation, all_ports=False):
    tx, rx = observation["angles"], observation["receivers"]
    if not all_ports:
        tx, rx = tx[:16], rx[:32]
    return CoarseTM(GRID, float(observation["width"]), float(observation["k"]), tx, rx)


def noise(seed, shape):
    random = np.random.default_rng(seed)
    direction = random.standard_normal(shape) + 1j * random.standard_normal(shape)
    return direction / np.linalg.norm(direction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    prepare(parser.parse_args().folder)
