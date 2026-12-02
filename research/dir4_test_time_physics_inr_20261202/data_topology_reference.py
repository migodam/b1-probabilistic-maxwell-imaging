"""Privately reproduce the parent SRAP fine field and save independent ports."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from data_online import HERE, ROOT, read_json, write_json, write_npz
from data_topology import ARRAYS, PARENT_ARRAYS, parent_clean, parent_fit


PRIVATE = HERE / "data" / "private_topology"


def reproduce(index_and_output):
    index, output = index_and_output
    unit = f"s2d_{index:03}"
    receipt = output / f"{unit}.json"
    if receipt.is_file() and (output / f"{unit}.npz").is_file():
        return read_json(receipt)
    worktree = ROOT / "research/delegated/max_struct_r1/r8_worktree"
    for path in (worktree, ROOT):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from research.srap_cie_array_study_20261121 import data2d as parent

    start = perf_counter()
    n = 96
    axes = [name.upper().replace("X20", "x20") for name in PARENT_ARRAYS]
    op = parent.SyntheticOperators(n, axes)
    family_order = np.random.default_rng(parent.FAMILY_SEED).permutation(np.repeat(np.arange(6), 4))
    chi = parent.random_material(op.fine_centers, index, int(family_order[index-1]))
    held_theta = np.deg2rad(12.7 + 45 * np.arange(8))
    held_rx_xy = 4.05 * parent.unit_from_degrees(7.9 + 22.5 * np.arange(16))
    dirs = np.stack((np.cos(held_theta), np.sin(held_theta)), axis=0)
    held_b = np.exp(1j * op.k * (op.fine_centers @ dirs))
    held_s = parent.operators(op.fine_centers, None, held_rx_xy, parent.WIDTH / n,
                              op.k, dense=False)["S"]
    b = np.concatenate((op.fine_e, held_b), axis=1)
    s = np.concatenate((op.fine_s, held_s), axis=0)
    clean, cost = parent.history.fine_solve(chi, b, s, op.green.apply, op.green.diagonal)
    errors = {}
    for name in ARRAYS[:-1]:
        _, _, arrays = parent_fit(unit, name)
        exact, _ = parent_clean(unit, name, arrays)
        key = axes[PARENT_ARRAYS.index(name)]
        replay = clean[np.ix_(op.rx_ids[key], op.tx_ids[key])]
        errors[name] = float(np.linalg.norm(replay - exact) / np.linalg.norm(exact))
    if max(errors.values()) > 1e-6:
        raise ValueError(f"96² parent replay exceeds qualification tolerance for {unit}: {errors}")
    write_npz(output / f"{unit}.npz", material_fine=chi.reshape(n, n).T.copy(),
              held_y=clean[-16:, -8:], held_theta=held_theta, held_rx_xy=held_rx_xy,
              held_tx_ids=100 + np.arange(8), held_rx_ids=100 + np.arange(16))
    record = dict(unit=unit, wall_s=perf_counter() - start, parent_relative_errors=errors, **cost)
    write_json(receipt, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PRIVATE)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(i, args.out) for i in range(1, 25)]
        records = []
        for row in pool.map(reproduce, jobs):
            records.append(row)
            print(f"{row['unit']} 96² latent parent and held ports replayed in {row['wall_s']:.2f}s",
                  flush=True)
    write_json(args.out / "manifest.json", dict(objects=records))


if __name__ == "__main__":
    main()
