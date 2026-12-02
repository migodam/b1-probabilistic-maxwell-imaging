"""Prepare the frozen six-topology noise experiment using original SRAP fields."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from data_online import DEFAULT_OUT, ROOT, fit_fields, read_json, square_grid, write_json, write_npz, xy_order
from em import disk_kernel


SRAP = ROOT / "research/srap_cie_array_study_20261121/data"
PARENT_ARRAYS = (
    "pw360_10x20", "pw180_10x20", "pw120_10x20", "pw180_flip_rx_10x20",
    "ls_line_same_10x20", "ls_line_opposite_10x20", "ls_arc_10x20",
)
ARRAYS = (PARENT_ARRAYS[0], PARENT_ARRAYS[1], PARENT_ARRAYS[2], PARENT_ARRAYS[4],
          PARENT_ARRAYS[5], "pw360_random_missing_10x20")
NOISE = (.05, .10, .20, .30)
PARENT_SEED = 20261121023
MASK_SEED = 202612024
N = 32


@lru_cache(maxsize=1)
def parent_metadata():
    return {row["case"]: row for row in read_json(SRAP / "cases.json") if row["cohort"] == "confirmation"}


def parent_fit(unit, view):
    path = SRAP / "public" / f"{unit}__{view}.npz"
    with np.load(path, allow_pickle=False) as file:
        arrays = {key: file[key] for key in ("Y", "E", "S", "delta", "k", "centers")}
        raw = json.loads(file["case_json"].item())
    return path, raw, arrays


def parent_clean(unit, view, arrays):
    index = int(unit.rsplit("_", 1)[-1])
    original = arrays["Y"]
    rng = np.random.default_rng(np.random.SeedSequence([PARENT_SEED, index, PARENT_ARRAYS.index(view), 0]))
    d = rng.standard_normal(original.shape) + 1j * rng.standard_normal(original.shape)
    clean = original - d * (float(arrays["delta"]) / np.linalg.norm(d))
    level = float(arrays["delta"]) / np.linalg.norm(clean)
    if not np.isclose(level, .10, rtol=1e-12, atol=0):
        raise ValueError(f"Archived absolute noise and deterministic direction disagree for {unit} {view}")
    return clean, d


def _random_mask(unit, shape):
    index = int(unit.rsplit("_", 1)[-1])
    rng = np.random.default_rng(np.random.SeedSequence([MASK_SEED, index]))
    chosen = rng.choice(np.prod(shape), size=160, replace=False)
    mask = np.zeros(shape, dtype=bool)
    mask.flat[chosen] = True
    if not mask.any(0).all() or not mask.any(1).all():
        raise ValueError(f"Frozen random missingness completely removes a physical antenna for {unit}")
    return mask


def prepare_topology(out):
    root_manifest = read_json(out / "manifest.json")
    expected = {f"s2d_{i:03}" for i in range(1, 25)}
    if {row["object_id"] for row in parent_metadata().values()} != expected:
        raise ValueError("SRAP Main24 parent manifest does not contain exactly the 24 frozen objects")
    order = xy_order(N)
    rows = []
    for unit in sorted(expected):
        for view in ARRAYS:
            missing = view == ARRAYS[-1]
            parent = ARRAYS[0] if missing else view
            path, raw, arrays = parent_fit(unit, parent)
            if raw["fine"] != 96 or raw["side"] != N or raw["frequency"] != 400e6:
                raise ValueError("SRAP source contract differs from the frozen 96² scan design")
            clean, d = parent_clean(unit, parent, arrays)
            keep = _random_mask(unit, clean.shape) if missing else np.ones(clean.shape, dtype=bool)
            k, side = float(arrays["k"]), float(raw["width"])
            centers = arrays["centers"][order]
            if not np.array_equal(centers, square_grid(N, side)):
                raise ValueError("SRAP centers differ from canonical x-major cells")
            kernel = disk_kernel(N, k, side)
            b, s = arrays["E"][order], arrays["S"][:, order]
            source_ids, receiver_ids = np.arange(clean.shape[1]), np.arange(clean.shape[0])
            for noise in NOISE:
                absolute = noise * np.linalg.norm(clean[keep])
                orig = noise == .10 and not missing
                y = arrays["Y"] if orig else clean + absolute * d / np.linalg.norm(d[keep])
                key = f"{unit}__{view}__noise{round(noise*100):02}"
                fields = fit_fields(y, keep, source_ids, receiver_ids)
                write_npz(out / f"{key}.npz", **fields, b=b, s=s, kernel=kernel,
                          centers=centers, n=N, side=side, k=k, pol="TM",
                          chi_min=0., chi_max=20., noise_relative=noise,
                          m_init=np.zeros(N*N), noise_absolute=float(arrays["delta"]) if orig else absolute)
                rows.append(dict(id=key, parent_id=path.stem, unit=unit, lane="topology", pol="TM",
                                 n=N, fit_ports=int(keep.sum()), condition=view,
                                 source_path=str(path.relative_to(ROOT)),
                                 metadata=dict(noise_relative=noise, fine_side=96, nominal_frequency_hz=400e6,
                                               tx_kind=raw["tx_kind"], rx_xy=raw["rx_m"],
                                               tx_angles_deg=raw["tx_plane_wave_propagation_deg"],
                                               tx_xy=raw["tx_line_source_m"], tx_gain=raw.get("tx_line_source_gain")),
                                 provenance="srap_main24 original 10% Y" if orig else "srap_main24 paired noise/mask view",
                                 exposure="24 historically evaluated materials"))
    if len(rows) != 576:
        raise ValueError("Incomplete topology-by-noise crossing")
    root_manifest["observations"] = [r for r in root_manifest["observations"] if r["lane"] != "topology"] + rows
    write_json(out / "manifest.json", root_manifest)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    rows = prepare_topology(args.out.resolve())
    print(f"Prepared {len(rows)} frozen topology/noise views from 24 archived SRAP materials")
