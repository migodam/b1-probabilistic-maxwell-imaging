"""Verify standalone blind inputs and the original Green convention using public fields."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import platform

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from generate import FFTGreen, _atomic_json, _kernel
from inputs import DATA, HERE, NOISE_LEVELS, cases, load_public, public_path
from physical import GreenFFT, disk_kernel


_ALLOWED_META = {
    "object_id", "role", "coarse", "fine", "k0", "electrical", "roi_width",
    "lengths_unit", "physics", "tx", "rx", "receiver_radius", "background_contrast",
    "nyquist_reference_2ka", "nyquist_radius", "noise", "author", "exposure",
    "observation_id", "noise_level",
}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def check_geometry(pub, meta, random):
    side = meta["coarse"]
    k, radius = float(pub["k0"]), float(pub["radius"])
    xy = pub["centers"]
    tx, rx = pub["tx_angles"], pub["rx_points"]
    assert pub["B"].shape == (side**2, meta["tx"])
    assert pub["S"].shape == (meta["rx"], side**2)
    assert pub["Y"].shape == (meta["rx"], meta["tx"]) == pub["mask"].shape
    assert pub["mask"].dtype == np.bool_ and pub["mask"].all()
    assert all(np.all(np.isfinite(pub[key])) for key in ("B", "S", "Y", "centers", "k0", "radius"))
    assert pub["delta"] > 0. and min(len(tx), len(rx)) > meta["nyquist_reference_2ka"]
    assert meta["fine"] == 2 * side
    assert np.allclose(np.linalg.norm(rx, axis=1), meta["receiver_radius"])
    assert np.isclose(2 * k * meta["nyquist_radius"], meta["nyquist_reference_2ka"])
    assert np.isclose(radius, (side * np.sqrt(np.pi))**-1)
    directions = np.c_[np.cos(tx), np.sin(tx)]
    probe_x = random.choice(len(xy), 60, replace=False)
    p = xy[probe_x]
    errors = dict(
        B=rel(pub["B"][probe_x], np.exp(1j * k * (p @ directions.T))),
        S=rel(pub["S"][:, probe_x], disk_kernel(np.linalg.norm(rx[:, None] - p[None], axis=2), k, radius)),
    )
    z = random.standard_normal((side**2, 3)) + 1j * random.standard_normal((side**2, 3))
    y = random.standard_normal(z.shape) + 1j * random.standard_normal(z.shape)
    old = FFTGreen(_kernel(xy, (side, side), radius, k), (side, side), Counter())
    new = GreenFFT(side, meta["roi_width"], k, radius)
    errors.update(
        original_green=rel(new.apply(z), old.apply(z)),
        original_adjoint=rel(new.adjoint(z), old.adjoint(z)),
        adjoint_identity=float(abs(np.vdot(y, new.apply(z)) - np.vdot(new.adjoint(y), z)) /
                               max(abs(np.vdot(y, new.apply(z))), 1e-300)),
    )
    assert max(errors.values()) < 1e-11, errors
    return errors


def verify(part):
    result = {}
    rng = np.random.default_rng(202611304456)
    for object_id, spec in cases().items():
        if part not in ("all", spec["role"]):
            continue
        row = dict(role=spec["role"], physical_width_lambda=spec["electrical"],
                   independent_unit=object_id, observations={})
        for index, noise in enumerate(NOISE_LEVELS):
            path = public_path(object_id, noise)
            pub, meta = load_public(path)
            assert set(meta) == _ALLOWED_META
            assert meta["object_id"] == object_id and meta["observation_id"] == path.stem
            assert meta["noise_level"] == noise
            assert np.iscomplexobj(pub["B"]) and np.iscomplexobj(pub["S"]) and np.iscomplexobj(pub["Y"])
            geo_checks = check_geometry(pub, meta, rng) if index == 0 else None
            row["observations"][path.stem] = dict(
                noise_level=noise, public_archive_sha256=sha(path), training_shape=list(pub["Y"].shape),
                inverse_grid=meta["coarse"], training_geometry_checks=geo_checks)
        result[object_id] = row
    return dict(status="PASS", verification="public keys, one-view schema, ports and original Green convention",
                host=platform.node(), part=part, independent_objects=len(result),
                observations=sum(len(row["observations"]) for row in result.values()), objects=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("pilot", "confirmation", "all"), default="all")
    args = parser.parse_args()
    result = verify(args.part)
    _atomic_json(HERE / f"INPUT_VERIFICATION_{args.part}.json", result)
    print(json.dumps({key: result[key] for key in ("status", "part", "independent_objects", "observations")}))


if __name__ == "__main__":
    main()
