"""Explicit offline lookup for the portable Fresnel archive."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .bundle import OFFLINE_SCHEMA, archive, read_json


@lru_cache(maxsize=4)
def _manifest(root):
    spec = read_json(root / "manifest.json")
    if spec["schema"] != OFFLINE_SCHEMA:
        raise ValueError(f"Unsupported restored Fresnel archive: {root}")
    return spec


def load_measured(root, key, names):
    root = Path(root).expanduser().resolve()
    spec = _manifest(root)
    train = archive.load_case(key, bundle=(root / spec["training_bundle"]).resolve())
    splits = {}
    for name in names:
        filename = spec["files"][key][name]
        with np.load(root / "splits" / filename, allow_pickle=False) as raw:
            splits[name] = archive._make_case(
                key,
                train.case_id,
                train.suite,
                train.cohort,
                raw["B"],
                train.S,
                raw["Y"],
                train.centers,
                train.shape,
                train.radius,
                train.k0,
                mask=raw["mask"],
                source_ids=raw["source_ids"],
                receiver_ids=raw["receiver_ids"],
                kernel=train._kernel0,
                lower=train.lower,
                upper=train.upper,
                metadata=dict(train.metadata, split=name),
                measured=True,
            )
    return train, splits
