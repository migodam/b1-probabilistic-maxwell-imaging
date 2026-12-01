"""Export exact offline scoring assets independently of the online input path."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def bundle_file(root, key, side=None, frequency=None):
    suffix = (f"__side{side}" if side is not None else "") + (f"__band{frequency}" if frequency is not None else "")
    return Path(root) / f"{key}{suffix}.npz"


def read_reference(file):
    from offline_track3 import Holdout, OfflineReference

    with np.load(file, allow_pickle=False) as archive:
        splits = json.loads(archive["splits"].item())
        raw = []
        for i, split in enumerate(splits):
            fields = [archive[f"{i}_{key}"] for key in ("B", "S", "Y", "mask", "source_ids", "receiver_ids")]
            optional = f"{i}_clean"
            raw.append(Holdout(split, *fields, archive[optional] if optional in archive else None))
        material = archive["material"] if "material" in archive else None
        fine = archive["material_fine"] if "material_fine" in archive else None
        return OfflineReference(archive["object_id"].item(), material, tuple(raw), fine)


def write_reference(file, reference):
    content = {"object_id": reference.object_id,
               "splits": json.dumps([p.split for p in reference.holdouts])}
    if reference.material is not None:
        content["material"] = reference.material
    if reference.material_fine is not None:
        content["material_fine"] = reference.material_fine
    for i, split in enumerate(reference.holdouts):
        for field in ("B", "S", "Y", "mask", "source_ids", "receiver_ids", "clean"):
            value = getattr(split, field)
            if value is not None:
                content[f"{i}_{field}"] = value
    temporary = file.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **content)
    temporary.replace(file)


def main():
    from inputs_track3 import FRESNEL_IDS, LARGE_IDS, stage1_ids, stage2_ids
    from offline_track3 import load_offline

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include-fresh-after-seal", type=Path, metavar="FROZEN_RUN_MANIFEST")
    p.add_argument("--include-local-fresnel", action="store_true")
    args = p.parse_args()
    fresh = args.include_fresh_after_seal is not None
    if fresh and "finished" not in json.loads(args.include_fresh_after_seal.read_text()):
        p.error("the independent fresh run must already be sealed")
    args.out.mkdir(parents=True, exist_ok=True)
    keys = tuple(dict.fromkeys(stage1_ids() + stage2_ids(include_fresh=fresh)))
    for key in keys:
        if key in FRESNEL_IDS and not args.include_local_fresnel:
            continue
        views = (None, 64, 96) if key == LARGE_IDS[0] else (None,)
        for side in views:
            file = bundle_file(args.out, key, side=side)
            if not file.is_file():
                reference = load_offline(key, side=side)
                write_reference(file, reference)


if __name__ == "__main__":
    main()
