"""Pack only public acquisition files, with bitwise shared geometry by grid."""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

import numpy as np
import threadpoolctl

from inputs import HERE, GEOMETRY_KEYS, NOISE_LEVELS, cases, load_public, public_path
from run_inversion import write_npz


def pack(part, archive):
    roster = cases()
    stage = archive.parent / ("stage_" + part)
    online = stage / "data" / "online"
    online.mkdir(parents=True, exist_ok=True)
    geometry = {}
    for object_id, meta in roster.items():
        if part != "all" and meta["role"] != part:
            continue
        side = meta["coarse"]
        for noise in NOISE_LEVELS:
            path = public_path(object_id, noise)
            if not path.is_file():
                raise FileNotFoundError(path)
            public, meta = load_public(path)
            if not np.all(public["mask"]):
                raise ValueError("Only a complete acquisition can share this geometry")
            geometry_name = f"ports_{side}.npz"
            ports = {key: public[key] for key in GEOMETRY_KEYS}
            if side not in geometry:
                geometry[side] = ports
                write_npz(online / geometry_name, **ports)
            else:
                if any(not np.array_equal(a, geometry[side][k]) for k, a in ports.items()):
                    raise ValueError(f"{path.name} differs from shared array geometry")
            with np.load(path, allow_pickle=False) as source:
                write_npz(online / path.name, Y=source["Y"], delta=source["delta"],
                          metadata=source["metadata"], geometry=np.asarray(geometry_name))
            packed, packed_meta = load_public(online / path.name)
            if meta != packed_meta or any(not np.array_equal(packed[k], public[k]) for k in public):
                raise ValueError(f"Online transport changed {path.name}")
    code = ("batch.py", "cie.py", "focus.py", "physical.py", "run_inversion.py", "inputs.py", "compute_cores.py")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for name in code:
            bundle.write(HERE / name, name)
        bundle.write(Path(threadpoolctl.__file__), "threadpoolctl.py")
        bundle.write(HERE / "data" / "registry.json", "data/registry.json")
        for path in sorted(online.glob("*.npz")):
            bundle.write(path, path.relative_to(stage).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--part", choices=("pilot", "confirmation", "all"), default="all")
    args = parser.parse_args()
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    pack(args.part, args.archive)


if __name__ == "__main__":
    main()
