"""Transfer blind CPU jobs and return material audit snapshots from a second host."""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

from acquire import HERE, TRACK4, WORKSPACE
from invert import endpoint_path, jobs, manifest_rows
from physics import SRAP, legacy
import numpy as np
import threadpoolctl


def pack_inputs(output, destination, names):
    run = output.relative_to(WORKSPACE).as_posix()
    p4 = TRACK4.relative_to(WORKSPACE).as_posix()
    srap = SRAP.relative_to(WORKSPACE).as_posix()
    rows = [row for row in manifest_rows(output) if row["object"] in names]
    with ZipFile(destination, "w", ZIP_STORED) as archive:
        archive.write(output / "MANIFEST.json", f"{run}/MANIFEST.json")
        for row in rows:
            for observation in row["observations"]:
                rel = f"source_arrays/data/public/{observation['id']}.npz"
                archive.write(output / rel, f"{run}/{rel}")
        for source in [HERE.parent / "hardware_metrics.py", *HERE.glob("*.py")]:
            archive.write(source, source.relative_to(WORKSPACE).as_posix())
        archive.write(threadpoolctl.__file__, f"{HERE.relative_to(WORKSPACE).as_posix()}/threadpoolctl.py")
        for name in ("physics.py", "baselines.py"):
            archive.write(TRACK4 / "synthetic" / name, f"{p4}/synthetic/{name}")
        for rel in ("fresnel/masked_soft_visible.py", "references/HC_CIE_research_20261129/route_b/reciprocity.py",
                    "references/HC_CIE_research_20261129/experiment/one_mechanism.py"):
            archive.write(TRACK4 / rel, f"{p4}/{rel}")
        archive.write(SRAP / "legacy_la.py", f"{srap}/legacy_la.py")
        for pkg in ("research_max_struct_r2", "research_max_struct_r4", "research_max_struct_r6", "research_max_struct_r8",
                    "research_fbg_r3_experiments", "research_z_alg_r4_diversity"):
            for path in (legacy.REPO_ROOT / "research" / pkg / "src").glob("*.py"):
                archive.write(path, f"{srap}/vendor_repo/research/{pkg}/src/{path.name}")


def pack_predictions(output, destination, names, label):
    rows = [row for row in manifest_rows(output) if row["object"] in names]
    with ZipFile(destination, "w", ZIP_STORED) as archive:
        for directory, uid, method, cap in jobs(output, rows):
            path = endpoint_path(directory, uid, method, cap)
            if not path.is_file() or not path.with_suffix(".json").is_file():
                raise FileNotFoundError(path)
            key = path.relative_to(output).as_posix()
            if method == "soft":
                with BytesIO() as packed, np.load(path, allow_pickle=False) as source:
                    np.savez_compressed(packed, **{field:source[field] for field in
                                        ("material", "material_final", "mats", "current") if field in source})
                    archive.writestr(key, packed.getvalue())
            else:
                archive.write(path, key)
            archive.write(path.with_suffix(".json"), str(Path(key).with_suffix(".json").as_posix()))
        for file in (f"COMPLETION_{label}.json", f"FAILURES_{label}.json"):
            path = output / file
            if path.is_file():
                archive.write(path, file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("send", "return"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "run")
    parser.add_argument("--objects", required=True)
    parser.add_argument("--label", default="windows")
    args = parser.parse_args()
    names = set(args.objects.split(","))
    if args.kind == "send":
        pack_inputs(args.output.resolve(), args.archive.resolve(), names)
    else:
        pack_predictions(args.output.resolve(), args.archive.resolve(), names, args.label)


if __name__ == "__main__":
    main()
