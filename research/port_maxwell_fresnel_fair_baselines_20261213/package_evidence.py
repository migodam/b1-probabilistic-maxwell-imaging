"""Package the evidence and frozen derived references, without IOP measurements."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from score_fair import ARCHIVE, CACHE, HERE, HISTORIC_METHODS, ROOT, TARGETS, VIEW, FIT


def references():
    online = ARCHIVE / "online_verified" / VIEW
    yield online / "calibration.json"
    for target in TARGETS:
        for method in HISTORIC_METHODS:
            colab = ARCHIVE / "colab_t4"
            coarse = colab / "fresnel_verified_sealed" / VIEW / target / method
            fine = colab / "fresnel_verified_readout" / target / method
            for leaf in ("material.npz", "prediction.npz", "sealed_receipt.json"):
                yield coarse / leaf
            for leaf in ("prediction.npz", "sealed_receipt.json"):
                yield fine / leaf
            for tone in FIT:
                yield CACHE / VIEW / target / method / f"{tone}.npz"


def pack(output):
    files = [p for p in sorted(HERE.rglob("*")) if p.is_file() and
             not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(HERE).parts)]
    files.extend(references())
    output = output.resolve()
    if output.is_relative_to(HERE):
        raise ValueError("Place the archive in the task cache outside the study directory")
    pending = output.with_suffix(".part")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for path in files:
            archive.write(path, arcname=path.relative_to(ROOT))
    pending.replace(output)
    print(f"{len(files)} files, {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    pack(parser.parse_args().output)
