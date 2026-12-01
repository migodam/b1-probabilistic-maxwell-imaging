"""Package the sealed inversions, including modeled Fresnel predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

from seal_track3 import verify


HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"
PARTS = {
    "screen-refinement": (),
    "fresh-austria-fresnel": ("fresh", "austria", "fresnel"),
    "history": ("history",),
    "large6": ("large",),
    "large8": ("large",),
}


def add_zip(archive, file):
    compression = zipfile.ZIP_STORED if file.suffix in (".npz", ".png", ".pdf") else zipfile.ZIP_DEFLATED
    archive.write(file, file.relative_to(HERE).as_posix(), compress_type=compression)


def files_for(part):
    if part == "screen-refinement":
        for folder in ("screen_small", "screen_large64", "screen_v2", "refinement_v2", "frequency_dense_96",
                       "frequency_sparse_96", "frequency_control_dense_96", "frequency_control_sparse_96",
                       "score_screen_v2_mixedfix", "score_refinement_v2", "score_frequency_dense_96",
                       "score_frequency_sparse_96", "score_frequency_control_dense_96",
                       "score_frequency_control_sparse_96"):
            for file in sorted((RESULTS/folder).rglob("*")):
                if file.is_file():
                    yield file
        return
    for panel in PARTS[part]:
        online, offline = RESULTS/f"confirm_{panel}", RESULTS/f"confirm_score_{panel}"
        seal = json.loads((online/"ONLINE_SEAL.json").read_text())
        yield online/"RUN.json"
        yield online/"ONLINE_SEAL.json"
        for item in seal["artifact_sha256"]:
            if part in ("large6","large8") and not f"__{part[-1]}l__" in item:
                continue
            yield online/item
        yield offline/"scores.csv"
        yield offline/"OFFLINE_COST.json"
        for file in (offline/"heldout_predictions").glob("*.npz"):
            if part in ("large6","large8") and not f"__{part[-1]}l__" in file.name:
                continue
            yield file
    if part=="fresh-austria-fresnel":
        offline = HERE/"inputs/fresh20/offline"
        yield offline/"generation_identity.json"
        yield offline/"ACQUISITION_AUDIT.json"
        yield from sorted(offline.glob("carve3_new_*.npz"))
        for file in sorted((offline/"completion").glob("*.json")):
            yield file
        for file in sorted((offline/"failures").glob("*.json")):
            yield file
        for directory in ("fresh_attribution_voxel","score_fresh_attribution_voxel",
                          "analysis_fresh_attribution","confirmation_tables"):
            for file in sorted((RESULTS/directory).rglob("*")):
                if file.is_file():
                    yield file


def build(out):
    for panel in tuple(dict.fromkeys(p for group in PARTS.values() for p in group)):
        verify(RESULTS/f"confirm_{panel}")
    verify(RESULTS/"fresh_attribution_voxel")
    out.mkdir(exist_ok=True)
    for name in PARTS:
        target = out/f"carve-track3-evidence-{name}.zip"
        temporary = target.with_suffix(".tmp")
        with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
            for file in files_for(name):
                add_zip(archive,file)
        if temporary.stat().st_size >= 2_000_000_000:
            raise RuntimeError(f"archive exceeds the intended single-asset size: {temporary}")
        temporary.replace(target)
        print(target.name, target.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    build(p.parse_args().out)
