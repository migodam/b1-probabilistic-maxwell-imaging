"""Package the new audit without redistributing the source Fresnel .exp files."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / ".artifacts" / HERE.name


def components(part):
    if part == "rf":
        roots = [DATA / "rf", DATA / "b_regime3"]
    else:
        roots = [HERE, *(DATA / name for name in ("a_pcb", "closed75", "closed75_phasor", "stopping", "stopping_replay",
                                                       "d_fresnel_forward"))]
    for directory in roots:
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for file in sorted(directory.rglob("*")):
            relative = file.relative_to(directory)
            if any(name in ("__pycache__", "mpl", "score_cache", "rendered_pdf", "rendered_contact.png") for name in relative.parts):
                continue
            if file.is_file() and not file.name.startswith(".") and not file.name.endswith((".pyc", ".dylib", ".tmp.npz")):
                yield file


def pack(part):
    files = list(components(part))
    path = DATA / f"port-maxwell-audit-{part}.zip"
    temp = path.with_suffix(".writing.zip")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=4, allowZip64=True) as bundle:
        for file in files:
            compression = ZIP_STORED if file.suffix in (".npz", ".pdf", ".png", ".zip") else ZIP_DEFLATED
            bundle.write(file, arcname=file.relative_to(ROOT), compress_type=compression)
        description = dict(parts=part, files=len(files), source_scope="new audit files only; parent inputs listed in HANDOFF_ZH.md")
        bundle.writestr(f"{part}_bundle_contents.json", json.dumps(description, ensure_ascii=False, indent=2))
    temp.replace(path)
    print(f"{path.name}: {len(files)} files, {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("rf", "imaging", "all"), default="all", nargs="?")
    args = parser.parse_args()
    for part in ("rf", "imaging") if args.part == "all" else (args.part,):
        pack(part)
