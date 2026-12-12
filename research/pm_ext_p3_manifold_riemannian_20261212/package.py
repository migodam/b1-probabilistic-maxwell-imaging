"""Collect P3 results and the original observations needed by the replay scripts."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent / "port_maxwell_highres_3d_benchmark_20261211"
OUT = ROOT / ".artifacts" / HERE.name
H = OUT.parent / PARENT.name
DEST = OUT / "pm-p3-manifold-20261212-replay.zip"


def collect():
    for base in (HERE, OUT):
        for file in base.rglob("*"):
            if file.is_symlink() or not file.is_file() or "__pycache__" in file.parts:
                continue
            if file.name.startswith(".") or file.suffix in {".zip", ".pyc", ".log", ".tmp"}:
                continue
            yield file
    for name in ("contract", "physics", "stages", "score", "network_stage", "acquire",
                 "reconstruct", "extend", "material_polish"):
        yield PARENT / (name+".py")
    yield PARENT / "FREEZE_ZH.md"
    yield HERE.parent / "port_maxwell_gpu_fresnel_20261207/refine/kernel3.py"
    for name in ("network", "design"):
        yield HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209" / (name+".py")
    for glob in ("legal/*.npz", "vault/*.npz", "network_cv/*.json", "network_selection.json",
                 "sealed_predictions.json", "stage1/*_passive.npz", "stage1/*_passive.json",
                 "predictions/*_vvna_passive_cov.npz", "predictions/*_pm_one_stage.npz"):
        paths = sorted(H.glob(glob))
        if not paths:
            raise FileNotFoundError(glob)
        yield from paths


if __name__ == "__main__":
    files = sorted(set(collect()))
    with ZipFile(DEST, "w", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
        for source in files:
            bundle.write(source, source.relative_to(ROOT),
                         ZIP_STORED if source.suffix == ".npz" else ZIP_DEFLATED)
    print(DEST, len(files), round(DEST.stat().st_size / 2**20, 1), "MiB")
