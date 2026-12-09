"""Bundle the retained outputs and small, explicitly reused source dependencies."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / ".artifacts" / HERE.name
PARENT = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
BENCH = HERE.parent / "port_maxwell_hardware_bench_20261209"
VECTOR = HERE.parent / "port_maxwell_vector_20261206"


def study_sources():
    return [p for p in HERE.rglob("*") if p.is_file() and p.suffix in
            {".md", ".py", ".json", ".csv", ".html", ".png", ".pdf", ".txt"}
            and not any(x.startswith(".") for x in p.relative_to(HERE).parts)]


def parents():
    return [*(PARENT / file for file in ("acquire.py", "design.py", "evaluate.py", "fit.py", "forward.py",
                                        "inverse.py", "network.py", "benchmark.py")),
            PARENT / "evidence" / "legal_3d.npz", PARENT / "evidence" / "sealed_3d.npz",
            VECTOR / "pilot_open_pec.py",
            *(BENCH / file for file in ("bench.py", "calibration.py", "circuit_twin.py", "touchstone_io.py"))]


def include_data(directory):
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.suffix in {".json", ".npz", ".csv", ".log", ".md"} and (
                ".tmp" not in p.name and "__pycache__" not in p.parts):
            yield p


def bundle(output, main, auxiliaries):
    evidence = [p for folder in (*main, *auxiliaries) for p in include_data(ART / folder)]
    geometry = [p for p in ART.iterdir() if p.is_file() and p.name.startswith(
        ("geometry_", "closed_modal", "config_closed_", "scholarqa", "verification")) and p.suffix in
        {".json", ".csv", ".npz", ".log"}]
    picked_controls = [p for pattern in ("*spot.json", "*point.json", "*replay.json") for p in ART.glob(pattern)]
    keep = sorted(set(study_sources() + parents() + evidence + geometry + picked_controls))
    temp = output.with_suffix(".tmp.zip")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=4) as archive:
        for piece in keep:
            archive.write(piece, piece.relative_to(ROOT))
    temp.replace(output)
    print(f"{output} · {len(keep)} files · {output.stat().st_size / 2**20:.1f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--main", nargs="+", required=True)
    parser.add_argument("--auxiliaries", nargs="*", default=())
    args = parser.parse_args()
    bundle(args.output, args.main, args.auxiliaries)


if __name__ == "__main__":
    main()
