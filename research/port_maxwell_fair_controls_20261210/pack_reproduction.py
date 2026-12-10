"""Pack the reproduction entry points, frozen inputs and complete results."""

import argparse
import csv
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from r3_schedule import formal_jobs, matched_park_jobs


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / ".artifacts" / HERE.name
PARENTS = {
    "port_maxwell_highq_parasitic_20261209": ("geometry.py", "score_window.py", "timing.py", "window.py"),
    "port_maxwell_parasitic_ceiling_break_20261209": (
        "acquire.py", "benchmark.py", "design.py", "evaluate.py", "fit.py", "forward.py", "inverse.py", "network.py",
    ),
    "port_maxwell_vector_20261206": ("pilot_open_pec.py", "pilot_vec_cavity.py", "pilot_yee.py"),
    "port_maxwell_regime3_dispersive_closure_20261209": (
        "branch_common_gls.py", "branch_followup.py", "branch_history.py", "branch_model.py", "branch_study.py",
    ),
    "port_maxwell_hardware_bench_20261209": (
        "bench.py", "calibration.py", "circuit_twin.py", "simulate.py", "touchstone_io.py",
    ),
}


def reproduction_files():
    files = {path for path in HERE.rglob("*") if path.is_file()
             and "__pycache__" not in path.parts and not path.name.startswith(".")}
    for directory, names in PARENTS.items():
        files.update(HERE.parent / directory / name for name in names)
    with (HERE / "evidence/input_registry.csv").open(newline="", encoding="utf-8") as registry:
        files.update(ROOT / row["archive_file"] for row in csv.DictReader(registry))
    files.add(ROOT / ".artifacts/port_maxwell_highq_parasitic_20261209/closed_modal/contract.json")
    cases = ART / "r3_equal_total_time/cases"
    jobs = set(formal_jobs()) | {dual for _, dual, _ in matched_park_jobs()}
    for job in jobs:
        files.update(cases / f"{job.key}.{suffix}" for suffix in ("npz", "json", "csv"))
    for name, patterns in (("closed_modal", (10, 15, 20)), ("vector", (10, 30, 60)), ("te", (10, 30, 60))):
        files.update(ART / "timing" / f"timing_outputs_{name}_k{k}.npz" for k in patterns)
        files.update(ART / "timing" / f"timing_uncompiled_{name}_k{k}.npz" for k in patterns)
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ART / "port-maxwell-fair-controls-20261210-reproduction.zip")
    args = parser.parse_args()
    files = reproduction_files()
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("\n".join(map(str, missing)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".tmp.zip")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
        for path in files:
            compression = ZIP_STORED if path.suffix in {".npz", ".png", ".pdf"} else ZIP_DEFLATED
            bundle.write(path, path.relative_to(ROOT), compress_type=compression)
    pending.replace(args.output)
    print(f"{len(files)} files, {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
