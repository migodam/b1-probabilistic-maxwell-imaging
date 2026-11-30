"""Copy completed Track B evidence into the existing Pages checkout."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import zipfile

HERE = Path(__file__).resolve().parent


WEB_FILES = (
    "REPORT_B_ZH.md", "PROTOCOL_ZH.md", "INPUT_PROTOCOL_ZH.md", "REGISTRY_ZH.md",
    "ASTRA_DESIGN_B_ZH.md", "ASTRA_FINAL_B_ZH.md", "PHASE_WRAP_DIAGNOSTIC_ZH.md", "REPRODUCE_ZH.md", "TASK_RESUME.md",
    "ORIGINAL_REQUEST.txt", "FROZEN.json", "development.json", "requirements.txt", "reproduce.sh",
    "index.html", "protocol.html", "inputs.html", "registry.html", "numerics.html", "phase.html",
    "reproduce.html", "handoff.html", "data/registry.json", "GENERATION_RECEIPTS_AUDIT.json",
    "GENERATION_PORTABILITY.json", "INPUT_VERIFICATION_all.json", "P03_UNSHIFT_DIAGNOSTIC.json",
    "P03_UNSHIFT_PORTS.npz", "ASTRA_FOCUS_GEOMETRY.json",
    "ASTRA_WINDOW_REPLAY.json", "physical_verification.json", "physical_batch_verification.json",
    "results/summary.json", "results/metrics.csv", "results/dev4.csv", "results/dev6.csv",
    "results/object_scores.csv", "results/object_extents.csv", "results/common_cpu_scores.csv",
    "results/confirmation/SEALED_PREDICTIONS.json", "results/confirmation/RUN_SCHEDULE.json",
    "results/confirmation/BATCH_COMPLETE.json", "literature/verified.json",
)


def package(name):
    prefix = HERE / "results"
    with zipfile.ZipFile(name, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as out:
        for folder in (prefix / "dev4", prefix / "dev6", prefix / "confirmation", prefix / "half",
                       prefix / "lossless_probe",
                       HERE / "data" / "truth", HERE / "data" / "heldout", HERE / "data" / "forward"):
            if not folder.exists():
                continue
            for file in sorted(folder.glob("*")):
                if file.suffix in (".json", ".npz"):
                    out.write(file, file.relative_to(HERE).as_posix())


def package_online(name):
    online = {}
    for part in ("pilot", "confirmation"):
        folder = HERE / "dispatch" / f"stage_{part}" / "data" / "online"
        for file in sorted(folder.glob("*.npz")):
            online[file.name] = file
    if sum(p.name.startswith("B_") for p in online.values()) != 40:
        raise ValueError("Expected all 40 authentic online archives")
    with zipfile.ZipFile(name, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as out:
        out.write(HERE / "data" / "registry.json", "data/registry.json")
        for key, file in sorted(online.items()):
            out.write(file, f"data/online/{key}")


def stage(checkout, include_archive=False):
    destination = checkout / "research" / "hc_cie_large_scale_20261130_track_b"
    files = [HERE / file for file in WEB_FILES] + sorted(HERE.glob("*.py"))
    files.extend(p for p in (HERE / "figures").rglob("*") if p.is_file()
                 and p.suffix in (".pdf", ".png", ".csv", ".json", ".npz"))
    if (HERE / "results" / "half_summary.md").exists():
        files.append(HERE / "results" / "half_summary.md")
    if (HERE / "results" / "lossless_probe.csv").exists():
        files.append(HERE / "results" / "lossless_probe.csv")
    if include_archive:
        files.append(HERE / "evidence.zip")
    for src in files:
        dst = destination / src.relative_to(HERE)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if dst.suffix in (".csv", ".json"):
            data = dst.read_bytes()
            if b"\r\n" in data:
                dst.write_bytes(data.replace(b"\r\n", b"\n"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--include-archive", action="store_true")
    args = parser.parse_args()
    if args.package:
        package(HERE / "evidence.zip")
        package_online(HERE / "synthetic_online.zip")
    stage(args.checkout, args.include_archive)


if __name__ == "__main__":
    main()
