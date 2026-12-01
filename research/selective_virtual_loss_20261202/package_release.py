"""Package the frozen inputs, compact original-frequency evidence, and reproduction code."""

import argparse
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
TASK = HERE.name
TM_REL = Path("research/tm_scattering_pathology_20261202")
LD_CODE = Path("research/multifrequency_loss_dispersion_20261202")
LD_DATA = Path(".artifacts/multifrequency_loss_dispersion_20261202")
TARGET = Path(".artifacts")/TASK


def tree(archive, local, member_prefix, patterns):
    for pattern in patterns:
        for file in sorted(local.glob(pattern)):
            if file.is_file():
                member = (member_prefix / file.relative_to(local)).as_posix()
                archive.write(file, member, compress_type=(
                    zipfile.ZIP_STORED if file.suffix in {".npz", ".png"} else zipfile.ZIP_DEFLATED
                ))


def package(output, artifact):
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        tree(archive, HERE, HERE.relative_to(PROJECT),
             ("*.py", "*.md", "*.html", "requirements.txt", "site.css", "figures/*.png",
              "results/*.csv", "results/*.json"))
        tree(archive, artifact/"stage1", TARGET/"stage1", (
            "manifest.json", "public/*.npz", "private/*.npz", "microscope/*.npz", "microscope/*.json",
            "historical/*.npz", "historical/*.json", "cost/*.csv", "cost/*.json",
            "score/*.npz", "score/*.csv", "score/*.json", "score/compact/*.npz",
            "online_*.json", "online_source.sha256", "online_blas.txt",
        ))
        tree(archive, artifact/"review", TARGET/"review", (
            "parent_vacuum_review.json", "parent_vacuum_derivatives.npz", "operator_review.json",
            "acquisition_review.json", "historical_loss_grid_review.json", "historical_loss_fullwave_review.json",
            "endpoint_review.json", "blind_gate_review.json", "realized_prefix_review.json",
            "matched_multistart_gate_review.json", "basin_gate_review.json", "cpu_microscope_review.json",
            "vacuum_run_review.json", "vacuum_run_comparator_review.json",
        ))
        tree(archive, artifact/"astra", TARGET/"astra", (
            "spectra.csv", "phase_twin.json", "microscope_paid_cpu.json", "prior_art_ledger.json",
            "cie_space_spectra.csv",
        ))
        tree(archive, PROJECT/TM_REL, TM_REL, (
            "physics.py", "fine.py", "specimens.py", "baselines.py", "results/vacuum.csv",
            "data/public/closed_shell__*.npz", "data/public/open_cavity__*.npz",
            "data/public/strong_weak__*.npz", "data/public/austria__*.npz",
            *[f"data/private/{case}.npz" for case in ("closed_shell", "open_cavity", "strong_weak", "austria")],
        ))
        tree(archive, PROJECT/LD_CODE, LD_CODE, ("wave.py", "design.py", "observe.py", "basins.py"))
        tree(archive, PROJECT/LD_DATA, LD_DATA, (
            "acquisition.json", "observations/ld26_multibody_3p5l__A__h50.npz",
            "observations/closed_shell_geometry.npz", "observations/open_cavity_geometry.npz",
            *[f"observations/ld26_{case}__{material}__primary.npz"
              for case in ("closed_shell", "open_cavity")
              for material in ("A", "B_low", "loss_075", "B_high")],
            *[f"basins/{stem}.{ext}"
              for stem in ("closed_shell_A", "closed_shell_B_low", "open_cavity_B_high",
                           "open_cavity_virtual_B_high") for ext in ("npz", "json")],
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--artifact", type=Path, default=PROJECT/TARGET)
    args = parser.parse_args()
    package(args.output, args.artifact)
