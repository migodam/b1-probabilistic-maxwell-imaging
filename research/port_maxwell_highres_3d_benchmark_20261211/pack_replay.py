"""Package the reported benchmark's generated evidence for direct replay."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from contract import DEFAULT_ARTIFACTS, SNRS
from score import verified_predictions


DIRS = ("legal", "vault", "predictions", "trajectories", "stage1", "network_cv",
        "polish_trace", "trf_pilot", "extension", "extension_trajectories", "before_extension",
        "extension_round2", "extension_round2_trajectories", "before_extension_round2", "before_free")
FILES = ("sealed_predictions.json", "design_summary.json", "design_spectra.npz",
         "network_selection.json", "microbenchmark_cpu.json", "gpu_probe.json", "colab_probe.json",
         "physical_sphere_mie.json", "mps_optional_benchmark.json", "polish_qualification.json",
         "mps_run_utilization.json", "acquire.log", "network.log", "reconstruct.log",
         "reconstruct_additional.log", "extension.log", "extension_round2.log",
         "extension_metadata_correction.json")


def write_archive(root, destination, *, snrs=SNRS):
    verified_predictions(root, snrs=snrs)
    all_paths = [root / name for name in FILES if (root / name).exists()]
    for directory in DIRS:
        all_paths.extend(path for path in (root / directory).rglob("*")
                         if path.is_file() and path.suffix in (".npz", ".json", ".log")
                         and not path.name.endswith((".tmp.json", ".tmp.npz")))
    tmp = destination.with_suffix(".tmp.zip")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=4) as file:
        for path in sorted(set(all_paths)):
            mode = ZIP_STORED if path.suffix == ".npz" else ZIP_DEFLATED
            file.write(path, arcname=path.relative_to(root), compress_type=mode)
    tmp.replace(destination)
    print(f"{destination} ({len(all_paths)} files, {destination.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--snrs", nargs="+", type=int, default=SNRS, choices=SNRS)
    args = p.parse_args()
    write_archive(args.artifacts, args.out, snrs=args.snrs)
