"""Package the frozen synthetic arrays and the adjudicated Fresnel predictions."""
import argparse
from pathlib import Path
import tarfile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
TM = Path("research/tm_scattering_pathology_20261202")
HD = Path("research/host_decoupled_weak_target_20261202")
LD = Path("research/multifrequency_loss_dispersion_20261202")
SINGLE = Path(".artifacts/host_decoupled_weak_target_20261202/single/data")
MULTI = Path(".artifacts/multifrequency_loss_dispersion_20261202/observations")
CAYLEY = Path(".artifacts/operator_fixedpoint_isp_20261202/gate1")
AP = Path(".artifacts/breakthrough_20261202/dir3_sampling_routed_ap")
RESTORE = Path(".artifacts/va_cie_tap_20261201/part1_current_space/fresnel_restore")
HANDBOOK = Path("research/experiment_handbook")


def names(folder, basenames):
    return [folder / item for item in basenames]


def parent_input_sources():
    yield from names(TM, ("baselines.py", "fine.py", "physics.py", "specimens.py"))
    yield HD / "online.py"
    yield from names(LD, ("design.py", "invert.py", "observe.py", "roi_wave.py", "wave.py"))
    yield from names(MULTI, ("closed_shell_geometry.npz", "ld26_closed_shell__A__h50.npz",
                             "ld26_closed_shell__B_high__h50.npz"))
    yield MULTI.parent / "acquisition.json"
    yield from names(CAYLEY, ("cayley.py", "exact.py", "prepare.py", "run.py"))
    yield from names(AP, ("engine.py", "physics_contract.py", "router.py", "samplers.py"))
    yield from names(RESTORE, ("r8_acquisition.py", "track4_masks.py"))
    yield Path("research/tm_information_boundary_20261202/baseline_methods.py")
    yield from names(HANDBOOK, ("lookup.py", "COHORTS.csv", "OBSERVATIONS.csv", "OPERATORS.csv"))
    yield SINGLE / "manifest.json"
    for case in ("strong_weak", "closed_shell"):
        yield SINGLE / "private" / f"{case}.npz"
        for suffix in ("", "_null"):
            for aperture in ("full", "half"):
                yield SINGLE / "public" / f"{case}{suffix}__{aperture}.npz"


def local_files():
    for glob in ("*.md", "*.py", "COST_LEDGER.json", "gate*.log", "references/*.md", "raw/*", "train/*.npz",
                 "online/*.npz", "output/raw/*", "output/online/*.npz", "results/*", "figures/*",
                 "gate1_single/*.json", "gate1_single/*.npz",
                 "gate1_single_initial/*.json", "gate1_single_initial/*.npz",
                 "gate1_multiband/*.json", "gate1_multiband/*.py", "gate1_multiband/*.npz",
                 "gate1_multiband/*.png", "gate1_multiband/*.log", "gate1_fresnel/*.py",
                 "gate1_fresnel/*.csv", "gate1_fresnel/*.json", "gate1_fresnel/*.log",
                 "gate1_fresnel/figures/*.png", "gate1_fresnel/predictions/*/*.json",
                 "gate1_fresnel/predictions/*/*.npz"):
        yield from (f.relative_to(ROOT) for f in OUT.glob(glob) if f.is_file())


def archive(output):
    paths = sorted(set(parent_input_sources()) | set(local_files()))
    with tarfile.open(output, "w:gz", compresslevel=3, dereference=True) as destination:
        for path in paths:
            if not (ROOT / path).is_file():
                raise FileNotFoundError(path)
            destination.add(ROOT / path, str(path), recursive=False)
    print(f"{len(paths)} files, {output.stat().st_size / 1024**2:.1f} MiB")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    archive(cli.parse_args().archive)
