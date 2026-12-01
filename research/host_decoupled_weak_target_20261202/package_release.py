"""Close the single- and six-frequency evidence in one standalone archive."""

import argparse
from pathlib import Path
import tarfile

from data_replay import HERE, LD, LD_DATA, TM, WORK


PUBLIC_DOCS = ("REPORT_ZH.md", "FROZEN_DESIGN_ZH.md", "THEORY_ZH.md", "LITERATURE_LEDGER.md",
               "REVIEW_ZH.md", "REGISTRY_ZH.md", "REPRODUCE.md", "CHAT_HANDOFF.md",
               "IMPLEMENTATION_NOTES_ZH.md")
OLDER_TM_CODE = ("baselines.py", "diagnose.py", "fine.py", "physics.py", "run.py", "specimens.py")
OLDER_LD_CODE = ("design.py", "invert.py", "observe.py", "roi_wave.py", "spatial_probe.py", "spectra.py", "wave.py")


def files():
    target = Path("research") / HERE.name
    for name in PUBLIC_DOCS:
        yield HERE / name, target / name
    for filename in sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.html")):
        yield filename, target / filename.name
    for collection in ("figures", "results"):
        yield HERE / collection, target / collection

    for parent, names in ((TM, OLDER_TM_CODE), (LD, OLDER_LD_CODE)):
        for name in names:
            yield parent / name, Path("research") / parent.name / name
    yield TM / "data" / "public", Path("research") / TM.name / "data" / "public"
    yield TM / "data" / "private", Path("research") / TM.name / "data" / "private"
    for name in ("erasure.csv", "gradients.csv", "detectability.csv"):
        yield TM / "results" / name, Path("research") / TM.name / "results" / name
    for name in ("strong_weak", "closed_shell"):
        for run in sorted((TM / "runs").glob(f"{name}__*.npz")):
            yield run, Path("research") / TM.name / "runs" / run.name
    for name in ("acquisition.json", "observations/closed_shell_geometry.npz",
                 "observations/ld26_closed_shell__C__h50.npz", "observations/ld26_closed_shell__C__primary.npz"):
        yield LD_DATA / name, Path(".artifacts") / LD.name / name

    frozen = Path(".artifacts") / WORK.name
    for section, subs in (("single", ("data", "runs")),
                          ("multi", ("data", "runs", "scores", "prior_probe"))):
        for name in subs:
            yield WORK / section / name, frozen / section / name
    for name in ("review_fine_closed_shell.npz", "review_fine_strong_weak.npz", "review_multiband.npz",
                 "review_prior_counterfactual.csv"):
        yield WORK / "review" / name, frozen / "review" / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "host_decoupled_weak_target_20261202_evidence.tar.gz")
    args = parser.parse_args()
    for scope, expected in (("single", 144), ("multi", 16)):
        count = len(list((WORK / scope / "runs").glob("*.npz")))
        if count != expected:
            raise RuntimeError(f"{scope} evidence archives {count}/{expected} runs")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    partial = args.output.with_suffix(".partial.tar.gz")
    with tarfile.open(partial, mode="w:gz", compresslevel=3) as archive:
        for src, tgt in files():
            archive.add(src, arcname=tgt)
    partial.replace(args.output)
    print(args.output, args.output.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
