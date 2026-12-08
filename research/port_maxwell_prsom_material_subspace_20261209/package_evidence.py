"""Archive the paid fits, independent scores, and exact replay inputs."""

import argparse
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import campaign as run


def collect(directory, suffixes):
    return {p for p in directory.rglob("*") if p.is_file() and p.suffix in suffixes
            and "__pycache__" not in p.parts and ".partial." not in p.name}


def dependencies():
    from importlib.util import module_from_spec, spec_from_file_location

    parent = run.HERE.parent / "paper1_unified_benchmark_20261208"
    path = parent / "package_evidence.py"
    spec = spec_from_file_location("paper1_evidence_package", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    record = collect(parent, {".py"})
    record.update(f for f in module.parent_files() if f.suffix == ".py")
    record.update(run.PARENT / "rf" / "legal" / f"{case}__R1.npz"
                  for case in (*run.TE_CASES, *run.VECTOR_CASES))
    record.update(run.PARENT / "backends" / "tm" / "legal" / f"{name}.npz"
                  for name in ("classic", "classic_oracle", "strong", "strong_oracle"))
    for path in run.tm.TM_DATA.values():
        record.update(path / name for name in
                      ("fit_observations.npz", "oracle_frontend.npz", "offline_truth_and_circuit.npz",
                       "frequency_holdout.npz"))
    wideband = run.HERE.parent / "port_maxwell_wideband_blind_20261208"
    record.add(wideband / "te" / "legal" / "te_reference.npz")
    record.update(wideband / "te" / "scoring" / f"{case}_te.npz" for case in run.TE_CASES)
    record.update(wideband / "em" / "qualified" / scope / f"{case}.npz"
                  for case in run.VECTOR_CASES for scope in ("legal", "sealed"))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=run.HERE / "prsom-source-and-evidence.zip")
    args = parser.parse_args()
    target = args.output.resolve()
    draft = target.with_suffix(".partial.zip")
    artifacts = {"vector_online", "vector_scores", "tm", "current_basis", "current_scores",
                 "dual_audit", "phase_audit"}
    files = set()
    for path in artifacts:
        files.update(collect(run.OUT / path, {".npz", ".json", ".csv"}))
    files.update(p for p in run.OUT.iterdir() if p.is_file() and p.suffix in {".log", ".csv", ".json"})
    files.update(collect(run.HERE, {".py", ".md", ".csv", ".json", ".html", ".pdf", ".png"}))
    files.difference_update({run.HERE / name for name in
                             ("TASK_RESUME.md", "NEON_BRIEF_ZH.md", "NEON_FOCUSED_ZH.md")})
    files.update(dependencies())
    missing = sorted(p for p in files if not p.is_file())
    if missing:
        raise FileNotFoundError("\n".join(str(path) for path in missing))
    with ZipFile(draft, "w", allowZip64=True) as archive:
        for path in sorted(files):
            packed = ZIP_STORED if path.suffix in {".png", ".npz", ".pdf"} else ZIP_DEFLATED
            name = str(path.relative_to(run.ROOT))
            if path.name == "ws1_common.py":
                source, count = re.subn(r"^ROOT = Path\(.+\)$",
                                        "ROOT = Path(__file__).resolve().parents[4]",
                                        path.read_text(encoding="utf-8"), count=1, flags=re.M)
                if count != 1:
                    raise ValueError(f"Cannot relocate the frozen WS1 scorer {path}")
                archive.writestr(name, source, compress_type=packed)
            else:
                archive.write(path, name, compress_type=packed)
    draft.replace(target)
    print(f"Archived {len(files)} files in {target}", flush=True)


if __name__ == "__main__":
    main()
