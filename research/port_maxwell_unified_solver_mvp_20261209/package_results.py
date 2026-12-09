"""Ship replay inputs, paid solver results, and blind wave arrays in three archives."""

from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
import sys
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name
PR = HERE.parent / "port_maxwell_prsom_material_subspace_20261209"
PAR = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
PFC = HERE.parent / "port_maxwell_pfc_ie_20261209"
HW = HERE.parent / "port_maxwell_hardware_bench_20261209"
PRSOM_DATA = ROOT / ".artifacts" / PR.name
SUFFIXES = {".py", ".md", ".csv", ".json", ".html", ".pdf", ".png", ".cir", ".txt", ".sh"}
EVIDENCE = {".npz", ".csv", ".json", ".log"}
PRIVATE = {"TASK_RESUME.md", "NEON_BRIEF_ZH.md", "NEON_FOCUSED_ZH.md"}


def collect(folder, suffixes):
    return {p for p in folder.rglob("*") if p.is_file() and p.suffix in suffixes
            and "__pycache__" not in p.parts and p.name not in PRIVATE and ".partial." not in p.name}


def parent_sources():
    sys.path.insert(0, str(PR))
    spec = spec_from_file_location("prsom_frozen_inputs", PR / "package_evidence.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    deps = module.dependencies()
    deps.update(PR.glob("*.py"))
    deps.update((PR / "observations.csv", PR / "paired_results.csv", PR / "decision.json"))
    deps.update(PFC.glob("*.py"))
    deps.update(PAR.glob("*.py"))
    deps.update(HW.glob("*.py"))
    deps.update(collect(HW, {".cir"}))
    deps.update(collect(PAR / "evidence", {".csv", ".json"}))
    deps.update((PAR / "evidence" / "legal_3d.npz", PAR / "evidence" / "sealed_3d.npz"))
    deps.update(collect(HW / "results", {".csv", ".json"}))
    deps.update(collect(PFC / "results", {".csv", ".json"}))
    deps.update(collect(HERE.parent / "paper1_unified_benchmark_20261208" / "tables", {".csv", ".md", ".json"}))
    deps.update(collect(PRSOM_DATA / "dual_audit", {".npz", ".json"}))
    deps.add(PRSOM_DATA / "phase_audit" / "strong_tm_phase.json")
    deps.update(path for path in (PRSOM_DATA / "vector_online").glob("*.npz")
                if path.name.endswith(("__dbim.npz", "__dual.npz")))
    deps.update(path for path in (PRSOM_DATA / "tm" / "online").rglob("*__dbim.npz"))
    v51 = ROOT / ".artifacts/port_maxwell_20261203/report_v5"
    deps.update(v51 / name for name in ("port_maxwell_main_report_v51.tex", "v51_formula_audit.json",
                                        "port_maxwell_main_report_v51.pdf", "port_maxwell_report_v5.pdf"))
    return deps


def write(target, sources):
    draft = target.with_suffix(".partial.zip")
    with ZipFile(draft, "w", allowZip64=True) as archive:
        for path in sorted(sources):
            name = str(path.relative_to(ROOT))
            compress = ZIP_STORED if path.suffix in {".npz", ".png", ".pdf"} else ZIP_DEFLATED
            if path.name == "ws1_common.py":
                original = path.read_text(encoding="utf-8")
                portable, count = re.subn(r"^ROOT = Path\(.+\)$", "ROOT = Path(__file__).resolve().parents[4]",
                                          original, count=1, flags=re.M)
                if count != 1:
                    raise ValueError(f"Could not relocate the inherited scope: {path}")
                archive.writestr(name, portable, compress_type=compress)
            else:
                archive.write(path, name, compress_type=compress)
    draft.replace(target)
    print(target.name, len(sources), target.stat().st_size, flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=OUT / "release")
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    sources = collect(HERE, SUFFIXES) | parent_sources()
    sources |= collect(OUT / "crossover", EVIDENCE)
    sources |= {path for path in collect(OUT / "hardware", EVIDENCE)
                if not any(scope in path.parts for scope in ("vendor", "dependencies"))}
    scored, fitted = set(), collect(OUT / "training_packets", {".npz"})
    for folder in ("main14", "main20", "noise"):
        for path in collect(OUT / folder, EVIDENCE):
            if "vector_scores" in path.parts or "scores" in path.parts:
                scored.add(path)
            else:
                fitted.add(path)
    for name in ("solver_results.csv", "solver_results.json", "solver_summary.json", "delivery_audit.json",
                 "main.log", "noise.log", "noise20.log", "scoring.log", "scoring_final.log",
                 "crossover.log", "online_environment.json"):
        path = OUT / name
        if path.is_file():
            fitted.add(path)
    sources |= collect(OUT / "neon-02", {".md", ".json"})
    missing = [p for p in sources if not p.is_file()]
    if missing:
        raise FileNotFoundError("\n".join(map(str, sorted(missing))))
    assets = {"source-crossover-and-circuit.zip": sources, "online-endpoints.zip": fitted,
              "independent-blind-waves.zip": scored}
    for name, records in assets.items():
        if not records:
            raise ValueError(f"No completed evidence for {name}")
        write(args.dest / name, records)


if __name__ == "__main__":
    main()

