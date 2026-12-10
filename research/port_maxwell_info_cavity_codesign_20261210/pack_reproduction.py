"""Bundle V7 evidence, checkpoints and read-only inputs from the prior release."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / ".artifacts" / HERE.name


def required_sources():
    archived = HERE.parent / "port_maxwell_highq_parasitic_20261209"
    parent = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
    vector = HERE.parent / "port_maxwell_vector_20261206"
    return [
        *(archived / name for name in (
            "geometry.py", "geometry_scan.py", "config_near.json", "config_closed_modal_dual.json",
            "window.py", "score_window.py", "link_budget.py", "REPORT_ZH.md",
            "evidence/closed_modal_loaded_poles.json",
        )),
        *(parent / name for name in (
            "acquire.py", "design.py", "evaluate.py", "fit.py", "forward.py", "inverse.py",
            "network.py", "evidence/legal_3d.npz", "evidence/sealed_3d.npz",
        )),
        vector / "pilot_open_pec.py",
    ]


def files(directory):
    return [path for path in directory.rglob("*") if path.is_file() and not any(
        part.startswith(".") or part == "__pycache__" for part in path.relative_to(directory).parts)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN / "port-maxwell-info-cavity-codesign-20261210-repro.zip")
    args = parser.parse_args()
    artifacts = HERE / "evidence"
    for name in ("optimal_cavity_3d_scores.csv", "phase_robustness_comparison.csv",
                 "pareto_echo_vs_logdet.csv", "reconstruction_maps.npz", "inverse_execution.json"):
        if not (artifacts / name).is_file():
            raise FileNotFoundError(artifacts / name)
    run = RUN / "inverse"
    receipt = json.loads((artifacts / "inverse_execution.json").read_text())
    endpoints = list(run.glob("*/fits/*.npz"))
    if len(endpoints) != receipt["completed_fits"]:
        raise ArithmeticError("Complete checkpoint count differs from the scored endpoint count")
    control_run = RUN / "phase_control"
    members = sorted(set(required_sources() + files(HERE) + files(run) + files(control_run)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for member in members:
            archive.write(member, member.relative_to(ROOT))
    temporary.replace(args.out)
    print(f"{args.out} ({len(members)} files, {args.out.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
