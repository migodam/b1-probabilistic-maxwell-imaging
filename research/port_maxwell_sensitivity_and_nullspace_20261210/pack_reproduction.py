"""Bundle the exact retained inputs, fit receipts, holdouts, and tangent arrays."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / ".artifacts" / HERE.name
HIGHQ = "port_maxwell_highq_parasitic_20261209"
OLD = ROOT / ".artifacts" / HIGHQ


def source_files():
    dependencies = {
        HIGHQ: ("bridge.py", "geometry.py", "link_budget.py", "window.py", "score_window.py",
                "render_site.py"),
        "port_maxwell_parasitic_ceiling_break_20261209":
            ("acquire.py", "design.py", "evaluate.py", "fit.py", "forward.py", "inverse.py", "network.py"),
        "port_maxwell_hardware_bench_20261209": ("bench.py", "calibration.py", "circuit_twin.py", "touchstone_io.py"),
        "port_maxwell_vector_20261206": ("pilot_open_pec.py",),
    }
    for study, names in dependencies.items():
        for name in names:
            yield HERE.parent / study / name
    yield HERE.parent / HIGHQ / "evidence" / "closed_modal_loaded_poles.json"
    for pattern in ("*.md", "*.html", "*.py", "requirements.txt", "evidence/*", "figures/*"):
        yield from (file for file in HERE.glob(pattern) if file.is_file())


def frozen_inputs():
    for fixture in ("closed_modal", "near"):
        directory = OLD / fixture
        for file in ("contract.json", "legal.npz", "sealed.npz"):
            yield directory / file
        conditions = ("full_s70__full", "static_p4_s70__static", "p4_k20_s70_r2_l1__native")
        if fixture == "near":
            conditions += ("full_s75__full", "static_p4_s75__static",
                           "p4_k20_s75_r2_l1__native", "p4_k20_s75_r2_l1__virtual")
        for condition in conditions:
            for index in range(6):
                yield directory / "fits" / f"{condition}__{index:02d}.npz"
    for bridge in ("bridge_closed_modal_p4_k20_s75_r2_l1", "bridge_near_p4_k20_s80_r2_l1"):
        for file in ("bridge_contract.json", "bridge_legal.npz", "bridge_sealed.npz", "bridge_scores.json"):
            yield OLD / bridge / file


def new_arrays():
    phase = ART / "phase_sweep"
    for pattern in ("packets/*/*", "fits/*/*.npz", "holdout_predictions/*/*.npz",
                    "bridge_near_p4_k20_s75_r2_l1/*", "freeze.json", "fit.log", "score.log", "refine.log"):
        yield from (p for p in phase.glob(pattern) if p.is_file())
    yield from (ART / "jacobian_nullspace").glob("*.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=ART / "port-maxwell-sensitivity-nullspace-repro.zip")
    output = parser.parse_args().zip
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = sorted(set(source_files()) | set(frozen_inputs()) | set(new_arrays()))
    temporary = output.with_suffix(".partial.zip")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=4) as archive:
        for file in inputs:
            archive.write(file, file.relative_to(ROOT), compress_type=ZIP_STORED if file.suffix == ".npz" else None)
    temporary.replace(output)
    print(f"{len(inputs)} files, {output.stat().st_size / 2**20:.1f} MiB: {output}")


if __name__ == "__main__":
    main()
