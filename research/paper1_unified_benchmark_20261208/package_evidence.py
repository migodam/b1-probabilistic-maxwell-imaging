"""Package the new raw evidence and the source data needed for an offline replay."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from reference_inventory import HERE, OUT, ROOT, TE_CASES, TE_DIR, TE_FREQS, TE_PARITY, VECTOR_BLOCKS, VECTOR_CASES, VECTOR_DIR


def collect_branch(branch, suffixes):
    return {file for file in branch.rglob("*") if file.is_file() and file.suffix in suffixes
            and "__pycache__" not in file.parts and "partial" not in file.name}


def parent_files():
    artifact = ROOT/".artifacts/port_maxwell_20261203"
    w1 = artifact/"w1_cal_baselines"
    w2 = artifact/"w2_classical_graft"
    w3_calibration = artifact/"w3_learning_graft"
    report = artifact/"report_revision"
    te_sources = ("rig.py", "vie.py", "geometry.py", "score.py", "acquire.py", "qualification.json")
    vector_sources = ("acquisition.py", "aperture_surface.py", "blind_models.py", "mac_memory_slot.py", "pec_metal.py",
                      "pec_spectral.py", "pec_vie.py", "phantoms.py", "raw_reference.py", "qualified/qualification.json")
    files = {TE_DIR/n for n in te_sources} | {VECTOR_DIR/n for n in vector_sources}
    files.update(w1/f for f in ("cal_fixture.py", "four_shunt.py", "cal_core.py"))
    files.update(w2/f for f in ("graft_data.py", "graft_instrument.py", "graft_refinement.py", "graft_solvers.py",
                               "port_maxwell_block.py", "run_classical_graft.py", "run_dbim_fixture_ablation.py",
                               "reference/port_maxwell_reference.py"))
    files.update((report/"background/active_state.py", report/"background/results/factorial/results.json",
                  artifact/"report_v3/ws1_gls_confounding_passivity/ws1_common.py",
                  artifact/"report_v3/ws3_cie_subspace_learning/ws3_beta_and_uniform_annulus.json",
                  artifact/"report_v3/ws3_cie_subspace_learning/ws3_subspace_projections.json",
                  ROOT/".artifacts/active_calibration_phase2_20261203/rf_phase2_core.py"))
    files.update((w3_calibration/"w3_calibration.py", w3_calibration/"port_maxwell_reference.py",
                  ROOT/".artifacts/port_branch_inversion_20261206/pm_raw_gls.py"))
    for location in (w2/"data_v2", report/"nonlinear/data"):
        files.update(location/n for n in ("fit_observations.npz", "frequency_holdout.npz", "oracle_frontend.npz",
                                          "offline_truth_and_circuit.npz"))
    for f in TE_FREQS:
        files.update(TE_DIR/"reference"/f"n{n}_f{f:.2f}_empty.npz" for n in (180, 240, 320))
        for case in TE_CASES:
            files.update(TE_DIR/"reference"/f"n{n}_f{f:.2f}_{case}.npz" for n in (240, 320))
            files.update(TE_PARITY/f"te_v{n}_fv320_f{f:.2f}_{case}.npz" for n in (180, 240))
    files.add(TE_DIR/"legal/te_reference.npz")
    for case in TE_CASES:
        files.update(TE_DIR/n for n in (f"scoring/{case}_te.npz", f"sealed/{case}_te.npz"))
    qualifications = json.loads((VECTOR_DIR/"qualified/qualification.json").read_text())
    for case in VECTOR_CASES:
        files.update(VECTOR_DIR/"qualified"/scope/f"{case}.npz" for scope in ("legal", "sealed"))
        files.add(VECTOR_DIR/"predictions"/f"{case}__full.npz")
        for block in VECTOR_BLOCKS:
            refs = qualifications[case]["blocks"][block]["comparisons"]
            for method in ("spectral", "pulse_surface"):
                files.update(VECTOR_DIR/"blind_data/reference"/name for name in refs[method]["archives"])

    wideband = TE_DIR.parent
    files.update((wideband/"theory/wave_evidence.json", wideband/"theory/fault_cuts.py",
                  ROOT/"research/port_maxwell_bridge_graph_20261207/verify.py"))
    files.add(ROOT/"research/port_maxwell_vector_20261206/pilot_open_pec.py")
    files.add(ROOT/"research/port_maxwell_inversion_bench_20261206/engine.py")
    adapt = ROOT/"research/port_maxwell_adaptive_20261208"
    files.update(adapt/n for n in ("network.py", "THEORY_ZH.md"))
    mimo = ROOT/"research/mimo_invfree_cie_20261201"
    files.update((mimo/"fine_forward.py", mimo/"inverse_physics.py"))
    files.update(collect_branch(mimo/"vendor/r8", {".py"}))
    return files


def subset_registry():
    table = ROOT/"research/experiment_handbook/OBSERVATIONS.csv"
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    with table.open(newline="") as f:
        reader = csv.reader(f)
        writer.writerow(next(reader))
        writer.writerows(row for row in reader if row[0].startswith("paper1_unified_")
                         or row[0] in ("pmwb_te_tewb_blind_20261208", "pmwb_pec_vector_blind_20261208"))
    return buffer.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT/"paper1-source-and-evidence.zip")
    args = p.parse_args()
    if not (OUT/"deliverable_checks.json").is_file():
        p.error("Finish the deliverable checks before packaging the result")
    proof_suffixes = {".csv", ".json", ".npz"}
    names = ("rf", "rf_tm", "predictions", "scores", "backends", "engineering", "forward")
    active = set()
    for branch in names:
        active.update(collect_branch(OUT/branch, proof_suffixes))
    active = {f for f in active if "provisional" not in f.name}
    active.update(OUT/n for n in ("reference_inventory.csv", "deliverable_checks.json",
                                  "paired_outcomes.json", "metal_scoring_qualification.json"))
    source = collect_branch(HERE, {".py", ".md", ".tex", ".csv", ".html", ".pdf", ".png"})
    source.difference_update(HERE/n for n in ("TASK_RESUME.md", "NEON_BRIEF_ZH.md"))
    files = active | source | parent_files()
    missing = sorted(str(path.relative_to(ROOT)) for path in files if not path.is_file())
    if missing:
        p.error("Required replay dependencies are missing: " + ", ".join(missing[:12]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".partial.zip")
    with ZipFile(temp, "w", compression=ZIP_STORED, allowZip64=True) as target:
        for path in sorted(files):
            target.write(path, arcname=str(path.relative_to(ROOT)))
        target.writestr("research/experiment_handbook/OBSERVATIONS.csv", subset_registry())
    temp.replace(args.out)
    print(f"{len(files)} source and data files written to {args.out}")


if __name__ == "__main__":
    main()
