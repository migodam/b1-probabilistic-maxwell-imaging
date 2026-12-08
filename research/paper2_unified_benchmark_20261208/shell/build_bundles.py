"""Export reference acquisition and legal replay through disjoint archive allowlists."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DEST = ROOT / ".artifacts/paper2_unified_benchmark_20261208/shell"
SOURCE_ZIP = ROOT / ".artifacts/nonspherical_trace_20261208/nonspherical-trace-reproduce.zip"

REFERENCE = ("shell_contract.py", "issue_reference.py")
FIT_INPUT = ("shell_contract.py",)
DEPENDENCIES = {
    ".artifacts/physics_driven_neural_inversion_20261206/pilot/operators.py",
    ".artifacts/physics_driven_neural_inversion_20261206/pilot/prepare_data.py",
    ".artifacts/port_maxwell_20261203/w3_learning_graft/port_maxwell_reference.py",
    ".artifacts/port_maxwell_20261203/w3_learning_graft/w3_calibration.py",
    "research/base_polarization_20261202/te_operator.py",
    "research/interface_oed_20261207/sphere_forward.py",
    "research/maxwell_interface_rank_20261208/cut_trace.py",
    "research/maxwell_interface_rank_20261208/trace_gate.py",
    "research/maxwell_interface_rank_20261208/trace_maxwell.py",
    "research/maxwell_interface_rank_20261208/vector_data.py",
    "research/maxwell_interface_rank_20261208/vector_reference.py",
    "research/nonspherical_trace_20261208/generate_groups.py",
    "research/nonspherical_trace_20261208/chart_fast.py",
    "research/nonspherical_trace_20261208/chart_front.py",
    "research/nonspherical_trace_20261208/reference_geometry_check.py",
    "research/nonspherical_trace_20261208/reference_mfs.py",
}


def add_source(archive, files):
    with ZipFile(SOURCE_ZIP) as source:
        for name in sorted(DEPENDENCIES):
            archive.writestr(name, source.read(name))
    for file in files:
        path = HERE / file
        archive.write(path, path.relative_to(ROOT))


def write_archive(kind):
    target = DEST / f"{kind}.zip"
    scratch = target.with_suffix(".partial")
    with ZipFile(scratch, "w", ZIP_DEFLATED) as archive:
        if kind == "generation_private_colab":
            add_source(archive, REFERENCE)
            for name in ("private_manifest.json", "held_geometry.json"):
                path = DEST / "vault" / name
                archive.write(path, path.relative_to(ROOT))
        elif kind == "candidate_readout_colab":
            add_source(archive, (*REFERENCE, "independent_candidate_readout.py"))
            for index in range(1, 5):
                identity = f"p2shell26_s{index:02d}"
                candidate = DEST / "candidates" / identity / "trace_dual.json"
                record = json.loads(candidate.read_text())
                assert record["id"] == identity
                retained = {key: record[key] for key in ("id", "arm", "x", "cfg")}
                name = DEST / "retained_inputs" / identity / "trace_dual.json"
                archive.writestr(str(name.relative_to(ROOT)), json.dumps(retained))
                archive.write(DEST / "query" / f"{identity}.npz",
                              (DEST / "retained_inputs" / f"{identity}.npz").relative_to(ROOT))
        else:
            for file in FIT_INPUT:
                path = HERE / file
                archive.write(path, path.relative_to(ROOT))
            # These small published files reproduce the port map used by shell_contract.
            add_source(archive, ())
            for directory in ("online", "query"):
                for path in sorted((DEST / directory).glob("*.npz")):
                    archive.write(path, path.relative_to(ROOT))
    scratch.replace(target)
    if kind == "generation_private_colab":
        target.chmod(0o600)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("generation_private_colab", "online_colab", "candidate_readout_colab"))
    write_archive(parser.parse_args().kind)
