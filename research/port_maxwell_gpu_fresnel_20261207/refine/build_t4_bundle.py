"""Package the exact solver sources for a detached Colab job."""

import argparse
from pathlib import Path


HERE = Path(__file__).resolve().parent
SHARED = ("kernel3.py", "batched_vie.py", "block_recycle.py", "fourier_local.py", "gpu_backend.py")
FRESNEL = ("fresnel_dbim.py", "cie3d.py", "chaumet_cg.py")
ENTRY_POINTS = {
    "operator": ("operator_t4_study.py", (*SHARED, "vector_cbs.py")),
    "support": ("support_t4_replay.py", (*SHARED, "operator_t4_study.py")),
    "fresnel": ("run_fresnel_t4.py", (*SHARED, *FRESNEL)),
    "standard": ("verify_twospheres_t4.py", (*SHARED, "fresnel_dbim.py")),
    "native-cbs": ("native_cbs_t4.py", ("kernel3.py", "operator_t4_study.py")),
    "paper-cie": ("cie_paper_t4.py", (*SHARED, "cie3d.py", "operator_t4_study.py")),
    "readout": ("fresnel_fine_readout.py", (*SHARED, "fresnel_dbim.py")),
}
UNPACK_ONLINE = '''
from pathlib import Path
from zipfile import ZipFile

expected = {f"blind_online/{view}/{name}"
            for view in ("raw_difference", "iop_processed")
            for name in ("calibration.json", "fit_observation.txt", *(
                f"target-{target:02d}_{kind}.npz" for target in (1, 2, 3)
                for kind in ("fit", "predict_keys")))}
with ZipFile(Path.cwd() / "fresnel_online.zip") as packets:
    names = packets.namelist()
    if len(names) != len(expected) or set(names) != expected:
        raise ValueError("Colab may receive only the fit waves, request keys and frozen calibration")
    packets.extractall(Path.cwd())
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=ENTRY_POINTS)
    parser.add_argument("output", type=Path)
    parser.add_argument("entry_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    entry, names = ENTRY_POINTS[args.kind]
    sources = {name: (HERE / name).read_text(encoding="utf-8") for name in names}
    sources["bench_dyadic.py"] = (HERE.parent / "bench_dyadic.py").read_text(encoding="utf-8")
    unpack = UNPACK_ONLINE if args.kind == "fresnel" else ""
    payload = (f"BUNDLED_SOURCES = {sources!r}\nimport sys\n{unpack}\n"
               f"sys.argv.extend({args.entry_args!r})\n" + (HERE / entry).read_text(encoding="utf-8"))
    compile(payload, str(args.output), "exec")
    args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
