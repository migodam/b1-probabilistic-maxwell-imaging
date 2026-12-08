"""Build a Colab compute bundle with separate, whitelisted online data."""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROJECT = HERE.parent
REFINE = ROOT / "research/port_maxwell_gpu_fresnel_20261207/refine"
ARTIFACTS = ROOT / ".artifacts/paper2_unified_benchmark_20261208"
GPU_SOURCES = ("fresnel_dbim", "gpu_backend", "batched_vie", "block_recycle", "fourier_local", "kernel3",
               "cie3d", "chaumet_cg", "run_fresnel_t4", "operator_t4_study")


def build(path, sphere_pack, prior_online, shell_pack):
    online = "data/iop_processed/"
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".partial.zip")
    with ZipFile(pending,"w",compression=ZIP_DEFLATED) as output:
        for p in HERE.glob("*.py"):
            output.write(p, "voxel/"+p.name)
        for base in GPU_SOURCES:
            output.write(REFINE / (base+".py"), "refine/"+base+".py")
        output.write(REFINE.parent/"bench_dyadic.py","refine/bench_dyadic.py")
        for name in ("calibration.json","fit_observation.txt","target-02_fit.npz","target-02_predict_keys.npz"):
            output.write(prior_online / name, online + name)
        with ZipFile(sphere_pack) as packet:
            for name in ("target-00_fit.npz","target-00_predict_keys.npz"):
                output.writestr(online + name, packet.read(online+name))
        output.write(ARTIFACTS/"fresnel_iop_unit_calibration.json",online+"calibration_unit.json")
        with ZipFile(shell_pack) as packet:
            for name in packet.namelist():
                source = Path(name)
                if source.parts[:2] == (".artifacts", "paper2_unified_benchmark_20261208"):
                    if source.parent.name not in ("online","query") or source.suffix != ".npz":
                        raise ValueError(f"Unexpected shell online artifact {name}")
                    output.writestr(name,packet.read(name))
                elif source.suffix == ".py" and "private" not in source.parts:
                    output.writestr(name,packet.read(name))
                else:
                    raise ValueError(f"Unexpected source dependency {name}")
        shell = ARTIFACTS/"shell"
        for directory in ("online","query"):
            for p in (shell/directory).glob("p2shell26_*.npz"):
                output.write(p,p.relative_to(ROOT))
    pending.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--sphere-pack",type=Path,default=ARTIFACTS/"fresnel_interface_online_v3.zip")
    parser.add_argument("--shell-pack",type=Path,default=ARTIFACTS/"shell/online_colab.zip")
    parser.add_argument("--fresnel",type=Path,
                        default=ROOT/".artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed")
    args = parser.parse_args()
    build(args.out,args.sphere_pack,args.fresnel,args.shell_pack)


if __name__ == "__main__":
    main()
