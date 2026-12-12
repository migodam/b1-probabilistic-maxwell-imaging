"""Optional online-only runtime for a private GPU session, excluding score data."""
from pathlib import Path
import argparse
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "research/port_maxwell_gpu_fresnel_20261207/refine"
OBS = ROOT / ".artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed"
T = ["target-01","target-03"]
FIT = [f for f in range(4000,7251,250) if f != 5250]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--online",type=Path,default=OBS)
    args=parser.parse_args()
    cal = json.loads((args.online/"calibration.json").read_text())
    assert cal["calibration_id"] == "TwoSpheres-treams-full-helicity-L10-iop_processed"
    assert (args.online/"fit_observation.txt").read_text().strip()=="iop_processed"
    files = [HERE/"pair.py",HERE.parent/"implicit.py",
             SOURCE/"kernel3.py",SOURCE/"fresnel_dbim.py"]
    assert all(f.is_file() for f in files)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as z:
        for source in files:
            z.write(source,source.relative_to(ROOT).as_posix())
        for name in ("calibration.json","fit_observation.txt"):
            z.write(args.online/name,"online/"+name)
        for t in T:
            for role in ["fit","predict_keys"]:
                leaf = t+"_"+role+".npz"
                with np.load(args.online/leaf,allow_pickle=False) as a:
                    key = a["keys"]
                    assert key.shape[1]==5
                    if role=="fit":
                        assert set(a.files)=={"keys","waveform"}
                        assert list(np.unique(key[:,0]))==FIT and (key[:,4]==0).all()
                        assert a["waveform"].shape==(len(key),)
                    else:
                        assert set(a.files)=={"keys"} and len(key)==45927
                    # Serialize only the named arrays. No file metadata from an incoming archive.
                    import io
                    buf=io.BytesIO()
                    np.savez(buf,**{k:a[k] for k in a.files})
                    z.writestr("online/"+leaf,buf.getvalue())


if __name__=="__main__":
    main()
