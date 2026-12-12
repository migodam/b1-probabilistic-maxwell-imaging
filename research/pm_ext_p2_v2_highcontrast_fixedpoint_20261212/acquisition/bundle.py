"""Bundle just the source required by the remote solver."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/".artifacts"/HERE.parent.name/HERE.name
OUT.mkdir(parents=True,exist_ok=True)
files=[HERE/"collect.py"]
r=ROOT/"research"
files.extend(r/"pm_ext_p2_fixedpoint_spectral_20261212/acquisition"/f"{x}.py" for x in ("fine","block"))
files.extend(r/"port_maxwell_highres_3d_benchmark_20261211"/f"{x}.py" for x in ("acquire","contract","physics"))
files.extend(r/"port_maxwell_parasitic_ceiling_break_20261209"/f"{x}.py" for x in ("design","network"))
files.append(r/"port_maxwell_gpu_fresnel_20261207/refine/kernel3.py")
with ZipFile(OUT/"solver.zip","w",compression=ZIP_DEFLATED) as z:
    for path in files:
        z.write(path,path.relative_to(ROOT))
print(OUT/"solver.zip")
