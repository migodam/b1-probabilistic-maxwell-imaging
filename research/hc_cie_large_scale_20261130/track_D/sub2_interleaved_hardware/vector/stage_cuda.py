"""Stage exactly four public port-map contracts and their legal noisy local acquisitions."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile

root=Path(__file__).resolve().parent
project=root.parents[4]
srap=project/"research/srap_cie_array_study_20261121/vector"
track4=project/".artifacts/hc_cie_parallel_20261129/track4_array_wavefront/vector"
meta=json.loads((root/"FREEZE.json").read_text())
files={root/name:name for name in ("FREEZE.json","d2_vector.py","invert.py","cuda_runner.py","run_xinan.cmd")}
for name in ("common.py","online.py","FREEZE.json"):
    files[track4/name]=f"track4_reuse/{name}"
files[srap/"physics.py"]="operator/physics.py"
files[root.parent/"hardware_metrics.py"]="resources/hardware_metrics.py"
for idx in meta["objects"]:
    for surface in meta["surfaces"]:
        for layout in meta["layouts"]:
            name=f"acquisition/online/{surface}_{layout}_{idx:02d}.npz"
            files[root/name]=name
with ZipFile(root/"d2_vector_cuda_public_inputs.zip","w",ZIP_DEFLATED) as z:
    for path,name in files.items():
        z.write(path,name)
