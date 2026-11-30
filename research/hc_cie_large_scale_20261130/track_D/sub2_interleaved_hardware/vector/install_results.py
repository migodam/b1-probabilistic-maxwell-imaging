"""Install the expected CUDA predictions from the isolated stage."""
import json
from pathlib import Path
from zipfile import ZipFile

root=Path(__file__).resolve().parent
cfg=json.loads((root/"FREEZE.json").read_text())
expected={f"online/{surface}_{layout}_{i:02d}.{extension}"
          for i in cfg["objects"] for surface in cfg["surfaces"] for layout in cfg["layouts"]
          for extension in ("npz","json")}
expected.update(("online/cohort_seal.json","online/cost.json","online/cuda_startup.json"))
with ZipFile(root/"d2_vector_cuda_fit_results.zip") as z:
    assert z.testzip() is None and set(z.namelist())==expected
    z.extractall(root)
