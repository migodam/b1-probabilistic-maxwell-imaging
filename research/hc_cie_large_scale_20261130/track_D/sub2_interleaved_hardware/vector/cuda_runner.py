"""Isolated XINAN entry point. Runs on the scheduled device after D1 completion."""
import os
from pathlib import Path
from time import perf_counter,process_time
from zipfile import ZIP_DEFLATED,ZipFile

root=Path(__file__).resolve().parent
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ.update(SRAP_DEVICE="cuda",D2_RESUME="1",SRAP_VECTOR_DIR=str(root/"operator"),
                  TRACK4_VECTOR_DIR=str(root/"track4_reuse"),
                  D2_METRICS_DIR=str(root/"resources"))
begin,cpu=perf_counter(),process_time()
from d2_vector import torch,write_json
from invert import run

assert torch.cuda.is_available()
write_json(root/"online"/"cuda_startup.json",dict(
    device=torch.cuda.get_device_name(),cuda=torch.version.cuda,pytorch=torch.__version__,
    wall_s=perf_counter()-begin,cpu_s=process_time()-cpu))
run()
torch.cuda.synchronize()
with ZipFile(root/"d2_vector_cuda_fit_results.zip","w",ZIP_DEFLATED) as z:
    for path in sorted((root/"online").glob("*")):
        z.write(path,path.relative_to(root))
