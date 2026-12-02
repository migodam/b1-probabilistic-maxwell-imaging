"""Protected XINAN runner, using the already-established Part2 CUDA environment."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

import numpy as np
from scipy.sparse import eye

import gpu_compact_audit as audit

HERE=Path(__file__).resolve().parent
TRACK_A=Path(r'D:\AI\HC_CIE_LARGE_SCALE_20261130\track_A')


def initialize():
    os.environ['TRACK_A_CUDSS']=str(TRACK_A/'deps'/'nvidia'/'cu12'/'bin')
    sys.path.insert(0,str(TRACK_A))
    import torch
    from cudss_factor import CudaHelmholtz, _MEMORY_ESTIMATES, _library
    if not torch.cuda.is_available() or 'RTX 4060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected the existing CUDA RTX 4060 device')
    if torch.version.cuda is None or not torch.version.cuda.startswith('12.'):
        raise RuntimeError('Expected the existing CUDA 12 Torch runtime')
    return torch, CudaHelmholtz, _MEMORY_ESTIMATES, _library().version


def run():
    torch,CudaHelmholtz,mem_parameter,version=initialize()
    device=torch.device('cuda',0)
    free_before = torch.cuda.mem_get_info(device)[0]
    environment = {'backend':'inherited Part2 CudaHelmholtz, Torch + cuDSS',
                                'torch_version':torch.__version__,'cudss_version':version,
                                'cuda_version':torch.version.cuda,
                                'device':torch.cuda.get_device_name(device),
                                'free_bytes_initial':free_before}

    def existing_solve(A,B,cap_bytes):
        values={}
        counts=defaultdict(float)

        class CappedCuda(CudaHelmholtz):
            def _data(self, parameter, datatype, *, optional=False):
                result=super()._data(parameter,datatype,optional=optional)
                if parameter == mem_parameter and (
                    result is None or not 0<int(result[1])<=cap_bytes
                ):
                    raise RuntimeError('cuDSS cannot verify a numerical factor within the planned GPU memory')
                return result

        start=perf_counter()
        factor=CappedCuda(eye(A.shape[0],format='csr',dtype='complex128'),
                          A,device,torch.complex128,counts,values)
        try:
            factored=perf_counter()
            input_tensor=torch.tensor(np.ascontiguousarray(B),dtype=torch.complex128,device=device)
            # Identity background makes the inherited preconditioner application the raw sparse solve.
            result=factor.apply(input_tensor,adjoint=False).cpu().numpy().copy()
            torch.cuda.synchronize(device)
        finally:
            factor.close()
        end=perf_counter()
        return result, {'total_s':end-start,
                        'planning_s':values['symbolic_analysis_wall_seconds'],
                        'factor_s':values['numerical_factor_wall_seconds'],
                        'solve_and_copy_s':end-factored,
                        'peak_device_bytes_estimated':values['cudss_memory_estimates_bytes']['peak_device'],
                        'factor_detail':values, 'counts':dict(counts)}

    audit.run([64,128],min(5900*1024**2,int(.8*free_before)),
              HERE/'GPU_CUDA_AUDIT.json',existing_solve,environment)


if __name__=='__main__':
    start=perf_counter()
    path=HERE/'GPU_REMOTE_STATUS.json'
    state={'scope':'public analytic material only','state':'running'}
    code=0
    try:
        run()
        state['state']='completed'
    except Exception as error:
        state.update(state='failed',error_type=type(error).__name__,failure=str(error))
        code=1
    state['wall_s']=perf_counter()-start
    path.write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(state,ensure_ascii=False),flush=True)
    raise SystemExit(code)
