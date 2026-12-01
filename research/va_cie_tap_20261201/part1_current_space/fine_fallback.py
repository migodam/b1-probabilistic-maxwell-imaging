"""Fine forward recovery using exact support restriction and CPU LU refinement."""
from __future__ import annotations

from collections import Counter
from time import perf_counter, process_time

import numpy as np
from scipy import linalg

from campaign_inputs import FFTGreen, _kernel


def support_lu_cpu(material, acquisition, tolerance=1e-8):
    """Eliminate only known zero-current forward cells and check the full complex128 equation."""
    begin,cpu = perf_counter(),process_time()
    B, _, _, centers, radius, k = acquisition
    side = int(round(np.sqrt(len(material))))
    shape = (side,side)
    kernel = _kernel(centers, shape, radius, k)
    counts = Counter()
    green = FFTGreen(kernel, shape, counts)
    active = np.flatnonzero(material)
    px, py = np.unravel_index(active, shape)
    h,w = kernel.shape
    m = material[active]
    rhs = material[:,None]*B
    scale = np.linalg.norm(rhs, axis=0)
    scale = np.where(scale>0,scale,1.)
    attempts = []
    for dtype in (np.complex64,np.complex128):
        matrix = np.empty((len(active),len(active)),dtype=dtype,order="F")
        for begin_col in range(0,len(active),128):
            stop_col = min(begin_col+128,len(active))
            i = (px[:,None]-px[None,begin_col:stop_col])%h
            j = (py[:,None]-py[None,begin_col:stop_col])%w
            matrix[:,begin_col:stop_col] = -m[:,None]*kernel[i,j]
        matrix.flat[::len(active)+1] += 1.
        lu = linalg.lu_factor(matrix, overwrite_a=True, check_finite=False)
        counts["CPU_support_LU"] += 1
        counts["CPU_support_LU_matrix_entries"] += len(active)**2
        current = np.zeros_like(rhs)
        residual = rhs.copy()
        for i in range(1,9):
            correction = linalg.lu_solve(lu,residual[active].astype(dtype),
                                        overwrite_b=True,check_finite=False)
            counts["CPU_support_LU_RHS"] += B.shape[1]
            current[active] += correction
            residual = rhs-current+material[:,None]*green.apply(current)
            maximum = float(np.max(np.linalg.norm(residual,axis=0)/scale))
            if maximum <= tolerance:
                break
        del lu, matrix
        passed = np.isfinite(maximum) and maximum<=tolerance
        row = dict(alpha=0., qualified=bool(passed), method=f"CPU_support_LU_{np.dtype(dtype).name}_refined",
                   iterations=i, max_original_state_relres=maximum if np.isfinite(maximum) else None)
        attempts.append(row)
        if passed:
            break
    report = dict(solves=attempts,cpu_s=process_time()-cpu,wall_s=perf_counter()-begin,
                  counts=dict(counts), active_support_cells=len(active))
    if not attempts[-1]["qualified"]:
        raise RuntimeError(f"CPU original-equation forward recovery failed: {report}")
    return current, report
