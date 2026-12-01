"""A smooth, capped virtual absorption dose from online public data."""
from __future__ import annotations

from math import pi
from time import perf_counter, process_time

import numpy as np
from scipy import linalg


def support_window(wavelengths):
    """Dimensionless electrical window, with a smooth upper taper above 4 wavelengths."""
    rise = (wavelengths / 1.75)**8
    return (rise/(1.+rise))/(1.+(wavelengths/4.75)**10)


def dose(case):
    """Use a regularized, receiver-visible current to estimate first internal reillumination."""
    start, cpu = perf_counter(), process_time()
    groups = {}
    for col, observed in enumerate(case.mask.T):
        groups.setdefault(observed.tobytes(), []).append(col)
    j = np.zeros_like(case.B, dtype=np.complex128)
    for columns in groups.values():
        observed = case.mask[:, columns[0]]
        S = case.S[observed].astype(np.complex128, copy=False)
        Y = case.Y[observed][:, columns]
        if S.size:
            gram = S @ S.conj().T
            ridge = 0.0025*float(np.trace(gram).real)
            gram.flat[::len(gram)+1] += ridge
            j[:, columns] = S.conj().T @ linalg.solve(gram, Y, assume_a="pos", check_finite=False)
    bounced = case.green().apply(j)
    rho2 = float(np.mean(np.sum(np.abs(bounced)**2, axis=0)/np.sum(np.abs(case.B)**2, axis=0)))
    wavelengths = case.k0*case.roi_L/(2*pi)
    window = support_window(wavelengths)
    depth = window/np.sqrt(1. + rho2)
    return dict(law="electrical_window_capped_reillumination_v1",
                public_roi_L=float(case.roi_L), wavelengths=float(wavelengths),
                k0L=float(2*pi*wavelengths), rho2=rho2,
                rho=float(np.sqrt(rho2)), electrical_window=float(window),
                alpha0_L=float(depth), alpha0=float(depth/case.roi_L),
                weighted_loading=float(depth*np.sqrt(rho2)),
                receiver_gram_solves=len(groups), wall_s=perf_counter()-start,
                cpu_s=process_time()-cpu)
