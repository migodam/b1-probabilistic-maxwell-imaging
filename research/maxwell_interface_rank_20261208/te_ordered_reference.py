"""Same finite-volume TE matrix with symmetric minimum-degree ordering."""

from time import perf_counter

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from te_setup import FVM, K, MATCHED, receivers
from te_fvm import TEFluxReference


def ordered_reference(group, material, ppw=FVM[1]):
    start=perf_counter()
    ratio,theta,angle=group
    op=TEFluxReference(ppw,k=ratio*K,exterior_ratio=2.5,pml_start=MATCHED[1],
                       pml_width=MATCHED[2],damping=MATCHED[3])
    eta_east,eta_north=op._edge_coefficients(material,13 if ppw>=FVM[1] else 9)
    east,north=eta_east*op.vacuum_east,eta_north*op.vacuum_north
    total=op._operator(east,north)+diags(op.mass,format="csr")
    contrast=op._operator(east-op.vacuum_east,north-op.vacuum_north)
    phase=op.x[:,:,None]*np.cos(theta)+op.y[:,:,None]*np.sin(theta)
    incident=np.exp(1j*op.k*phase.reshape(-1,len(theta)))
    rhs=-(contrast@incident)[op.active]
    matrix=total[op.active][:,op.active].tocsc()
    assembled=perf_counter()
    method="MMD_AT_PLUS_A"
    try:
        lu=splu(matrix,permc_spec=method,diag_pivot_thresh=.015,options={"SymmetricMode":True})
        solution=lu.solve(np.asfortranarray(rhs))
        relative=np.linalg.norm(matrix@solution-rhs,axis=0)/np.maximum(np.linalg.norm(rhs,axis=0),1e-30)
    except RuntimeError:
        relative=np.full(len(theta),np.inf)
    if not np.isfinite(relative).all() or max(relative)>1e-9:
        method="COLAMD fallback"
        lu=splu(matrix)
        solution=lu.solve(np.asfortranarray(rhs))
        relative=np.linalg.norm(matrix@solution-rhs,axis=0)/np.maximum(np.linalg.norm(rhs,axis=0),1e-30)
        if not np.isfinite(relative).all() or max(relative)>1e-9:
            raise ArithmeticError(f"Reference original-system residual {max(relative):g}")
    solved=perf_counter()
    scattered=np.zeros_like(incident)
    scattered[op.active]=solution
    wave=op.receivers(scattered.reshape(op.n,op.n,-1),*receivers(angle))
    return wave,dict(wall_seconds=perf_counter()-start,assembly_wall_s=assembled-start,
                     factor_and_solve_wall_s=solved-assembled,lu_ordering=method,
                     active_unknowns=len(op.active),lu_nonzero=lu.nnz,
                     relative_residuals=relative.tolist())
