from time import perf_counter
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from te_score import fitted_material
from te_setup import MATCHED, K, FVM, HOLD, receivers
from te_fvm import TEFluxReference
p=np.array([-.19,.07,.25,.14,.31,3.9, .29,-.14,.26,.032,-.59,4.6])
f,theta,angle=HOLD["hold_freq"]
now=perf_counter()
op=TEFluxReference(FVM[1],k=K*f,exterior_ratio=2.5,pml_start=MATCHED[1],
                   pml_width=MATCHED[2],damping=MATCHED[3])
eta_east, eta_north=op._edge_coefficients(fitted_material(p),13)
east,north=eta_east*op.vacuum_east,eta_north*op.vacuum_north
a=op._operator(east,north)+diags(op.mass,format="csr")
c=op._operator(east-op.vacuum_east,north-op.vacuum_north)
phase=op.x[:,:,None]*np.cos(theta)+op.y[:,:,None]*np.sin(theta)
inc=np.exp(1j*op.k*phase.reshape(-1,len(theta)))
rhs=-(c@inc)[op.active]
ai=a[op.active][:,op.active].tocsc()
print("assembly",perf_counter()-now,ai.shape,ai.nnz,flush=True)
out=[]
for column,kwargs in (("COLAMD",{}),("MMD_AT_PLUS_A",dict(diag_pivot_thresh=.015,options={"SymmetricMode":True}))):
    now=perf_counter()
    fact=splu(ai,permc_spec=column,**kwargs)
    solved=fact.solve(np.asfortranarray(rhs))
    took=perf_counter()-now
    res=np.linalg.norm(ai@solved-rhs)/np.linalg.norm(rhs)
    print(column,"seconds",took,"res",res,"lu nnz",fact.nnz,flush=True)
    state=np.zeros_like(inc)
    state[op.active]=solved
    out.append(op.receivers(state.reshape(op.n,op.n,-1),*receivers(angle)))
print("relative",np.linalg.norm(out[0]-out[1])/np.linalg.norm(out[0]))
