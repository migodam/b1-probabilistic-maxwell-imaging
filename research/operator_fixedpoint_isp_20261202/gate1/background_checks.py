"""Native-background checks of finite dark spaces and flux reaction matrices."""
from time import perf_counter, process_time
import json

import numpy as np
from scipy.linalg import lu_factor, lu_solve, svd, eigh
from threadpoolctl import threadpool_limits

from exact import Ports, dense_block
from prepare import DATA, HERE, load


def check(filename):
    tick,cpu=perf_counter(),process_time()
    op=Ports(load(DATA/"online"/filename))
    n=len(op.B)
    gamma=.5
    g=dense_block(op.volume.kernel,op.shape,np.arange(n))
    eye=np.eye(n,dtype=complex)
    b=lu_factor(g+1j*gamma*eye,check_finite=False)
    right_solve=lambda a:lu_solve(b,a.T,trans=1,check_finite=False).T
    all_rows=op.S[np.flatnonzero(op.mask[:,0])]
    c=right_solve(all_rows)
    row_stack=[c]
    ranks=[]
    for _ in range(4):
        s=np.linalg.svd(np.vstack(row_stack),compute_uv=False)
        ranks.append(dict(rows=sum(len(j) for j in row_stack), relative_cutoff=1e-8,
                          rank=int(np.count_nonzero(s>s[0]*1e-8)),
                          s_top=float(s[0]),s_tail=float(s[-1])))
        row_stack.append(row_stack[-1]-2j*gamma*right_solve(row_stack[-1]))
    _,s,vh=svd(c,full_matrices=False,check_finite=False)
    valid=s>1e-10*s[0]
    rowspan=vh[valid]
    hidden_return=row_stack[1] - (row_stack[1]@rowspan.conj().T)@rowspan
    _,sv,vr=svd(hidden_return,full_matrices=False,check_finite=False)
    v=vr[0].conj()
    j=lu_solve(b,v,check_finite=False)
    nonnorm=np.linalg.norm(all_rows,2)
    m=np.full(n,.7)
    physical=np.linalg.solve(eye - m[:,None]*g,j)
    h=(g-g.conj().T)/(2j)
    a=(g+g.conj().T)/2
    e,z=eigh(h,check_finite=False)
    tol=1e-12*max(float(e[-1]),1)
    d=e>tol
    flux=z[:,d]*np.sqrt(e[d])
    factor_flux_error=np.linalg.norm(h-flux@flux.conj().T)/np.linalg.norm(h)
    reaction=np.diag(1/m)-a
    kt=flux.conj().T@np.linalg.solve(reaction,flux)
    idr=np.eye(len(kt))
    direct=idr+2j*flux.conj().T@np.linalg.solve(reaction-1j*h,flux)
    cayley=np.linalg.solve(idr-1j*kt,idr+1j*kt)
    result=dict(observation=filename, single_frequency_dark_dimensions=[n-r["rank"] for r in ranks],
                rows_and_ranks=ranks, projected_background_return=float(sv[0]),
                direct_dark_relative=float(np.linalg.norm(c@v)/np.linalg.norm(c,2)),
                material_off_dark_port_relative=float(np.linalg.norm(all_rows@j)/(nonnorm*np.linalg.norm(j))),
                material_on_return_relative=float(np.linalg.norm(all_rows@physical)/(nonnorm*np.linalg.norm(j))),
                radiation_rank=int(len(kt)), hermitian_imag_min=float(e[0]),
                gram_factor_relative=float(factor_flux_error),
                exact_k_cayley_relative=float(np.linalg.norm(direct-cayley)/np.linalg.norm(direct)),
                k_cayley_unitarity_spectral=float(np.linalg.norm(cayley.conj().T@cayley-idr,2)),
                elapsed_wall_s=perf_counter()-tick,elapsed_cpu_s=process_time()-cpu)
    return result


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        out=[check(f) for f in ("austria_eps7_400MHz__half_fold--400MHz.npz",
                               "fresnel_2001_dielTM_dec8f_2GHz__interleaved--2.npz")]
    (HERE/"background_checks.json").write_text(json.dumps(out,indent=2)+"\n")
    for row in out:
        print(row["observation"],row["single_frequency_dark_dimensions"],
              row["material_on_return_relative"],row["exact_k_cayley_relative"])
