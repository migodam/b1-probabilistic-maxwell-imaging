"""Measure damping errors along the weakest singular modes of the original VIE."""
from __future__ import annotations

from collections import Counter
from time import perf_counter

import numpy as np
from scipy import linalg

from routeb_data import load_diagnostic
from routeb_diagnostics import CFG, write_json
from routeb_operators import HERE, Disk, ExactResponse, HelmholtzResponse, fourier, norm, relative


def run(id):
    begin=perf_counter()
    example=load_diagnostic(id)
    case=example.case
    truth=example.material_reference.reshape(-1)
    book=Counter()
    disk=Disk(case,book)
    reference=ExactResponse(disk,truth)
    seed=fourier(case.side,CFG["fourier_seed_count"])
    operator=-truth[:,None]*disk.matrix()
    operator[np.diag_indices_from(operator)]+=1
    gram=operator.conj().T@operator
    squares,v=linalg.eigh(gram,subset_by_index=(0,15),check_finite=False)
    sigma=np.sqrt(np.maximum(squares,np.finfo(float).tiny))
    left=operator@v/sigma
    right=reference.apply(seed)
    peak=np.sqrt(linalg.eigvalsh(gram,subset_by_index=(case.n-1,case.n-1),check_finite=False)[0])
    rows=[]
    for damping in CFG["loss_times_roi"]:
        p=HelmholtzResponse(case,truth,book,loss=damping)
        trial=p.apply(seed)
        defect=seed-operator@trial
        error=right-trial
        direct=v.conj().T@error
        modal=(left.conj().T@defect)/sigma[:,None]
        rows.append(dict(gamma_times_L=damping,defect=relative(defect,seed),response_error=relative(error,right),
                         energy_fraction_low16=(norm(direct)/norm(error))**2,
                         energy_fraction_low4=(norm(direct[:4])/norm(error))**2,
                         modal_identity_error=relative(direct-modal, direct)))
    return dict(case=id, weakest_sigma=float(sigma[0]),max_sigma=float(peak),
                condition_estimate=float(peak/sigma[0]),low16_sigma=sigma.tolist(),
                exact_weak_mode_orthogonality=norm(left.conj().T@left-np.eye(len(sigma))),
                ledger=dict(book),wall_s=perf_counter()-begin, rows=rows)


if __name__=="__main__":
    out=HERE/"verification"/"resonance_modes.json"
    results=[]
    for cid in CFG["layer1_cases"]:
        results.append(run(cid))
        print("PAID LOW MODES",cid,flush=True)
    write_json(out,dict(original_disk_weak_modes=results))
