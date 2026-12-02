"""Full real material Schur spectra at identical original Maxwell states."""
from __future__ import annotations

from collections import Counter
from time import perf_counter

import numpy as np
from scipy import linalg

from routeb_data import load_diagnostic
from routeb_diagnostics import write_json
from routeb_operators import HERE, Disk, ExactResponse, HelmholtzResponse, build_basis, fourier, receivers


def schur_block(case, disk, groups, space, m, e, soft):
    n = m.size
    w = 1/(1+2*m)
    y2 = (abs(case.Y)**2).sum(axis=0)
    b2 = (abs(case.B)**2).sum(axis=0)
    dose = w[:, None]*e/np.sqrt(b2)
    diagonal = (abs(dose)**2).sum(axis=1)
    work = []
    for receiver, basis in zip(groups, space):
        u = basis.full(receiver, soft)
        a = w[:,None]*disk.action(u,m)
        su = receiver.s@u
        for source in receiver.columns:
            design = np.vstack((su/np.sqrt(y2[source]), a/np.sqrt(b2[source])))
            q, r = linalg.qr(design, mode="economic", check_finite=False)
            if np.min(abs(np.diag(r)))<=1e-11*np.linalg.norm(r,2):
                q = linalg.orth(design, rcond=1e-11)
            work.append(q[-n:].conj().T*dose[:,source])
    block = np.concatenate(work,axis=0)
    value = -(block.real.T@block.real+block.imag.T@block.imag)
    value[np.diag_indices(n)] += diagonal
    values = linalg.eigvalsh((value+value.T)*.5,check_finite=False,overwrite_a=True)
    return values, np.trace(value)


def main():
    output = HERE/"development/full_schur"
    output.mkdir(exist_ok=True)
    ids = ("austria_eps4_400MHz","va1_hold_011__full10","part2_main_0012__6l")
    for id in ids:
        began = perf_counter()
        item = load_diagnostic(id)
        case = item.case
        disk = Disk(case)
        truth = item.material_reference.reshape(-1)
        original = ExactResponse(disk, truth)
        j = original.apply(truth[:,None]*case.B)
        e = case.B+disk.green(j)
        groups, _ = receivers(case,15,disk.counts)
        modes = fourier(case.side,80)
        spectra, rows = {}, []
        for name, ref in (("oracle",truth),("early",item.early_material)):
            p = HelmholtzResponse(case,ref,disk.counts)
            inverse = original if name=="oracle" else ExactResponse(disk,ref)
            for method, action in (("fourier",None),("pde9",p.apply),("exact",inverse.apply)):
                bases=[build_basis(g,modes,48,24,disk.counts,response=action,
                                   seed=modes[:,:24]) for g in groups]
                for soft in (False,True):
                    key = name+"_"+method+("_soft" if soft else "_hard")
                    values, t = schur_block(case,disk,groups,bases,truth,e,soft)
                    spectra[key]=values
                    rows.append(dict(key=key, min=float(values[0]),median=float(np.median(values)),
                                     max=float(values[-1]),trace=float(t),full_real_dimension=truth.size,
                                     active_rank=int(np.count_nonzero(values>values[-1]*1e-10))))
        np.savez_compressed(output/f"{id}.npz",**spectra)
        write_json(output/f"{id}.json",dict(case=id, rows=rows, counts=dict(disk.counts),
                                           wall_s=perf_counter()-began))
        print("PAID FULL SCHUR",id,flush=True)


if __name__=="__main__":
    main()
