"""Independent Mie check at the low, mid and extrapolation frequencies."""
import os
for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import csv
from time import perf_counter, process_time
import numpy as np
from b_model import BASE, HERE, TAU, Fixture, debye, contract
from qualify_physics import mie_cross_section, computed_cross_sections
from acquire import parent_grid

RADIUS = .229
THETA = (11.30,28.40,.64)


def occupancy():
    n=32
    h=1.25/n
    xyz=(np.arange(n)+.5-n/2)*h
    points=np.stack(np.meshgrid(xyz,xyz,xyz,indexing="ij"),axis=-1)
    offsets=(np.arange(4)+.5)/4-.5
    fractions=np.zeros((n,)*3)
    for key in np.ndindex(4,4,4):
        q=points + h*offsets[list(key)]
        fractions+=(np.sum(q*q,axis=-1)<RADIUS**2)
    fractions/=64
    return {32:fractions,16:parent_grid(fractions)}


def main(device):
    start,cpu=perf_counter(),process_time()
    volume=occupancy()
    rows=[]
    for f in (1.5,4.5,7.2):
        k=2*np.pi*f/3
        eps=debye(THETA,f)
        sca_exact,ext_exact=mie_cross_section(k,RADIUS,eps/BASE)
        for n,fine in ((32,True),(16,True),(16,False)):
            t,c=perf_counter(),process_time()
            model=Fixture(n,f,fine=fine,device=device)
            # The reference routines assume a real, nonnegative occupancy x
            # and a common complex contrast amplitude multiplying x.
            model.alpha=eps/BASE-1
            x=volume[n].ravel()
            sca,ext,err=computed_cross_sections(model,x)
            row=dict(n=n,galerkin=int(fine),frequency_GHz=f,eps_real=float(eps.real),eps_imag=float(eps.imag),
                     mie_sca=sca_exact,mie_ext=ext_exact,mie_abs=ext_exact-sca_exact,
                     sca=sca,ext=ext,absorption=ext-sca,
                     err_sca=abs(sca/sca_exact-1),err_ext=abs(ext/ext_exact-1),
                     err_abs=abs((ext-sca)/(ext_exact-sca_exact)-1),residual=err,
                     err_volume=abs(x.sum()*model.h**3/(4*np.pi*RADIUS**3/3)-1),
                     device=device,wall_s=perf_counter()-t,cpu_s=process_time()-c,
                     mps_s=model.ledger["mps_resident_wall_s"],
                     mps_cpu_audit_s=model.ledger["mps_cpu_c128_audit_wall_s"],
                     mps_cpu_fallback=model.ledger["mps_cpu_fallback_calls"])
            if not np.isfinite([sca,ext,err]).all() or err>3e-6:
                raise ArithmeticError(row)
            print(n, fine, f, row["err_sca"],row["err_ext"],row["err_abs"],row["residual"],flush=True)
            rows.append(row)
            del model
    with (HERE/"evidence/b_check_mie.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    contract.write_json(HERE/"evidence/b_check_mie.json",dict(theta=THETA,tau_s=TAU,
                        radius=RADIUS,units="3GHz bath wavelength squared",
                        wall_s=perf_counter()-start,cpu_s=process_time()-cpu,rows=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    main(parser.parse_args().device)
