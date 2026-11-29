"""Compare the same three continuation operators on archived TOP double rings."""
import csv
import time

from astra_material_spectra import FixedOperator, dense_green, extreme_hermitian
from run_archive_controls import public_case, truth
from inputs_model import HERE

import matplotlib.pyplot as plt
import numpy as np


def main():
    t0,c0=time.perf_counter(),time.process_time()
    name = "new_double_rings"
    case = public_case(name)
    reference = truth(name)
    real_green = dense_green(case, 0)
    real_operator = FixedOperator(real_green, reference)
    curves = {
        "F1": ("F1 real β", "#16877d", ":"),
        "D1_upper": ("Positive Im β", "#cc6f30", "--"),
        "D1_lower": ("D1 negative Im β", "#c23b4a", "-"),
        "D2": ("D2 internal loss", "#171c29", "-"),
    }
    entries, clouds = [], {"reference": reference}
    for i,t in enumerate(np.linspace(0,1,11)):
        a = 8*(.5/8)**t
        b = 3.75*np.sin(np.pi*t)**2 if t not in (0.,1.) else 0.
        alpha = (1-t)**2/(case.dx*case.shape[0])
        loss_operator = FixedOperator(dense_green(case, alpha), reference) if alpha else real_operator
        for variant,beta,operator,loss in (
            ("F1",a,real_operator,0.),
            ("D1_upper",a+1j*b,real_operator,0.),
            ("D1_lower",a-1j*b,real_operator,0.),
            ("D2",a,loss_operator,alpha),
        ):
            out, mode = operator.propagation(beta)
            entries.append({"case":name,"method":variant,"t":float(t),
                            "beta_real":float(beta.real),"beta_imag":float(beta.imag),
                            "alpha":float(loss),**out})
            clouds[f"{variant}_{i:02d}"] = mode
    result = HERE/"results"
    with (result/"archive_ring_spectra.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    np.savez_compressed(result/"archive_ring_spectral_modes.npz", **clouds)
    fig, axs = plt.subplots(1,3,figsize=(11.2,4.0),layout="constrained")
    for j,(metric,axes_title) in enumerate((
        ("radius","Spectral radius"),("norm2_full","Full operator 2-norm"),
        ("sigma_min_I_minus_XG_full","Min. singular value of I − XG"),
    )):
        ax = axs[j]
        for arm,(text,color,style) in curves.items():
            if j==2 and arm.startswith("D1"):
                continue
            rows = [item for item in entries if item["method"]==arm]
            ax.plot([r["t"] for r in rows],[r[metric] for r in rows],label=text,color=color,
                    linestyle=style,linewidth=1.75)
        ax.set_title(axes_title)
        ax.set_xlabel("Path parameter t")
        if j<2:
            ax.axhline(1, c="#929aaa", alpha=.6)
        ax.grid(alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("TOP archived double rings · fixed 32² materials")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="outside lower center",ncols=4,frameon=False)
    fig.savefig(HERE/"figures/archive_ring_spectra.png",dpi=170)
    plt.close(fig)
    imaginary = (real_green-real_green.conj().T)/(2j)
    import json
    receipt={"case":name,"passivity_minimum_eigenvalue":extreme_hermitian(imaginary,True),
             "full_Wall_s":time.perf_counter()-t0,"full_CPU_s":time.process_time()-c0}
    (result/"archive_ring_spectra.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt)


if __name__=="__main__":
    main()
