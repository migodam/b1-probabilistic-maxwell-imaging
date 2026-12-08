"""Summarize the replayed propagation, physically scaled modes and data forcing."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
import numpy as np

from dynamics import FOLLOWUP
from observations import CASES, GRID, HORIZONS, KS, SEEDS
from run import METHODS, arm_dir

COLORS = {"tsom": "#2b6777", "cie": "#b84730"}
LABELS = {"tsom": "FFT-TSOM", "cie": "CIE-TSOM"}


def load_json(path):
    return json.loads(path.read_text())


def pool(root):
    return {(case, method): {k: load_json(root / "diagnostics" / case / method / f"checkpoint_{k}.json")
                             for k in (*KS, FOLLOWUP[case])} for case in CASES for method in METHODS}


def local_table(checkpoints, output):
    rows = []
    for (case, method), item in checkpoints.items():
        for k, row in item.items():
            for h, finite in row["finite"].items():
                c, r = row["local"], row["ritz"]
                j2x = finite["Ja_to_x"]
                rows.append(dict(case=case, method=method, k=k, h=int(h), targeted=row["targeted"],
                                 ritz_rho=r["rho"], ritz_leading_residual=r["relative_ritz_residuals"][0],
                                 ritz_sweep_earlier=r["rho_previous"], norm_local_lower_bound=c["norm_lower_bound"],
                                 norm_local_pair_residual=c["relative_residuals"][0],
                                 frozen_lower_bound=finite["frozen"]["norm_lower_bound"],
                                 trajectory_lower_bound=finite["along"]["norm_lower_bound"],
                                 ja_to_x_lower_bound=j2x["norm_lower_bound"],
                                 ja_to_x_pair_residual=j2x["relative_residuals"][0],
                                 top5_ja_to_x=";".join(map(str,j2x["values"])),
                                 adjacent_top_alignment=abs(row["alignment"][0][0]),
                                 **row["physical_blocks"]))
    with (output/"operator_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def operator_figure(checkpoints, output):
    fig, axes = plt.subplots(3, 3, figsize=(13, 9.0), layout="constrained")
    for ci, (case, contrast) in enumerate(CASES.items()):
        a, b, c = axes[:, ci]
        a.set_title(f"Austria, χ={contrast:g}")
        for method in METHODS:
            rows = checkpoints[case, method]
            color = COLORS[method]
            a.plot(KS, [rows[k]["ritz"]["rho"] for k in KS], "o--", color=color, lw=1.4)
            a.plot(KS, [rows[k]["local"]["norm_lower_bound"] for k in KS], "s-", color=color,
                   label=LABELS[method], lw=1.2)
            for i, k in enumerate(KS):
                selector = np.arange(len(HORIZONS)) + i*(len(HORIZONS)+1)
                prod = rows[k]["finite"]
                b.plot(selector, [prod[str(h)]["along"]["norm_lower_bound"] for h in HORIZONS], "o-", color=color, ms=3)
                b.plot(selector, [prod[str(h)]["frozen"]["norm_lower_bound"] for h in HORIZONS], "x--", color=color, ms=4)
                c.plot(selector, [prod[str(h)]["Ja_to_x"]["norm_lower_bound"] for h in HORIZONS], "o-", color=color, ms=3)
        for ax in (a,b,c):
            ax.set_yscale("log")
            ax.axhline(1, color="0.5", linestyle=":", lw=1)
            ax.grid(axis="y", which="major", alpha=.25)
        a.set(xlabel="Checkpoint k", xticks=KS)
        selector = [i*(len(HORIZONS)+1)+j for i in range(3) for j in range(len(HORIZONS))]
        for ax in (b,c):
            ax.set_xticks(selector, [f"{k}+{h}" for k in KS for h in HORIZONS], rotation=55)
    axes[0,0].set_ylabel("Local norm (solid), Ritz ρ (dashed)")
    axes[1,0].set_ylabel("Actual product (solid), frozen power (dashed)")
    axes[2,0].set_ylabel("Ambiguous current to material gain")
    axes[2,1].set_xlabel("Injection checkpoint k + propagation h")
    axes[0,1].legend(loc="best", fontsize="small")
    fig.suptitle("Finite-time iteration gains in fixed physical units; operator norms are lower bounds")
    fig.savefig(output/"operator_gains.png", dpi=155)
    plt.close(fig)


def heatmap(checkpoints, output):
    fig, axes = plt.subplots(3,4, figsize=(15,10.7), layout="constrained")
    images = []
    for i,(case,contrast) in enumerate(CASES.items()):
        for m,method in enumerate(METHODS):
            rows = checkpoints[case, method]
            for j,field in enumerate(("x","Ja")):
                ax = axes[i,m*2+j]
                matrix, labels = [], []
                for k in KS:
                    for name in ("x","Ja","Jd"):
                        ledger = rows[k][f"fd_random_{name}"] if name != "Jd" else rows[k]["fd_anchor"]
                        matrix.append([t[field] for t in ledger if name != "Jd" or t["epsilon"] == 1e-5])
                        labels.append(f"{k} / {name}")
                values = np.array(matrix)
                image = ax.imshow(np.maximum(values,1e-5), cmap="magma", aspect="auto", norm=LogNorm(1e-4,10))
                images.append(image)
                for y,x in np.ndindex(values.shape):
                    v = values[y,x]
                    ax.text(x,y,f"{v:.2g}", color="white" if v<.2 else "black", ha="center", va="center", fontsize=7.4)
                ax.set(xticks=range(4), xticklabels=HORIZONS, yticks=range(9), yticklabels=labels if m==j==0 else [],
                       title=f"χ={contrast:g}  {LABELS[method]} → {field}")
                ax.axhline(2.5, color="white", lw=.55)
                ax.axhline(5.5, color="white", lw=.55)
                if i==2:
                    ax.set_xlabel("Steps after injection")
    fig.colorbar(images[0], ax=axes, label="Gain, central nonlinear replay (epsilon ≤ 1e−5)", fraction=.024)
    fig.suptitle("One state perturbation, same measurement. Jd is a one-step anchor offset")
    fig.savefig(output/"cascade_heatmap.png", dpi=155)
    plt.close(fig)


def directions(root, output):
    fig, axes = plt.subplots(3,4, figsize=(13.5, 10.3), layout="constrained")
    sub = ("Input current RMS", "Next material perturbation", "Readout from residual mismatch", "Clean total field RMS")
    for i, (case, contrast) in enumerate(CASES.items()):
        k = FOLLOWUP[case]
        with np.load(root / "diagnostics" / case / "cie" / f"directions_{k}.npz") as f:
            values = (np.sqrt(np.mean(abs(f["physical_J_in"])**2,axis=1)), f["dx"], f["mismatch"],
                      np.sqrt(np.mean(abs(f["E"])**2,axis=1)))
        symmetric = max(np.max(abs(q)) for q in values[1:3])
        for j, (ax,v) in enumerate(zip(axes[i],values,strict=True)):
            color = {"cmap":"RdBu_r", "norm":TwoSlopeNorm(0,-symmetric,symmetric)} if j in (1,2) else {"cmap":"viridis"}
            image = ax.imshow(v.reshape(GRID,GRID), origin="lower", extent=(-1.6,1.6,-1.6,1.6), **color)
            fig.colorbar(image, ax=ax, fraction=.05, format="%.2g")
            ax.set_title(sub[j] if i==0 else "")
            if j==0:
                ax.set_ylabel(f"χ={contrast:g}, k={k}\ny / λ")
            else:
                ax.set_yticklabels([])
            if i==2:
                ax.set_xlabel("x / λ")
            else:
                ax.set_xticklabels([])
    fig.suptitle("CIE-TSOM: leading physical Ja→x direction at peak-adjacent checkpoints")
    fig.savefig(output/"dangerous_directions.png", dpi=160)
    plt.close(fig)


def data_figure(root, output):
    fig, axes = plt.subplots(2,3, figsize=(14,7.3), layout="constrained")
    analysis = {}
    seed = SEEDS[0]
    for i,(case,contrast) in enumerate(CASES.items()):
        a,b = axes[:,i]
        a.set_title(f"χ={contrast:g}, seed {seed}")
        for method in METHODS:
            folder = root / "diagnostics" / case / method
            d = load_json(folder / "data.json")
            clean_file = arm_dir(root,case,method)
            v = load_json(clean_file/f"noise0.1_seed{seed}.json")["trace"]
            color = COLORS[method]
            x = np.array([r["x"] for r in d["noise"][str(seed)]["gains"]])
            a.plot(np.arange(1,len(x)),np.maximum(x[1:],1e-9),color=color,ls="--",label=f"{LABELS[method]} infinitesimal")
            a.plot(np.arange(1,len(v)),[r["g_x"] for r in v[1:]],color=color,label=f"{LABELS[method]} 0.1%")
            k0 = FOLLOWUP[case]
            t = k0+1
            contrib = d["signed_material_contributions"][str(t)]
            contribution = np.asarray(contrib["per_step"])
            b.plot(np.arange(1,t+1),contribution/max(contrib["gain"],1e-300),"o-",color=color,ms=3)
            info = {}
            with np.load(folder/"data_directions.npz") as tangent, np.load(folder/f"directions_{k0}.npz") as modes, \
                    np.load(clean_file/"clean.npz") as clean, np.load(clean_file/f"noise0.1_seed{seed}.npz") as noisy:
                s = tangent[f"state_{t}"][:GRID**2]
                u = modes["material_output_h1"]
                actual = noisy["x"][t] - clean["x"][t]
                for name,value in (("data_tangent",s),("finite_data",actual)):
                    info[f"{name}_fraction_in_top5_Ja_to_x_output"] = float(np.linalg.norm(u.T@value)**2 /
                                                                            max(np.linalg.norm(value)**2,1e-300))
            analysis[f"{case}/{method}"] = dict(related_output_step=t, forcing_closure=contrib["sum"]/max(contrib["gain"],1e-300),
                                                 reachability=info)
        a.set_yscale("log")
        a.set(xlabel="Iteration", xlim=(1,200))
        b.axhline(0,color=".35",lw=.6)
        b.set(xlabel="Measurement forcing step",title=f"Signed share of δx at output step {FOLLOWUP[case]+1}")
    axes[0,0].set_ylabel("Material noise gain")
    axes[1,0].set_ylabel("Projection onto final noise direction / its norm")
    axes[0,2].legend(fontsize="x-small")
    fig.suptitle("Repeated data forcing and its time-resolved contribution")
    fig.savefig(output/"data_cascade.png", dpi=155)
    plt.close(fig)
    return analysis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = pool(args.folder)
    local_table(raw,args.output)
    operator_figure(raw,args.output)
    heatmap(raw,args.output)
    directions(args.folder,args.output)
    reach = data_figure(args.folder,args.output)
    (args.output/"reachability.json").write_text(json.dumps(reach, indent=2)+"\n")
