"""Verify retained arrays and render the current Gate-0 summary from receipts."""
import csv
from collections import Counter, defaultdict
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit import HERE, MATERIALS, SIZES, WIDTHS, write_json

RESULT = HERE/"results"
PRIMARY = ("tm_disk", "tm_pulse9", "te_disk", "te_square")


def json_read(path):
    with path.open() as file:
        return json.load(file)


def verify_spectrum(path, row):
    vectors = np.load(path.with_suffix(".npz"))
    if any(vectors[key].shape != (row["dimension"],) for key in vectors.files):
        raise ValueError(f"Incomplete spectrum {path}")
    if any(not np.all(np.isfinite(vectors[key])) or not np.all(np.diff(vectors[key]) >= 0)
           for key in vectors.files):
        raise ValueError(f"Unsorted/nonfinite spectrum {path}")
    if not np.isclose(vectors["U_singular_values"][-1],row["U_smax"],rtol=0,atol=5e-16):
        raise ValueError(f"Misspecified norm {path}")


def bounded_crosscheck():
    checks = []
    for meta in sorted((HERE/"bounded").glob("*.json")):
        exact = RESULT/f"{meta.stem}__spectrum.npz"
        if not exact.is_file():
            continue
        approx = json_read(meta)
        cond2 = json_read(exact.with_suffix(".json"))["A_cond2"]
        with np.load(exact) as direct, np.load(meta.with_suffix(".npz")) as estimated:
            h = float(np.max(abs(direct["H_eigenvalues"] - estimated["H_eigenvalues_model"])))
            u = float(np.max(abs(direct["U_sigma_squared_minus_1"] -
                                 estimated["U_sigma_squared_minus_1_model"])))
        hb = approx["all_H_eigenvalue_abs_error_bound"]
        ub = approx["all_U_singular_value_squared_abs_error_bound"]
        checks.append(dict(stem=meta.stem, H_max_abs_difference=h, H_model_operator_bound=hb,
                           U_squared_max_abs_difference=u, U_squared_bound=ub,
                           H_delta_within_model_bound=bool(h <= hb),
                           U_squared_delta_within_bound=bool(u <= ub),
                           exact_A_cond2=cond2,
                           bounded_A_cond2_ritz_estimate=approx["A_cond2_using_ritz_numerator_interval"]))
    write_json(HERE/"bounded_crosscheck.json",checks)
    return checks


def collect():
    spectra = []
    for path in sorted(RESULT.glob("*__spectrum.json")):
        row = json_read(path)
        verify_spectrum(path, row)
        row["H0_eigen_min"] = 1+row["U_smin"]**2
        row["H0_eigen_max"] = 1+row["U_smax"]**2
        row["H0_cond2"] = row["H0_eigen_max"]/row["H0_eigen_min"]
        spectra.append(row)
    bounded = []
    for path in sorted((HERE/"bounded").glob("*.json")):
        row = json_read(path)
        if row["n"] >= 96:
            bounded.append(row)
    forward = defaultdict(list)
    for path in sorted(RESULT.glob("*__forward.json")):
        rows = json_read(path)
        stem = path.name.removesuffix("__forward.json")
        parts = stem.split("__")
        for key,value in rows.items():
            ref = np.load(RESULT/f"{stem}__ref_{key}.npz")
            if not np.all(np.isfinite(ref["current"])):
                raise ValueError(f"Nonfinite forward reference for {stem}, χ index {key}")
            out = dict(stem=stem, n=int(parts[1][1:]), width=float(parts[2][1:]),
                       gamma=float(parts[3][5:]), **value)
            curve = RESULT/f"{stem}__curves_{key}.npz"
            if curve.exists():
                with np.load(curve) as contents:
                    for label in ("KM", "Anderson"):
                        tail = contents[label][-1]
                        out[label]["final_error"] = dict(current=float(tail[3]), port=float(tail[4]),
                                                         original_residual=float(tail[5]))
            forward[parts[0]].append(out)
    return spectra, bounded, forward


def plots():
    widths = (1, 2.5, 8)
    fig, axes = plt.subplots(2,len(widths),figsize=(10,5.4),layout="constrained")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    for col,width in enumerate(widths):
        for row,(key,label) in enumerate(((0,"1"),(2,"16"))):
            ax = axes[row,col]
            for variant,color in (("tm_disk","#005ab5"),("tm_pulse9","#dc3220")):
                path = RESULT/f"{variant}__n032__L{width:g}__gamma1__curves_{key}.npz"
                if not path.is_file():
                    continue
                with np.load(path) as curves:
                    for method,linestyle in (("KM","-"),("Anderson","--")):
                        arr = curves[method]
                        ax.semilogy(arr[:,0],arr[:,3],linestyle,color=color,
                                    linewidth=1.4,label=f"{variant} {method}")
            ax.set_title(f"L/λ={width:g}, χ={label}")
            ax.set_xlabel("Fixed-point steps")
            if col == 0:
                ax.set_ylabel("Relative current error")
            ax.grid(color="#e5e7eb",linewidth=.65)
            ax.set_ylim(bottom=3e-9)
    handles,labels = axes[0,0].get_legend_handles_labels()
    if handles:
        fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(HERE/"forward_curves.png",dpi=170)
    plt.close(fig)

    for width in (2.5,8):
        spectrum_plot(width)


def spectrum_plot(width):
    fig,axes = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    colors = ("#005ab5","#23897b","#dd6b20","#6e40aa","#dc3220")
    for color,var in zip(colors,(*PRIMARY,"tm_point_offdiag")):
        path = RESULT/f"{var}__n032__L{width:g}__gamma1__spectrum.npz"
        if not path.is_file():
            continue
        with np.load(path) as contents:
            h = contents["H_eigenvalues"]
            u = contents["U_singular_values"]
            axes[0].plot((np.arange(len(h))+.5)/len(h),h,color=color,label=var)
            axes[1].plot((np.arange(len(u))+.5)/len(u),u,color=color,label=var)
    axes[0].set_yscale("symlog",linthresh=1e-12)
    axes[0].set_ylabel("Hermitian imaginary eigenvalue")
    axes[1].set_ylabel("Cayley singular value")
    axes[1].axhline(1,color="#71717a",linestyle=":",linewidth=.8)
    fig.suptitle(f"Finite-ROI spectrum at N=32 and L/λ={width:g}",fontsize=11)
    for ax in axes:
        ax.set_xlabel("Fractional spectrum rank")
        ax.grid(color="#e5e7eb",linewidth=.65)
    axes[1].legend(loc="lower right",frameon=False,fontsize=8)
    width_label = f"{width:g}".replace(".","p")
    fig.savefig(HERE/f"spectra_n32_l{width_label}.png",dpi=170)
    plt.close(fig)


def main():
    spectra,bounded,forward = collect()
    summary = {"exact_spectrum_by_variant":{}, "forward_by_variant":{}}
    keys = ["variant","n","width","dimension","gamma","H_min","H_max","H_negative_above_tol",
            "U_smin","U_smax","U_norm_minus1_stable","A_smin","A_smax","A_cond2",
            "H0_eigen_min","H0_eigen_max","H0_cond2",
            "wall_s","cpu_s","peak_rss_bytes"]
    with (HERE/"EXACT_SPECTRA.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=keys,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(spectra)
    for variant in dict.fromkeys(row["variant"] for row in spectra):
        rows = [row for row in spectra if row["variant"] == variant]
        summary["exact_spectrum_by_variant"][variant] = dict(
            counts=len(rows), n_counts=dict(Counter(row["n"] for row in rows)),
            H_min_range=[min(row["H_min"] for row in rows),max(row["H_min"] for row in rows)],
            U_smin_range=[min(row["U_smin"] for row in rows),max(row["U_smin"] for row in rows)],
            U_norm_minus1_min=min(row["U_norm_minus1_stable"] for row in rows),
            U_norm_minus1_max=max(row["U_norm_minus1_stable"] for row in rows),
            max_A_cond2=max(row["A_cond2"] for row in rows),
            max_H0_cond2=max(row["H0_cond2"] for row in rows),
            max_spectrum_wall_s=max(row["wall_s"] for row in rows),
            sum_spectrum_cpu_s=sum(row["cpu_s"] for row in rows),
            max_peak_rss_bytes=max(row["peak_rss_bytes"] for row in rows))
    summary["bounded_spectrum_rows_by_variant"] = dict(Counter(row["variant"] for row in bounded))
    for row in bounded:
        stem = f"{row['variant']}__n{row['n']:03d}__L{row['width']:g}__gamma{row['gamma']:g}"
        with np.load(HERE/"bounded"/f"{stem}.npz") as arrays:
            delta = arrays["U_sigma_squared_minus_1_model"]
            error = row["all_U_singular_value_squared_abs_error_bound"]
            row["H0_cond2_interval"] = [
                float(max(1.,(2+delta[-1]-error)/(2+delta[0]+error))),
                float((2+delta[-1]+error)/max(1.,2+delta[0]-error))]
    write_json(HERE/"BOUNDED_CONDITION.json", bounded)
    checks = bounded_crosscheck()
    summary["bounded_overlap_checks"] = dict(
        total=len(checks), all_within_H_model_bound=sum(r["H_delta_within_model_bound"] for r in checks),
        all_within_U_bound=sum(r["U_squared_delta_within_bound"] for r in checks))
    summary["bounded_U_sigma_squared_error_max"] = max(
        (row["all_U_singular_value_squared_abs_error_bound"] for row in bounded),default=None)
    summary["forward_primary_low_gamma1"] = {}
    for variant, rows in forward.items():
        if variant.startswith("tm"):
            low = [r for r in rows if r["n"] <= 64 and r["gamma"] == 1]
            methods = ("KM","Anderson")
            summary["forward_primary_low_gamma1"][variant] = dict(
                cases=len(low), stop={m:dict(Counter(r[m]["reason"] for r in low if m in r))
                                     for m in methods},
                lower_final_residual_Anderson=sum(
                    r["Anderson"]["final_error"]["original_residual"]
                     < r["KM"]["final_error"]["original_residual"] for r in low
                    if all(m in r for m in methods)))
        metrics = ("relative_current_decode","relative_port_decode","relative_scattering_law",
                   "shifted_backward_defect")
        stop = {method:dict(Counter(row[method]["reason"] for row in rows if method in row))
                for method in ("KM","Anderson")}
        wins = Counter()
        for row in rows:
            if "KM" in row and "Anderson" in row:
                wins["Anderson_lower_terminal_original_residual"] += int(
                    row["Anderson"]["final_error"]["original_residual"]
                    < row["KM"]["final_error"]["original_residual"])
                wins["compared"] += 1
        summary["forward_by_variant"][variant] = dict(
            counts=len(rows), n_counts=dict(Counter(row["n"] for row in rows)),
            max_by_decode_metric={key:max(row["check"][key] for row in rows) for key in metrics},
            above_1e_13_counts={key:sum(row["check"][key]>=1e-13 for row in rows) for key in metrics},
            stop_reasons=stop, terminal_comparison=dict(wins))
    full = {(r["variant"],r["n"],r["width"]) for r in spectra if r["gamma"] == 1.}
    summary["exact_main_spectrum_missing"] = [
        [var,n,width] for var in PRIMARY for n in SIZES for width in WIDTHS
        if (var,n,width) not in full]
    by_bounds = {(r["variant"],r["n"],r["width"]) for r in bounded if r["gamma"] == 1.}
    summary["no_exact_or_bounded_spectrum"] = [item for item in summary["exact_main_spectrum_missing"]
                                               if tuple(item) not in by_bounds]
    write_json(HERE/"SUMMARY.json",summary)
    plots()
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
