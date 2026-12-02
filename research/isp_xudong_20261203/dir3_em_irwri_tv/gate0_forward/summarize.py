"""Summarize raw run receipts and independently remeasure each saved port error."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
CASES = {"shell25": "2.5λ shell", "shell25_lossy": "2.5λ fixed loss", "austria7": "Austria εr=7",
         "host_shell": "Host shell", "fresnel01": "Fresnel '01", "fresnel01_twin": "Fresnel '01 twin",
         "fresnel05": "Fresnel '05 8 GHz", "fresnel05_int": "Fresnel '05 Int 8 GHz",
         "fresnel05_low": "Fresnel '05 Twin 2 GHz",
         "fresnel05_twin_4": "Fresnel '05 Twin 4 GHz",
         "fresnel05_int_2": "Fresnel '05 Int 2 GHz",
         "fresnel05_int_4": "Fresnel '05 Int 4 GHz",
         "fresnel05_int_6": "Fresnel '05 Int 6 GHz",
         "fresnel05_ext_8": "Fresnel '05 Ext 8 GHz",
         "part2_4lambda": "Part 2 4λ"}
STAGES = ["setup", "assembly", "factor", "solve", "project_and_residual"]
FOLDS = ("train_mask", "source_only", "receiver_only", "double", "joint_physical")
SUFFIX = "__r1__pml0.8__square__order9__pivot0.01"


def projection(y, reference, keep):
    """Project each fixed fold onto its frozen VIE complex reference field."""
    a, b = y[keep], reference[keep]
    sqm = np.vdot(b, b).real
    scale = np.vdot(b, a) / sqm
    return dict(relative=float(np.linalg.norm(a-b)/np.sqrt(sqm)),
                global_complex_scale=[float(scale.real), float(scale.imag)],
                relative_scalar_error=float(abs(scale-1)),
                relative_orthogonal_error=float(np.linalg.norm(a-scale*b)/np.sqrt(sqm)),
                points=int(keep.sum()))


def timing(row, name):
    return sum(row.get(stage, {}).get(name, 0.) for stage in STAGES)


def entry(path):
    if not path.is_file():
        return None
    row = json.loads(path.read_text())
    if row["status"] != "COMPLETE":
        return row
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as saved:
        y, v, keep = (saved[key] for key in ("y_pde", "y_vie", "y_mask"))
        categories = {"all": keep}
        categories.update({name: saved[name] for name in FOLDS if name in saved})
        result = {name: projection(y, v, mask) for name, mask in categories.items()}
        np.testing.assert_allclose(result["all"]["relative"], row["relative_all"], rtol=1e-12, atol=1e-14)
    return dict(file=path.name, relative_all=row["relative_all"], projection=result,
                max_fold=max(d["relative"] for k,d in result.items() if k != "all"),
                same_state_coupling_relative=row.get("same_enlarged_state_huygens_vs_direct"),
                point_readout_relative=row.get("manufactured_point_readout_relative"),
                setup=row["setup"], phase_avg_deg=row["phase_avg_deg"],
                reference_same_mac=row["reference_same_mac"],
                pde_shape=row["pde_shape"], algebraic_residual=row["solver_residual"],
                pipeline_cpu=timing(row,"cpu_s"), pipeline_wall=timing(row,"wall_s"),
                cal=row.get("air_calibration"), folds=row["folds"])


def run():
    data = {}
    variants = {
        "compact_native": "__huygens" + SUFFIX + "__fullfold",
        "direct_native": "__direct" + SUFFIX + "__fullfold",
        "compact_air": "__huygens" + SUFFIX + "__selected_air__fullfold",
        "direct_air_dispersion": "__direct" + SUFFIX + "__selected_air__dispersion_fit__fullfold",
    }
    for case in CASES:
        rows = {}
        for name, suffix in variants.items():
            value = entry(HERE/"raw"/(case + suffix + ".json"))
            if value is not None:
                rows[name] = value
        data[case] = rows
    out = HERE / "summary.json"
    out.write_text(json.dumps(data, indent=2) + "\n")
    with (HERE / "summary.csv").open("w",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("case", "variant", "port_relative", "max_fold_relative", "core_cpu_s",
                         "core_wall_s", "original_vie_cpu_s", "nodes", "pde_solve_relative",
                         "same_direct_state_readout_relative", "point_readout_relative", "raw_receipt"))
        for case, variants in data.items():
            for label, d in variants.items():
                if "projection" in d:
                    writer.writerow([case, label, d["relative_all"], d["max_fold"],
                                     d["pipeline_cpu"], d["pipeline_wall"], d["reference_same_mac"]["cpu_s"],
                                     int(np.prod(d["pde_shape"])), d["algebraic_residual"],
                                     d["same_state_coupling_relative"], d["point_readout_relative"], d["file"]])
    labels = ("shell25", "austria7", "host_shell", "fresnel01", "fresnel05", "part2_4lambda")
    fig, (ax, ax_time) = plt.subplots(1, 2, figsize=(13.5,5.1), layout="constrained")
    x = np.arange(len(labels))
    kind = ("compact_native", "direct_native", "compact_air")
    names = ("Compact, native", "Enlarged ring, native", "Compact, air-calibrated")
    colors = ("#b9483b", "#6b7280", "#167d71")
    for j, (key, name, color) in enumerate(zip(kind, names, colors, strict=True)):
        for panel, metric, scale in ((ax,"relative_all",100.), (ax_time,"pipeline_cpu",1.)):
            vals = [data[c].get(key, {}).get(metric, np.nan)*scale for c in labels]
            panel.bar(x + (j-1)*.23, vals, width=.21, label=name, color=color)
    for panel in (ax, ax_time):
        panel.set_yscale("log")
        panel.set_xticks(x, [CASES[c] for c in labels], rotation=26, ha="right")
        panel.spines[["right","top"]].set_visible(False)
        panel.grid(axis="y", alpha=.23)
        panel.set_axisbelow(True)
    ax.axhline(1, color="#222222", linewidth=1, linestyle="--", label="1% Gate 0")
    ax.axhline(.5, color="#222222", alpha=.55, linewidth=1, linestyle=":")
    ax.set_ylabel("Relative complex-port error vs original VIE (%)")
    ax_time.set_ylabel("CPU seconds (setup + solve + audit)")
    handles, legend = ax.get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncol=4, fontsize=9, frameon=False)
    fig.savefig(HERE/"forward_audit.png", dpi=180)
    fig.savefig(HERE/"forward_audit.pdf")
    plt.close(fig)


if __name__ == "__main__":
    run()
