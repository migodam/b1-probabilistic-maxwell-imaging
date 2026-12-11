"""Render 4 GHz PCB evidence with matched scales and 600 dpi copies."""

from pathlib import Path
import csv
import os

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / ".artifacts" / HERE.name / "a_pcb"
os.environ["MPLCONFIGDIR"] = str(WORK / "mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

EVIDENCE = HERE / "evidence"
FIGURES = HERE / "figures"
METHOD = {"coupon": ("50 Ω coupon", "#A34D26", "s"),
          "workpoint": ("Empty working point", "#174E78", "o"),
          "characterized": ("Empty working point", "#174E78", "o")}
plt.rcParams.update({"font.size": 10., "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def read(stem):
    with (EVIDENCE / f"{stem}.csv").open(newline="") as source:
        return list(csv.DictReader(source))


def save(fig, stem):
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def legacy():
    data = read("a_legacy_conditions")
    cap_by_case = dict(zero=0, cap_020=20, cap_100=100)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), constrained_layout=True)
    fig.suptitle("Replayed 4 GHz legacy result · 2 active ports · 6³ inversion / 9³ truth")
    for metric, title, ax in zip(("median_rel_l2", "median_iou"), ("Relative L2 material error", "Material IoU"), axes, strict=True):
        for method in ("coupon", "characterized"):
            label, color, marker = METHOD[method]
            group = [(cap_by_case[r["case"]], float(r[metric])) for r in data if r["method"] == method]
            ax.plot(*np.array(sorted(group)).T, label=label, c=color, marker=marker)
        ax.set(xlabel="Cross-plane bypass capacitance (fF)", ylabel=title, xticks=[0,20,100])
        ax.grid(axis="y", alpha=.25)
    axes[-1].legend(frameon=False)
    save(fig, "a_legacy_replay")


def sweep():
    data = read("a_4p_conditions")
    metrics = (("median_rel_l2", "Material relative L2"), ("median_iou", "Material IoU"),
               ("median_h1_clean_normalized", "New station, relative wave RMS"),
               ("median_h2_clean_normalized", "New band, relative wave RMS"))
    motion_lines = {0.: "-", .10: "--", .25: ":"}
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, layout="constrained")
    for j, (noise, title) in enumerate(((1e-4, "Absolute receiver RMS = 0.0001"), (3e-4, "Absolute receiver RMS = 0.0003"))):
        for col, ((metric, ylabel), ax) in enumerate(zip(metrics, axes[j], strict=True)):
            for method in ("coupon", "workpoint"):
                label, color, marker = METHOD[method]
                for motion, pattern in motion_lines.items():
                    group = sorted((float(r["cap_ff"]), float(r[metric])) for r in data
                                   if float(r["receiver_rms_requested"]) == noise and
                                   float(r["motion_mm"]) == motion and r["method"] == method)
                    ax.plot(*np.asarray(group).T, label=label, c=color, marker=marker, ls=pattern, ms=3, lw=1.35)
            ax.set_xticks([0,20,40,60,100])
            ax.grid(alpha=.25, axis="y")
            if j == 0:
                ax.set_title(ylabel)
            if j == 1:
                ax.set_xlabel("Bypass capacitance (fF)")
            if col == 0:
                ax.set_ylabel(title)
    handles = [Line2D([0],[0], color=METHOD[m][1], marker=METHOD[m][2], label=METHOD[m][0]) for m in ("coupon","workpoint")]
    handles += [Line2D([0],[0], color="#424B53", ls=ls, label=f"{mm:.2f} mm translation") for mm, ls in motion_lines.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False)
    fig.suptitle("Four-port PCB simulation · 10³ inversion / 20³ independent-grid truth")
    save(fig, "a_4p_sweep")


def cold():
    data = read("a_4p_conditions")
    metrics = (("median_rel_l2", "Material relative L2"),
               ("median_iou", "Material IoU"),
               ("median_h1_clean_rms", "New station, absolute wave RMS"),
               ("median_h2_clean_rms", "New band, absolute wave RMS"))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), layout="constrained")
    for (metric, title), ax in zip(metrics, axes, strict=True):
        for method in ("coupon", "workpoint"):
            _, color, marker = METHOD[method]
            for noise, ls in ((1e-4, "-"), (3e-4, "--")):
                group = sorted((float(r["cap_ff"]), float(r[metric])) for r in data
                               if float(r["receiver_rms_requested"]) == noise and
                               float(r["motion_mm"]) == 0 and r["method"] == method)
                ax.plot(*np.array(group).T, color=color, marker=marker, ls=ls, ms=3)
        ax.set(title=title, xlabel="Bypass capacitance (fF)", xticks=[0,20,40,60,100])
        if "rms" in metric:
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0,0))
        ax.grid(axis="y", alpha=.24)
    axes[0].axhline(.65, color="#868686", lw=1, ls=":")
    axes[1].axhline(.45, color="#868686", lw=1, ls=":")
    handles = [Line2D([0],[0], color=METHOD[m][1], marker=METHOD[m][2], label=METHOD[m][0])
               for m in ("coupon", "workpoint")]
    handles += [Line2D([0],[0], color="#555", ls=ls, label=f"Receiver RMS {noise:.0e}")
                for noise, ls in ((1e-4,"-"),(3e-4,"--"))]
    handles += [Line2D([0],[0], color="#868686", ls=":", label="Absolute material thresholds")]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False)
    fig.suptitle("Cold 4 GHz fixture · material quality and new observations")
    save(fig, "a_4p_cold")


def slices():
    data = read("a_4p_objects")
    spec = 0
    match = [r for r in data if int(r["object_index"]) == spec+1 and r["cap_ff"] == "20"
             and float(r["receiver_rms_requested"]) == 1e-4]
    with np.load(WORK / "sealed.npz") as f:
        truth = f["truth"][spec]
    with np.load(WORK / "scored_predictions.npz") as f:
        maps = {(obs, method): x for obs, method, x in zip(f["identifier"], f["method"], f["x"], strict=True)}
    cases = [("20³ truth", truth, None)]
    for mm in (0., .25):
        for method in ("coupon","workpoint"):
            row = next(r for r in match if float(r["motion_mm"]) == mm and r["method"] == method)
            material = maps[row["observation_id"], method]
            caption = f"{METHOD[method][0]}\n{mm:.2f} mm · IoU {float(row['iou']):.2f}"
            cases.append((caption, material.repeat(2,0).repeat(2,1).repeat(2,2), row))
    fig, axes = plt.subplots(3, 5, figsize=(10, 6.3), layout="constrained")
    src = None
    for col, (title, volume, _) in enumerate(cases):
        for axis in range(3):
            ax = axes[axis,col]
            plane = np.take(volume, volume.shape[axis]//2, axis=axis).T
            ax.set_facecolor(plt.get_cmap("viridis")(0.))
            src = ax.pcolormesh(plane, vmin=0., vmax=4., cmap="viridis", shading="flat",
                                edgecolors="face", linewidth=.24, antialiased=False)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if axis == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(("YZ","XZ","XY")[axis])
    colorbar = fig.colorbar(src, ax=axes, label="Relative permittivity contrast", fraction=.03)
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    fig.suptitle("Oblique ellipsoid · three central sections · 20 fF · receiver RMS 0.0001")
    save(fig, "a_material_slices")


def drift():
    data = read("a_empty_drift_projection")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    levels = [(1e-4, "-"), (3e-4, "--")]
    for color, mm in zip(("#174E78", "#A34D26"), (.10, .25), strict=True):
        for noise, ls in levels:
            group = sorted([r for r in data if float(r["receiver_rms_requested"]) == noise and float(r["motion_mm"]) == mm],
                           key=lambda r: float(r["cap_ff"]))
            x = [float(r["cap_ff"]) for r in group]
            label = f"{mm:g} mm, RMS {noise:.0e}"
            axes[0].plot(x, [float(r["empty_drift_p_to_receiver_rms"]) for r in group], c=color, ls=ls, label=label, marker=".")
            axes[1].plot(x, [100*float(r["projection_fraction_squared"]) for r in group], c=color, ls=ls, label=label, marker=".")
    axes[0].set_ylabel("Empty drift / receiver RMS")
    axes[1].set_ylabel("Squared drift in material tangent (%)")
    for ax in axes:
        ax.set_xlabel("Bypass capacitance (fF)")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Mechanical drift of the empty fixture · cold linearized material tangent")
    save(fig, "a_empty_drift")


def measured():
    data = read("a_workpoint_conditions")
    measurements = read("a_workpoint_measurement")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    for noise, color in ((1e-4,"#174E78"),(3e-4,"#A34D26")):
        motion = (0., .10, .25)
        for field, style in (("q_monitor_admittance_error_at_measured_pose", "-"),
                             ("q_monitor_admittance_error_at_cold_pose","--")):
            levels = [[float(r[field]) for r in measurements if float(r["motion_mm"]) == mm and
                       float(r["receiver_rms_requested"]) == noise] for mm in motion]
            axes[0].plot(motion, np.median(levels, axis=1), color=color, ls=style, marker="o")
        group = sorted((r for r in data if float(r["receiver_rms_requested"]) == noise),
                       key=lambda r:float(r["motion_mm"]))
        for ax, prop in ((axes[1], "rel_l2"), (axes[2], "h1_clean_rms")):
            for label, style in (("", "-"), ("exact_workpoint_", "--")):
                ax.plot(motion, [float(r[f"median_{label}{prop}"]) for r in group],
                        color=color, ls=style, marker="o")
    axes[0].set_ylabel("Q-plane admittance RMS error")
    axes[1].set_ylabel("Material relative L2")
    axes[2].set_ylabel("New station, raw wave RMS")
    for ax in axes:
        ax.set(xlabel="Translation (mm)", xticks=[0., .10, .25])
        ax.grid(axis="y", alpha=.23)
    for ax in (axes[0], axes[2]):
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0,0))
    handles = [Line2D([0],[0], color=color, label=f"Receiver RMS {noise:.0e}")
               for noise, color in ((1e-4,"#174E78"),(3e-4,"#A34D26"))]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    axes[0].legend(handles=[Line2D([0],[0], color="#555", ls=ls, label=label)
                           for ls, label in (("-","Against measured pose"), ("--","Against cold reference"))],
                   frameon=False, loc="upper left", fontsize=8)
    axes[1].legend(handles=[Line2D([0],[0], color="#555", ls=ls, label=label)
                           for ls, label in (("-","Measured point"), ("--","Exact cold point"))],
                   frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("Noisy direct q-plane monitoring at 20 fF")
    save(fig, "a_workpoint_noise")


if __name__ == "__main__":
    legacy()
    if (EVIDENCE / "a_4p_conditions.csv").is_file():
        sweep()
        cold()
        slices()
    if (EVIDENCE / "a_empty_drift_projection.csv").is_file():
        drift()
    if (EVIDENCE / "a_workpoint_conditions.csv").is_file():
        measured()
