"""English vector and 600 dpi raster figures for the Regime III audit."""
import csv

from b_regime3_run import DESIGN, EVIDENCE, HERE, circuit, np, write_csv, y_to_s
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIGURES = HERE/"figures"
BLUE = "#1D6583"
RED = "#A64230"
GREEN = "#32766A"
GREY = "#606B72"
DARK = "#192B35"
FAINT = "#DCE4E7"
PORT_COLORS = {2: BLUE, 4: RED}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": DARK, "axes.labelcolor": DARK,
    "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#A0ACB3",
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 8, "axes.axisbelow": True, "xtick.color": GREY, "ytick.color": GREY,
    "grid.color": FAINT, "grid.linewidth": .55, "legend.frameon": False,
    "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load(name):
    with (EVIDENCE / f"b_{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def export(fig, name, title):
    fig.savefig(FIGURES/f"b_{name}.pdf", facecolor="white",
                metadata={"Title": title, "Subject": "Regime III distributed circuit-twin evidence"})
    fig.savefig(FIGURES/f"b_{name}.png", dpi=600, facecolor="white")
    plt.close(fig)


def tolerance_panel(ax, rows):
    caps = [-5, -2, 0, 2, 5]
    for n in (2, 4):
        for assumption, marker, ls in (("matched", "o", "--"), ("stale", "s", "-")):
            group = [r for r in rows if int(r["ports"]) == n and r["model_assumption"] == assumption]
            by_cap = [[float(r["q_delta_worst_pct"]) for r in group if float(r["cap_error_pct"]) == c] for c in caps]
            y = [max(values) for values in by_cap]
            if assumption == "stale":
                cap_only = [float(next(r["q_delta_worst_pct"] for r in group if float(r["cap_error_pct"]) == c and
                                       float(r["contact_a_ohm"]) == float(r["contact_b_ohm"]) == 0)) for c in caps]
                ax.fill_between(caps, cap_only, y, color=PORT_COLORS[n], alpha=.08, linewidth=0)
                ax.plot(caps, cap_only, color=PORT_COLORS[n], lw=.85, ls=":", alpha=.9)
            ax.plot(caps, y, color=PORT_COLORS[n], ls=ls, marker=marker, ms=3.4, lw=1.35)
    ax.axhline(5, color=GREY, lw=1, ls=(0,(3,3)))
    ax.set(yscale="log", xticks=caps, xlabel="Third-arm capacitor error (%)",
           ylabel="Worst bare $q$-plane error (%)", title="A   Component-tolerance envelope")
    ax.grid(axis="y", which="major")
    lines = [Line2D([0],[0], color=BLUE, label="2-port"),
             Line2D([0],[0], color=RED, label="4-port"),
             Line2D([0],[0], color=GREY, marker="s", label="Stale model"),
             Line2D([0],[0], color=GREY, marker="o", ls="--", label="Matched model"),
             Line2D([0],[0], color=GREY, ls=":", label="Capacitor only")]
    ax.legend(handles=lines, loc="upper center", bbox_to_anchor=(.5,-.24), ncol=3,
              handlelength=1.75, columnspacing=.7, fontsize=6.5)


def generalization_panel(ax, rows):
    designs = [item["id"] for item in DESIGN["new_circuits"]]
    names = ["Notch","Pass","Unequal"]*2
    for method, offset, color, marker, label in [
        ("continued_ab_band_gls", -.22, GREY, "x", "A/B band"),
        ("third_arm_local_gls", 0., GREEN, "^", "A/B/C local"),
        ("third_arm_band_gls", .22, BLUE, "o", "A/B/C band"),
    ]:
        resource = {r["dut"]:float(r["q_delta_worst_pct"]) for r in rows
                    if r["phase"]=="new_dut" and r["method"] == method}
        ax.scatter(np.arange(6)+offset, [resource[key] for key in designs], label=label, s=27, color=color,
                   marker=marker, zorder=4)
    ax.axhline(5, color=GREY, lw=1, ls=(0,(3,3)))
    ax.axvline(2.5, color=FAINT, lw=.8)
    ax.text(.25, .98, "2-port", transform=ax.transAxes, ha="center", va="top", color=GREY)
    ax.text(.75, .98, "4-port", transform=ax.transAxes, ha="center", va="top", color=GREY)
    ax.set(yscale="log", xticks=np.arange(6), xticklabels=names, xlim=(-.65,5.65),
           ylabel="Worst bare $q$-plane error (%)", title="B   Six independent load circuits")
    ax.set_ylim(ax.get_ylim()[0]*.68, ax.get_ylim()[1]*1.78)
    ax.grid(axis="y", which="major")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.21), ncol=3, handletextpad=.3, fontsize=6.5)


def history_panel(ax, rows):
    base = [r for r in rows if int(r["dwell"]) == 1]
    base.sort(key=lambda r: (int(r["ports"]), int(r["dut"]), float(r["frequency_ghz"])))
    for k, row in enumerate(base):
        n = int(row["ports"])
        old = float(row["nominal_point_99_cut"])
        new = float(row["revised_scan_95_cut"])
        actual, linear = (float(row[field])/old for field in ("exact_score", "linear_score"))
        ax.plot([linear, actual], [k,k], color=PORT_COLORS[n], lw=1.3)
        ax.scatter(actual, k, color=PORT_COLORS[n], marker="D" if int(row["enumerated_roots"]) > 1 else "o", s=19)
        ax.scatter(linear, k, s=30, facecolors="none", edgecolors=PORT_COLORS[n], lw=.8, zorder=6)
        ax.scatter(new/old, k, s=20, marker="|", color=GREY)
    ax.axvline(1, color=GREY, ls="--", lw=.9)
    ax.axhline(5.5, color=FAINT, lw=.8)
    ax.set(yticks=np.arange(len(base)),
           yticklabels=[f"{r['ports']}p D{r['dut']}  {float(r['frequency_ghz']):.3f}" for r in base],
           xlabel="Best C score / original cutoff", title="C   All original 1× rejections",
           xlim=(.94, max(float(r["revised_scan_95_cut"])/float(r["nominal_point_99_cut"]) for r in base)+.03))
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=7.5, pad=2)
    ax.grid(axis="x", which="major")
    lines = [Line2D([0],[0], marker="o", color=BLUE, ls="", label="Exact"),
             Line2D([0],[0], marker="o", markerfacecolor="none", markeredgecolor=BLUE,
                    color=BLUE, ls="", label="First order"),
             Line2D([0],[0], marker="|", color=GREY, ls="", label="Revised cutoff")]
    ax.legend(handles=lines, loc="upper center", bbox_to_anchor=(.5,-.19),
              ncol=3, handletextpad=.1, columnspacing=.7, fontsize=6.5)


def alarm_panel(ax, calibration, validation):
    groups = ["independent_noise_null_parent", "independent_load_nominal", "paired_cap_only_2pct",
              "paired_cap_only_5pct", "paired_contact_only", "paired_alternative_C_plus_10pct"]
    labels = ["Gaussian null", "Fresh noise", "New loads", "Capacitor ±2%", "Capacitor ±5%", "Contacts only", "Capacitor +10%"]
    points = [(np.mean([float(r["validation_flag_rate"]) for r in calibration if r["rule"]==k]), "")
              for k in ("historic_pointwise_99", "revised_bonferroni_scan_95")]
    series = [points]
    for group in groups:
        subset = [r for r in validation if r["group"] == group]
        bands = sum(int(r["band_count"]) for r in subset)
        counts = [sum(int(r[f"{threshold}_flagged_sweeps"]) for r in subset) for threshold in ("old", "revised")]
        series.append([(count/bands, f"{count}/{bands}") for count in counts])
    x = np.arange(len(labels))
    for k, (color, h, label) in enumerate(((GREY, -.18, "Original"), (GREEN, .18, "Revised"))):
        bars = ax.barh(x+h, [100*row[k][0] for row in series], .3, color=color, label=label)
        if k == 1:
            for bar, item in zip(bars, series, strict=True):
                suffix = item[k][1] or f"{100*item[k][0]:.1f}%"
                offset = -2 if bar.get_width()>88 else 1.8
                ax.text(bar.get_width()+offset, bar.get_y()+bar.get_height()/2, suffix,
                        color="white" if offset < 0 else DARK, ha="right" if offset<0 else "left",
                        va="center", fontsize=6.5)
    ax.set(yticks=x, yticklabels=labels, xlim=(0,104), xlabel="Sweeps with at least one flag (%)",
           title="D   Sweep alarms and mismatch")
    ax.axvline(5, color=GREY, lw=.8, ls="--")
    ax.grid(axis="x")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.19), ncol=2,
              handlelength=.9, columnspacing=.8, fontsize=6.6)


def summary():
    fig = plt.figure(figsize=(8.3, 7.2), layout=None)
    grid = fig.add_gridspec(2,2, left=.120,right=.978,top=.872,bottom=.163,wspace=.40,hspace=.68,
                           height_ratios=[1.,1.12])
    fig.text(.119,.956,"When the Regime III third-arm calibration works",
             fontsize=13, fontweight="bold")
    fig.text(.119,.918,"Distributed 0.5–4.0 GHz circuit twin · 141 bins per sweep · 0.5 pF third arm · 1× dwell",
             fontsize=8.4, color=GREY)
    tolerance_panel(fig.add_subplot(grid[0,0]), load("tolerance_paired"))
    generalization_panel(fig.add_subplot(grid[0,1]), load("independent_objects"))
    history_panel(fig.add_subplot(grid[1,0]), load("historical_rejection_forensics"))
    alarm_panel(fig.add_subplot(grid[1,1]), load("alarm_calibration"), load("alarm_nonlinear_validation"))
    fig.text(.119,.038,"A–B  Dashed guide at 5% error. A  Envelope spans signed contacts. C  D identifies the DUT; frequencies are in GHz.\n"
             "D  Gaussian simulation averages both port counts. Other bars count sampled nonlinear sweeps; alternatives reuse parent loads.",
             fontsize=7, color=GREY, linespacing=1.65)
    export(fig,"regime3_audit","Regime III calibration audit")


def load_responses():
    fig = plt.figure(figsize=(8.3,5.5))
    axes = fig.subplots(2,3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.10,right=.98,top=.81,bottom=.15,wspace=.25,hspace=.38)
    fig.text(.1,.935,"Frozen positive-real load circuits span sharp and asymmetric responses",
             fontsize=13, fontweight="bold")
    fig.text(.1,.883,"Bare q-plane transmission on a dense analytical grid; recovery only used the 25 MHz acquisition grid",
             fontsize=8.3, color=GREY)
    frequencies = np.linspace(.5e9,4e9,3501)
    features = []
    for i, (ax, item) in enumerate(zip(axes.ravel(), DESIGN["new_circuits"], strict=True)):
        n = item["ports"]
        background = y_to_s(circuit(item, False, frequencies))
        target_y = circuit(item, True, frequencies)
        target = y_to_s(target_y)
        for pair in ((0, 1),) if n==2 else ((0, 1),(2, 3)):
            a,b = pair
            bg = 20*np.log10(np.maximum(np.abs(background[:,a,b]), 1e-10))
            response = 20*np.log10(np.maximum(np.abs(target[:,a,b]), 1e-10))
            color = BLUE if a==0 else RED
            ax.plot(frequencies/1e9, bg, color=color, alpha=.55, lw=.85, ls="--")
            ax.plot(frequencies/1e9, response, color=color, lw=1.35)
            minimum = int(response.argmin())
            maximum = int(response.argmax())
            maximum_loss = int((bg-response).argmax())
            features.append(dict(circuit=item["id"], ports=n, pair=f"S{a+1}{b+1}", type=item["type"],
                                 target_min_db=float(response[minimum]), target_min_ghz=frequencies[minimum]/1e9,
                                 target_max_db=float(response[maximum]), target_max_ghz=frequencies[maximum]/1e9,
                                 maximum_target_attenuation_vs_bg_db=float((bg-response)[maximum_loss]),
                                 maximum_target_attenuation_ghz=frequencies[maximum_loss]/1e9,
                                 fullband_target_dynamic_range_db=float(response[maximum]-response[minimum]),
                                 minimum_eigenvalue_real_y=float(np.linalg.eigvalsh(target_y.real).min())))
        name = {"notch":"Notch","pass":"Passband","unequal":"Unequal ports"}[item["id"].split("_")[-1]]
        ax.set(title=f"{n}-port  ·  {name}", xlim=(.5,4), xticks=(.5,1,2,3,4))
        ax.grid(axis="both")
        if i>=3:
            ax.set_xlabel("Frequency (GHz)")
        if i%3 == 0:
            ax.set_ylabel("Transmission (dB)")
    fig.legend(handles=[Line2D([0],[0],color=BLUE,label="$S_{12}$"),
                        Line2D([0],[0],color=RED,label="$S_{34}$"),
                        Line2D([0],[0],color=GREY,label="Target"),
                        Line2D([0],[0],color=GREY,ls="--",label="Background")],
               loc="lower center", bbox_to_anchor=(.5,.025), ncol=4)
    export(fig,"regime3_new_loads","Six frozen positive-real broadband load circuits")
    write_csv(EVIDENCE/"b_new_circuit_features.csv", features)


if __name__=="__main__":
    FIGURES.mkdir(exist_ok=True)
    load_responses()
    summary()
