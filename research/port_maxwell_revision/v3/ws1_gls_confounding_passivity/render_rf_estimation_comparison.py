"""Render the paired calibration and held-frequency results at IEEE width."""
from collections import defaultdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fit_physical_rf import gamma_from_y, physical_terminal_waves
from ws1_common import P04_DIR, SOLVERS, WS1_DIR, make_coarse, read_npz, w2

FIGURES = WS1_DIR.parent / "figures"
STEM = "rf_estimation_comparison"
HEIGHT = 4.77
WIDTH = 7.16
DBIM = "#0B5CAD"
FFT = "#078C79"
INK = "#172635"
SLATE = "#4B6070"
GRID = "#DCE6EC"
BRICK = "#B84A35"
WARM = "#FCF4EC"
BLUE_WASH = "#EDF5FF"

METHODS = (
    ("Fixed GLS", "F2_fixed_gls"),
    ("GLS + covariance", "F2_fixed_gls_covprop"),
    ("GLS + Fisher", "F2_gls_fisher"),
    ("GLS + free updates", "F2_gls_free"),
    ("Immediate joint", "F2_immediate_joint"),
    ("7-state plug-in", "F1_7state"),
    ("Known instrument", "Oracle"),
)
METRICS = (
    ("material_l2_relative", r"Material Rel-$L_2$", 1.0),
    ("holdout_raw_increment_relative_clean", "425 MHz error (%)", 100.0),
)


def json_rows(path):
    return json.loads(path.read_text())["rows"]


def collect():
    new = defaultdict(list)
    for row in json_rows(WS1_DIR/"independent_phantoms_results.json"):
        new[row["method"], row["solver"]].append(row)
    if any(len(new[key, solver]) != 6 for _, key in METHODS for solver in (SOLVERS[0], SOLVERS[2])):
        raise ValueError("Expected six observations for each comparison.")
    return new


def same_material_responses():
    case = "nl05_double_small"
    old = read_npz(P04_DIR/f"reconstructions/{case}__F2__S1__native.npz")
    fitted = read_npz(WS1_DIR/f"physical_rf_online/{case}.npz")
    material_delta = old["holdout_predicted_port_delta_u"]
    model = make_coarse(425e6)
    yb = w2.inverse_matrix(model.Z_b)
    terminations = yb + np.stack((np.zeros_like(material_delta), material_delta))
    r_waves = physical_terminal_waves(fitted["S_upstream"], gamma_from_y(terminations))[0]
    archive = json.loads((WS1_DIR/"physical_rf_model_results.json").read_text())["rows"]
    source = next(row for row in archive if row["scenario_id"] == case)
    baseline = source["previous_endpoints"]["F2_immediate_joint"]
    w_true = old["holdout_clean_raw"][0]
    w_true_prediction = old["holdout_common_physics_raw_target"]
    wave_pair = (
        (old["holdout_predicted_raw_background"][0], old["holdout_predicted_raw_target"]),
        (w_true, w_true_prediction),
        tuple(r_waves),
    )
    denomin = np.linalg.norm(old["holdout_clean_raw"][-1]-w_true)
    errors = []
    top = []
    delta_reference = old["holdout_clean_raw"][-1]-w_true
    for off, target in wave_pair:
        errors.append(float(100*np.linalg.norm(target-off-delta_reference)/denomin))
        top.append((float(np.linalg.norm(off, 2)), float(np.linalg.norm(target, 2))))
    saved = [100*baseline[k] for k in ("prior_holdout_err", "known_instrument_same_material_holdout_err",
                                       "positive_resistance_same_material_holdout_err")]
    np.testing.assert_allclose(errors, saved, rtol=2e-10)
    return top, errors


def place(fig, inch_x, inch_y, content, **kwargs):
    return fig.text(inch_x/WIDTH, inch_y/HEIGHT, content, **kwargs)


def position(fig, x, y, w, h):
    return fig.add_axes([x/WIDTH, y/HEIGHT, w/WIDTH, h/HEIGHT])


def line_points(axis, rows, field, scale, color, center):
    values = np.asarray([row[field]*scale for row in rows])
    losses = [row["material_id"] == "ind02_lossy_coreshell" for row in rows]
    axis.hlines(center, values.min(), values.max(), color=color, lw=.7, alpha=.32, zorder=1)
    for value, has_loss, offset in zip(values, losses, np.linspace(-.099, .099, len(rows)), strict=True):
        axis.scatter(value, center+offset, s=12, marker="o", facecolor="white" if has_loss else color,
                     edgecolor=color, lw=.65, alpha=.62, zorder=3)
    axis.plot(values.mean(), center, marker="|", ms=8, mew=1.45, color=color, zorder=4)


def top_panels(fig, rows):
    chart_y, chart_h = 2.34, 1.77
    schemes = (
        (1.62, 2.50, (.171, .515), (.20, .30, .40, .50)),
        (4.45, 2.53, (7., 52.), (10, 20, 30, 40, 50)),
    )
    place(fig, 1.62, 4.57, "(a) Two independent geometries", weight="bold", fontsize=9.4)
    place(fig, 1.62, 4.43, "Three noise realizations per geometry", fontsize=7.5, color=SLATE)
    for i, (x, width, ranges, ticks) in enumerate(schemes):
        axis = position(fig, x, chart_y, width, chart_h)
        field, title, scale = METRICS[i]
        place(fig, x+width/2, 4.22, title, ha="center", fontsize=7.7)
        axis.set(xlim=ranges, ylim=(6.55, -.52), xticks=ticks, yticks=[])
        if i == 0:
            axis.set_xticklabels([f"{tick:.2f}" for tick in ticks])
        axis.spines["left"].set_visible(False)
        axis.axhspan(-.48, .48, color=BLUE_WASH, zorder=0)
        axis.xaxis.grid(ls=(0, (2.4, 2.4)), lw=.55, color=GRID)
        for line in (.5, 2.5, 4.5, 5.5):
            axis.axhline(line, color=GRID, lw=.46, zorder=0)
        for j, (label, method) in enumerate(METHODS):
            line_points(axis, rows[method, SOLVERS[0]], field, scale, DBIM, j-.18)
            line_points(axis, rows[method, SOLVERS[2]], field, scale, FFT, j+.18)
            if i == 0:
                y = chart_y+((6.55-j)/7.07)*chart_h
                place(fig, x-.12, y, label, ha="right", va="center", fontsize=7.75,
                      weight="bold" if j == 0 else "normal", color=DBIM if j == 0 else INK)


def passivity_panel(fig, norms, errors):
    place(fig,1.62,1.79,"(b) Same material, different 425 MHz RF predictions",
          weight="bold",fontsize=9.4)
    left = position(fig,1.62,.49,2.50,1.03)
    right = position(fig,4.45,.49,2.53,1.03)
    for axis in (left,right):
        axis.set(ylim=(2.53,-.51),yticks=[])
        axis.spines["left"].set_visible(False)
        axis.xaxis.grid(ls=(0,(2.4,2.4)),lw=.55,color=GRID)
        axis.set_xscale("log")
        axis.minorticks_off()
    left.set(xlim=(.16,11.2),xticks=(.2,.5,1,2,5,10),
             xticklabels=("0.2","0.5","1","2","5","10"))
    right.set(xlim=(45,3450),xticks=(50,100,300,1000,3000),
              xticklabels=("50","100","300","1000","3000"))
    left.axvspan(1,11.2,color=WARM,zorder=0)
    left.axvline(1,color=BRICK,lw=.8,ls=(0,(3,2)))
    place(fig,2.87,1.535,r"Wave $\sigma_{\max}$",ha="center",fontsize=7.8)
    place(fig,5.70,1.535,"Error (%)",ha="center",fontsize=7.8)
    for j,(name,pair,err,col) in enumerate(zip(
        ("Immediate joint","Known instrument","Resistive RF model"),
        norms,errors,(BRICK,"#475667",DBIM),
    )):
        y = .49+((2.53-j)/3.04)*1.03
        place(fig,1.50,y,name,ha="right",va="center",fontsize=7.75,weight="bold" if j == 0 else "normal")
        left.scatter(pair[0],j-.13,marker="o",s=21,facecolor=col,edgecolor="white",lw=.5,zorder=4)
        left.scatter(pair[1],j+.13,marker="D",s=23,facecolor="white",edgecolor=col,lw=.95,zorder=4)
        right.hlines(j,45,err,color=col,lw=1.35,alpha=.42,zorder=2)
        right.scatter(err,j,marker="o",s=23,facecolor=col,edgecolor="white",lw=.5,zorder=3)
        align = "right" if j == 0 else "left"
        right.annotate(f"{err:,.1f}",(err,j),xytext=((-6 if j == 0 else 6),7 if j == 0 else 0),
                       textcoords="offset points",ha=align,va="center",fontsize=7.5,color=col)
    left.annotate(f"{norms[0][1]:.3f}",(norms[0][1],.13),xytext=(7,0),
                  textcoords="offset points",va="center",fontsize=7.5,color=BRICK)
    left.annotate(f"{norms[0][0]:.2f}",(norms[0][0],-.13),xytext=(-6,1),
                  textcoords="offset points",ha="right",va="center",fontsize=7.5,color=BRICK)
    place(fig,2.00,.146,"● OFF   ◇ Target",color=SLATE,fontsize=7.5)
    place(fig,4.46,.146,"Normalized by the true target-minus-OFF wave",color=SLATE,fontsize=7.5)


def render():
    new = collect()
    norms,errors = same_material_responses()
    FIGURES.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".plot_cache_",dir=WS1_DIR) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib as mpl
        mpl.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.text import Text
        mpl.rcParams.update({
            "font.family":"DejaVu Sans","font.size":8,"mathtext.fontset":"stix",
            "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
            "axes.edgecolor":SLATE,"axes.linewidth":.68,"axes.axisbelow":True,"text.color":INK,
            "xtick.color":SLATE,"xtick.labelsize":7.5,"xtick.major.size":2.8,
            "xtick.major.width":.64,"xtick.major.pad":3,"savefig.dpi":600,
        })
        fig = plt.figure(figsize=(WIDTH,HEIGHT))
        top_panels(fig,new)
        handles = [
            Line2D([],[],color=DBIM,lw=1.7,label="DBIM–GN"),
            Line2D([],[],color=FFT,lw=1.7,label="FFT-TSOM"),
            Line2D([],[],color=INK,lw=0,marker="|",ms=8,mew=1.4,label="Mean"),
            Line2D([],[],color=SLATE,lw=0,marker="o",ms=4,label="Lossless"),
            Line2D([],[],color=SLATE,lw=0,marker="o",mfc="white",ms=4,label="Lossy"),
        ]
        fig.legend(handles=handles,ncols=5,loc="center left",bbox_to_anchor=(1.55/WIDTH,2.01/HEIGHT),
                   borderaxespad=0,frameon=False,fontsize=7.5,columnspacing=1.2,handletextpad=.37,
                   handlelength=1.05)
        passivity_panel(fig,norms,errors)
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        for artist in fig.findobj(Text):
            if artist.get_visible() and artist.get_text().strip():
                box=artist.get_window_extent(renderer)
                page=fig.bbox
                if min(box.x0-page.x0,box.y0-page.y0,page.x1-box.x1,page.y1-box.y1)<-.25:
                    raise ValueError(f"Text crosses figure boundary: {artist.get_text()}")
        for extension in ("pdf","png"):
            fig.savefig(FIGURES/f"{STEM}.{extension}",dpi=600)
        plt.close(fig)

    def avg(rows, key): return float(np.mean([r[key] for r in rows]))
    independent = new["F2_fixed_gls",SOLVERS[0]]
    caption = (
        "Background estimation and held-frequency prediction. "
        "(a) Two independent geometries with three noise draws each. "
        f"Fixed GLS with DBIM–GN gives {avg(independent,METRICS[0][0]):.3f} and "
        f"{100*avg(independent,METRICS[1][0]):.1f}%, respectively. Dark ticks mark means. "
        "Fisher constraints apply from the first scheduled update. The covariance propagation results are shown for the independent geometries. The seven-state model uses an extra series scan. "
        "The known-instrument reference uses the true simulated network. "
        "(b) Holding the immediate-joint material fixed for the lossless, reduced-size high-contrast geometry, "
        f"the native 425 MHz OFF and target singular values are {norms[0][0]:.2f} and {norms[0][1]:.3f}. "
        f"The held-out errors are {errors[0]:.1f}% with its fitted map, "
        f"{errors[1]:.1f}% with the known instrument, and {errors[2]:.1f}% with the fitted resistive RF model. "
        "All wave errors are relative Frobenius errors of the target-minus-OFF wave."
    )
    (WS1_DIR/f"{STEM}_caption.txt").write_text(caption+"\n")
    print(FIGURES/f"{STEM}.pdf")


if __name__ == "__main__":
    render()
