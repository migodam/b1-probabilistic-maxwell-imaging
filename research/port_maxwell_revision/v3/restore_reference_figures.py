"""Keep the original wide crosstalk and dielectric galleries with current wording."""
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

from matplotlib.text import Text
from render_figures import BASE, export

W4 = BASE.parent / "w4_pub_figures"
TMTT = BASE.parents[1] / "active_calibration_v3_20261203" / "pub_figures_tmtt"
sys.path.insert(0, str(W4))
import render_report_ablations as prior
import fig5_learning_graft_ood as learning

def publish(fig, stem, title):
    for artist in fig.findobj(Text):
        before = artist.get_text()
        after = before.replace(
            "Fixed OFF · live fixture shared across background and target",
            "Fixed OFF · shared RF network across both scans",
        ).replace("DBIM fixture ablation", "DBIM updates").replace("W2 v2 · ", "")
        if after.startswith("pmw3_ood_test_L_001"):
            after = "Nominal target · matched grid · Native 5+1 U-Net"
        if before != after:
            artist.set_text(after)
    name = {
        prior.CAL_FIGURE: "crosstalk",
        prior.DBIM_FIGURE: "classical_imaging",
        "fig5": "learning_reference",
    }[stem]
    export(fig, name)

def austria_updates(fig, data, norm):
    preferred = prior.PRESENTED_DBIM
    try:
        prior.PRESENTED_DBIM = "fixed_gls"
        data["fixed_gls"] = prior.sealed_dbim_arms()["fixed_gls"]
    finally:
        prior.PRESENTED_DBIM = preferred

    prior.panel_title(fig, 5.31, 5.93, "b", "DBIM updates")
    prior.text_in(fig, 5.31, 5.72, "Native 5+1 · same Austria waves",
                  color=prior.MUTED, va="center", fontsize=7.5)
    for index, (key, label) in enumerate((
        ("joint", "Joint from step 1"),
        ("freeze15", "Freeze first 15"),
        ("fixed_gls", "Fixed background GLS"),
        (preferred, "GLS + Fisher"),
    )):
        row = data[key]
        y = 5.00 - index * .656
        ax = prior.axes_in(fig, 5.32, y, .50, .50)
        prior.image_axis(ax, row["image"], norm, origin="lower")
        color = prior.BLUE if key in {"fixed_gls", preferred} else prior.INK
        prior.text_in(fig, 5.94, y+.400, label, va="center", color=color, fontsize=7.5, weight="bold")
        prior.text_in(fig, 5.94, y+.238, f"L2 {row['rel_l2']:.3f}   IoU {row['iou']:.3f}",
                      va="center", color=color, fontsize=7.5)
        prior.text_in(fig, 5.94, y+.076, f"425 MHz   {row['heldout_error_pct']:.1f}%",
                      va="center", color=prior.MUTED, fontsize=7.5)


def load_tolerance_figure():
    with TemporaryDirectory(prefix=".tmtt-style-", dir=BASE) as style_dir:
        # The legacy style keeps its font cache beside its own file.
        local_style = Path(style_dir) / "tmtt_style.py"
        copyfile(TMTT / local_style.name, local_style)
        sys.path[:0] = [style_dir, str(TMTT)]
        try:
            import tmtt_style
            tmtt_style.HERE = TMTT
            import tmtt_fig5_engineering_boundaries as legacy
            fig = legacy.figure(3.44)
            legacy.precharacterization(fig)
            legacy.five_states(fig)
            legacy.four_vs_five(fig)
            for artist in fig.findobj(Text):
                label = artist.get_text()
                artist.set_text(label.replace("0.2% spec", "0.2% tolerance").replace("W1 · ", ""))
            export(fig, "load_tolerances")
        finally:
            del sys.path[:2]


if __name__ == "__main__":
    prior.install_figure = publish
    prior.calibration_figure()
    prior.nuisance_panel = austria_updates
    prior.dbim_figure()
    learning.save_figure = publish
    learning.render(require_worker=True)
    load_tolerance_figure()
