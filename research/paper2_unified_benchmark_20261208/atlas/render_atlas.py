"""T4 solver comparison on common material and state-equation contracts."""

from pathlib import Path
import sys

from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ieee_style import BLUE, INK, MUTED, RULE, WARM_GRAY, axes_in, figure, panel_title, save_figure


SERIES = {
    "gm": ("Jacobi GMRES", MUTED, "o"),
    "bi": ("Jacobi BiCGSTAB", MUTED, "o"),
    "ind_old": ("Fourier–Local GMRES", WARM_GRAY, "D"),
    "ind_new": ("Support-adapted GMRES", BLUE, "s"),
    "rec_old": ("Fourier–Local + recycling", WARM_GRAY, "D"),
    "rec_new": ("Support-adapted + recycling", BLUE, "s"),
}
SCENES = (
    r"Lossless pair, $\varepsilon_{\max}=5$",
    r"Lossy core–shell, $D/\lambda_0=1.5$",
    r"Lossless pair, $\varepsilon_{\max}=8$",
    r"Lossy core–shell, $D/\lambda_0=2.5$",
)


def select(rows, panel, arm, shape=None, epsilon=None, diameter=None):
    matches = [r for r in rows if r["panel"] == panel and r["arm"] == arm and r["grid"] == 32
               and (shape is None or r["shape"] == shape)
               and (epsilon is None or r["eps_max"] == epsilon)
               and (diameter is None or r["D_lambda"] == diameter)]
    if len(matches) > 1:
        raise ValueError(f"Multiple records for {panel}/{arm}")
    return matches[0] if matches else None


def scenes(rows):
    def common(arm, shape, epsilon, diameter):
        return select(rows, "operator_full_fp64", arm, shape, epsilon, diameter)

    old, adapted = "gershgorin_historical_", "support_psd_inverse_mean_"
    matched = "support_shell_t4"
    lossless = "support_lossless_double_t4"
    transfer = tuple((label, select(rows, "support_large_t4", arm)) for label, arm in (
        ("ind_old", old + "independent"), ("ind_new", adapted + "independent"),
        ("rec_old", old + "keep6"), ("rec_new", adapted + "keep6")))
    if all(row is None for _, row in transfer):
        transfer = (("rec_old", common("passive_recycle", "shell", 8, 2.5)), ("rec_new", None))
    return (
        (("gm", common("jacobi", "double", 5, 1.5)), ("bi", common("jacobi_bicgstab", "double", 5, 1.5))),
        (("bi", common("jacobi_bicgstab", "shell", 8, 1.5)),
         ("ind_old", select(rows, matched, old + "independent")),
         ("ind_new", select(rows, matched, adapted + "independent"))),
        (("bi", common("jacobi_bicgstab", "double", 8, 1.5)),
         ("rec_old", select(rows, lossless, old + "keep6")),
         ("rec_new", select(rows, lossless, adapted + "keep6"))),
        transfer,
    )


def save_figures(rows, folder):
    groups = scenes(rows)
    height = 4.26 if len(groups[-1]) == 2 else 4.72
    fig = figure(height)
    left = axes_in(fig, .16, .61, 2.42, height - 1.14)
    count_ax = axes_in(fig, 2.65, .61, 1.75, height - 1.14)
    time_ax = axes_in(fig, 4.93, .61, 1.92, height - 1.14)
    panel_title(fig, 2.65, height - .22, "a", "State convergence")
    panel_title(fig, 4.93, height - .22, "b", "Completed runs")
    ticks = []
    cursor = .16
    for group in groups:
        runs = [cursor + .96 + .82 * index for index in range(len(group))]
        ticks.append((cursor, runs))
        cursor = runs[-1] + 1.30
    for ax in (left, count_ax, time_ax):
        ax.set_ylim(cursor - .68, -.43)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    left.set_xlim(0, 1)
    left.set_axis_off()
    count_ax.set(xlim=(-1, 101), xticks=(0, 27, 54, 81), xlabel="Qualified illuminations (of 81)")
    count_ax.axvline(81, ls="--", color=MUTED, lw=.8, zorder=0)
    longest = max(row["wall_s"] for group in groups for _, row in group if row and row["passed"] == row["sources"])
    time_ax.set(xlim=(-.4, 1.24 * longest), xlabel="Wall time (s)")
    time_ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    for ax in (count_ax, time_ax):
        ax.grid(axis="x")
    for index, (group, (header, positions)) in enumerate(zip(groups, ticks, strict=True)):
        left.text(0, header, SCENES[index], va="center", fontsize=9., weight="bold")
        if index:
            for ax in (left, count_ax, time_ax):
                ax.axhline(header - .54, color=RULE, lw=.55)
        for (method, record), y in zip(group, positions, strict=True):
            label, color, marker = SERIES[method]
            left.plot(.013, y, marker=marker, ms=3.8, color=color, clip_on=False)
            left.text(.055, y, label, va="center", color=INK)
            if record is None:
                count_ax.text(2.5, y, "n/a", va="center", color=MUTED)
                continue
            passed = record["passed"]
            count_ax.hlines(y, 0, passed, color=color, lw=1.25)
            count_ax.plot(passed, y, marker=marker, ms=3.8, color=color)
            count_ax.text(passed + 3.2, y, str(passed), va="center")
            if passed == record["sources"]:
                duration = record["wall_s"]
                time_ax.hlines(y, 0, duration, color=color, lw=1.25)
                time_ax.plot(duration, y, marker=marker, ms=3.8, color=color)
                time_ax.text(duration + longest * .039, y, f"{duration:.1f}", va="center")
            else:
                time_ax.text(max(.7, .019 * longest), y, "—", va="center", color=MUTED)
    save_figure(fig, folder / "figure1_solver_atlas", "Convergence and elapsed time in three-dimensional Maxwell state solves")
