"""Draw the completed, paired reconstruction comparison at IEEE double-column width."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from itertools import product
import json
import os
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE.parents[1] / ".artifacts/paper1_unified_benchmark_20261208/mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

from reference_inventory import OUT, TE_CASES, VECTOR_CASES


INK, GRID, SLATE = "#162432", "#DCE6F0", "#64748B"
COBALT, TEAL, PURPLE, AMBER = "#0B5CAD", "#0F9D8A", "#7C3AED", "#D97706"
ICE, SAND = "#EFF6FF", "#FFFBEB"
METHODS = {
    "dbim": ("DBIM–GN/LM", COBALT, "o"),
    "tsom": ("Port–TSOM", TEAL, "s"),
    "fft_tsom": ("Port–FFT-TSOM", PURPLE, "D"),
    "shifted": ("Shifted state", AMBER, "^"),
}
DOMAINS = {
    "classic": ("TM reference", SLATE, "o"),
    "strong": ("TM strong scattering", AMBER, "s"),
    "TE": ("2D TE", TEAL, "^"),
    "3D": ("3D single PEC", COBALT, "D"),
}
TM_MOTHERS = {"classic": {f"pm2_{i:03}" for i in range(1, 5)},
              "strong": {f"nl{i:02}" for i in range(1, 6)}}


def positive(value):
    return value is not None and np.isfinite(value) and value > 0


def maybe_float(raw):
    return float(raw) if raw is not None and raw != "" else None


def read_scalar(path, pending):
    rows, spectra = [], {}
    for group, mothers in TM_MOTHERS.items():
        file = path / group / "metrics.csv"
        if not file.exists():
            pending.append(str(file))
            continue
        with file.open(newline="") as stream:
            indexed = {(r["mother"], r["calibration"], r["method"]): r for r in csv.DictReader(stream)}
        for key in product(sorted(mothers), ("native_five", "oracle"), METHODS):
            source = indexed.get(key)
            if source is None:
                pending.append(f"{file} / {' · '.join(key)}")
                continue
            case, calibration, method = key
            rows.append({"mother": case, "domain": group, "front": "known" if calibration == "oracle" else "fixed",
                         "method": method, "budget": float(source["budget_s"]), "wall": float(source["wall_s"]),
                         "material": maybe_float(source["material_rel_l2"]), "h1": maybe_float(source["h1_rel"]),
                         "h2": maybe_float(source["h2_rel"]), "qualified": {"h1": True, "h2": True}})
            if not source["rho_x_g"] or not source["rho_shifted"]:
                continue
            xyz = json.loads(source["rho_shifted"])
            spectrum = (float(source["rho_x_g"]), float(xyz[0]))
            if case in spectra and spectra[case] != spectrum:
                raise ValueError(f"Spectral probe differs across TM methods for {case}")
            spectra[case] = spectrum
    return rows, spectra


def read_vectors(path, pending):
    rows = []
    for case, front, method in product(TE_CASES + VECTOR_CASES, ("native_five", "known_rf_matched"), METHODS):
        file = path / f"{case}__R2__{front}__full__{method}.json"
        if not file.exists():
            pending.append(str(file))
            continue
        r = json.loads(file.read_text())
        if r.get("timing_protocol", "cold_basis") != "cold_basis":
            raise ValueError("Main Figure 3 counts basis preparation against the fit deadline. Use the cold-score directory.")
        metrics = r.get("metrics", {})
        quality = {key.lower(): metrics.get(key, {}).get("refinement_sigma", np.inf) <= .25 for key in ("H1", "H2")}
        rows.append({"mother": case, "domain": r.get("physics", "TE" if case in TE_CASES else "3D"), "method": method,
                     "front": "known" if front == "known_rf_matched" else "fixed", "budget": float(r["budget_s"]),
                     "wall": float(r["wall_s"]), "material": metrics.get("rel_l2"),
                     "h1": metrics.get("H1", {}).get("bias_over_signal"),
                     "h2": metrics.get("H2", {}).get("bias_over_signal"), "qualified": quality,
                     "science_sigma": r.get("science_sigma")})
        if metrics and r.get("science_observation_protocol") != "native_five":
            raise ValueError(f"Expected the same native science samples for {file}")
    return rows


def read_vector_spectra(path, pending):
    spectra = {}
    unresolved = set()
    for case in TE_CASES + VECTOR_CASES:
        file = path / f"{case}.json"
        if not file.exists():
            pending.append(str(file))
            continue
        candidates = json.loads(file.read_text())
        if len(candidates) != 3:
            raise ValueError(f"Incomplete training-band spectrum: {file}")
        if not np.allclose(sorted(r["frequency_ghz"] for r in candidates), [.88, 1., 1.12], rtol=0., atol=1e-10):
            raise ValueError(f"Spectral probes do not cover the fitted bands: {file}")
        if not all(r["rho_solver_converged"] and positive(r["rho_x_gv"]) for r in candidates):
            unresolved.add(case)
            continue
        peak = max(candidates, key=lambda r: r["rho_x_gv"])
        if not np.isclose(peak["beta"][0], .8, rtol=0., atol=1e-10):
            raise ValueError(f"First shifted spectral probe must be beta=0.8: {file}")
        if not peak["rho_shifted_converged"][0] or not positive(peak["rho_shifted"][0]):
            unresolved.add(case)
            spectra[case] = (float(peak["rho_x_gv"]), None)
            continue
        spectra[case] = (float(peak["rho_x_gv"]), float(peak["rho_shifted"][0]))
    return spectra, unresolved


def read_inputs(tm, scores, current):
    pending = []
    rows, spectra = read_scalar(tm, pending)
    rows.extend(read_vectors(scores, pending))
    vector_spectra, unresolved = read_vector_spectra(current, pending)
    spectra.update(vector_spectra)
    missing_tm_rho = set().union(*TM_MOTHERS.values()) - spectra.keys()
    pending.extend(f"TM spectral diagnostic / {case}" for case in sorted(missing_tm_rho))
    if pending:
        example = "\n".join(pending[:10])
        raise FileNotFoundError(f"Figure 3 awaits {len(pending)} matched records. First missing entries:\n{example}")
    counts = defaultdict(set)
    for row in rows:
        counts[row["domain"]].add(row["mother"])
    cases = {r["mother"]: r["domain"] for r in rows}
    expected = sum(map(len, counts.values())) * len(METHODS) * 2
    if len(rows) != expected:
        raise ValueError("A material has duplicate solver or RF-reference records")
    paired_noise = defaultdict(set)
    for row in rows:
        if row["domain"] in ("TE", "3D") and row.get("science_sigma") is not None:
            paired_noise[row["mother"]].add(tuple(np.asarray(row["science_sigma"]).ravel()))
    if any(len(group) != 1 for group in paired_noise.values()):
        raise ValueError("An estimated-map and known-map pair used different science dwell")
    budgets = {row["budget"] for row in rows}
    if len(budgets) != 1:
        raise ValueError(f"Backend figure requires the same fit-wall ceiling, got {budgets}")
    for group in DOMAINS:
        if not any(row["domain"] == group and positive(row["material"]) for row in rows):
            raise ValueError(f"No finite material scores were saved for {group}")
    return rows, spectra, cases, unresolved, budgets.pop(), counts


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8., "axes.labelsize": 8.5,
                        "axes.titlesize": 9., "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
                        "legend.fontsize": 7.7, "mathtext.fontset": "stix", "pdf.fonttype": 42,
                        "ps.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                        "axes.edgecolor": SLATE, "axes.linewidth": .65, "axes.spines.top": False,
                        "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK,
                        "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.major.width": .6,
                        "ytick.major.width": .6, "figure.facecolor": "white", "savefig.dpi": 600})


def plot_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(True, which="major", linewidth=.6, color=GRID, alpha=.92, linestyle=(0, (2, 2)))


def log_description(lo, hi):
    start, stop = int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi)))
    values = sorted(number * 10. ** level for level, number in product(range(start, stop + 1), (1., 2., 5.)))
    tick = [item for item in values if lo <= item <= hi]
    if len(tick) < 3:
        values = [base * 10. ** level for level, base in product(range(start, stop + 1), (1., 1.5, 2., 3., 5., 7.))]
        tick = [value for value in values if lo <= value <= hi]
        if len(tick) < 3:
            tick = np.geomspace(lo * 1.06, hi / 1.06, 4)
    if len(tick) > 7:
        tick = tick[::2]
    return tick


def log_axis(ax, axis, values, include=()):
    values = [item for item in (*values, *include) if positive(item)]
    if not values:
        raise ValueError("No positive scientific value for a log axis")
    low, high = min(values)/1.18, max(values)*1.20
    if high / low < 1.5:
        low, high = low / 1.18, high * 1.22
    if axis == "x":
        ax.set_xscale("log")
        ax.set_xlim(low, high)
        ticks = ax.xaxis
    else:
        ax.set_yscale("log")
        ax.set_ylim(low, high)
        ticks = ax.yaxis
    ticks.set_major_locator(FixedLocator(log_description(low, high)))
    ticks.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}" if value >= 10 else f"{value:.2g}"))
    ticks.set_minor_locator(NullLocator())


def soft_boundary(ax, split=1.):
    left, right = ax.get_xlim()
    ax.axvspan(left, split, color=ICE, zorder=0, lw=0.)
    ax.axvspan(split, right, color=SAND, zorder=0, lw=0.)
    ax.axvline(split, color=SLATE, linewidth=.75, linestyle=(0, (3, 3)), zorder=1)


def spectra_panel(ax, spectra, cases):
    usable = {case: values for case, values in spectra.items() if positive(values[1])}
    log_axis(ax, "x", [values[0] for values in usable.values()], include=(1.,))
    log_axis(ax, "y", [values[1] for values in usable.values()], include=(1.,))
    soft_boundary(ax)
    ax.axhline(1., color=SLATE, linewidth=.75, linestyle=(0, (3, 3)), zorder=1)
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    a, b = max(left, bottom), min(right, top)
    if b > a:
        ax.plot([a, b], [a, b], color=SLATE, alpha=.51, linewidth=.64, zorder=1)
    for domain, (_, color, marker) in DOMAINS.items():
        data = [coord for key, coord in usable.items() if cases[key] == domain]
        if data:
            x, y = np.array(data).T
            ax.scatter(x, y, s=25, marker=marker, color=color, linewidth=.45, edgecolor="white", zorder=3)
    ax.set_xlabel(r"Unshifted spectral radius  $\rho(XG_V)$", labelpad=4)
    ax.set_ylabel(r"Shifted radius  $(\beta=0.8)$", labelpad=4)
    plot_grid(ax)


def marker_points(ax, x, y, key, front, *, provisional=False):
    _, color, marker = METHODS[key]
    if provisional:
        ax.scatter(x, y, s=13, marker="x", color=color, linewidth=.66, alpha=.68, zorder=2)
        return
    ax.scatter(x, y, s=18 if front == "fixed" else 15, marker=marker,
               facecolor=color if front == "fixed" else "white", edgecolor=color,
               linewidth=.73, alpha=.79, zorder=4 if front == "fixed" else 3)


def material_panel(ax, rows, spectra):
    log_axis(ax, "x", [values[0] for values in spectra.values()], include=(1.,))
    log_axis(ax, "y", [100 * r["material"] for r in rows if positive(r["material"])])
    soft_boundary(ax)
    # Slight grouped display offset on the log x-axis keeps same-material
    # methods legible. It does not enter any score or spectral calculation.
    offset = {method: i for i, method in enumerate(METHODS)}
    for r in rows:
        rho = spectra.get(r["mother"])
        if rho is None or not positive(r["material"]):
            continue
        x = rho[0] * np.exp(.018 * (offset[r["method"]] - 1.5) + (.006 if r["front"] == "fixed" else -.006))
        marker_points(ax, x, 100 * r["material"], r["method"], r["front"])
    ax.set_xlabel(r"Unshifted spectral radius  $\rho(XG_V)$", labelpad=4)
    ax.set_ylabel(r"Material Rel-$L_2$ (%)", labelpad=4)
    plot_grid(ax)


def wave_panel(ax, rows, split, budget, wave_range):
    log_axis(ax, "y", wave_range)
    max_wall = max([r["wall"] for r in rows if r["wall"] is not None] + [budget])
    ax.set_xlim(0, max_wall * 1.13)
    ax.set_xticks(np.linspace(0, budget, 5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.axvline(budget, color=SLATE, linewidth=.75, linestyle=(0, (3, 3)), zorder=1)
    for r in rows:
        if positive(r[split]) and positive(r["wall"]):
            marker_points(ax, r["wall"], 100 * r[split], r["method"], r["front"], provisional=not r["qualified"][split])
    ax.set_xlabel("Backend wall time (s)", labelpad=4)
    ax.set_ylabel("Relative complex-wave error (%)", labelpad=4)
    plot_grid(ax)


def layout_check(figure):
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boundaries = figure.bbox
    outside = []
    for artist in figure.findobj(match=lambda item: isinstance(item, plt.Text)):
        if not artist.get_visible() or not artist.get_text():
            continue
        box = artist.get_window_extent(renderer)
        if (box.x0 < 1 or box.y0 < 1 or box.x1 > boundaries.x1-1 or box.y1 > boundaries.y1-1):
            outside.append(artist.get_text())
    if outside:
        raise ValueError(f"Figure 3 text crosses the boundary: {outside}")
    labels = [*figure.texts]
    for panel in figure.axes:
        labels.extend((panel.title, panel._left_title, panel.xaxis.label, panel.yaxis.label))
        labels.extend((*panel.get_xticklabels(), *panel.get_yticklabels()))
    for legend in figure.legends:
        labels.extend(legend.texts)
    boxes = [(label.get_text(), label.get_window_extent(renderer))
             for label in labels if label.get_visible() and label.get_text()]
    collisions = []
    for i, (name, first) in enumerate(boxes):
        for other, second in boxes[:i]:
            w = min(first.x1, second.x1) - max(first.x0, second.x0)
            h = min(first.y1, second.y1) - max(first.y0, second.y0)
            if w > 1.5 and h > 1.5:
                collisions.append((name, other))
    if collisions:
        raise ValueError(f"Figure 3 labels overlap: {collisions}")


def render(rows, spectra, cases, unresolved, budget, counts):
    style()
    figure = plt.figure(figsize=(7.16, 5.75), dpi=150)
    geometry = ((.105, .615, .363, .262), (.609, .615, .365, .262),
                (.105, .196, .363, .248), (.609, .196, .365, .248))
    panels = [figure.add_axes(bounds) for bounds in geometry]
    figure.text(.028, .969, "Reconstruction under a common time limit", fontsize=9.5, fontweight="bold")
    scope = f"{len(cases)} independent materials · Same target waves within each comparison"
    if unresolved:
        scope += f" · {len(unresolved)} spectra unresolved"
    unscored = sum(r["material"] is None for r in rows)
    if unscored:
        scope += f" · {unscored} unscored fits"
    figure.text(.028, .928, scope, color=SLATE, fontsize=7.7)
    for ax, title in zip(panels, ("(a) Effect of the real shift", "(b) Material recovery", "(c) Held-out ports",
                                  "(d) Held-out frequency"), strict=True):
        ax.set_title(title, loc="left", fontweight="bold", pad=5.)
    spectra_panel(panels[0], spectra, cases)
    material_panel(panels[1], rows, spectra)
    wave_range = [100 * r[key] for r in rows for key in ("h1", "h2") if positive(r[key])]
    wave_panel(panels[2], rows, "h1", budget, wave_range)
    wave_panel(panels[3], rows, "h2", budget, wave_range)
    physics = [Line2D([], [], marker=marker, color=color, lw=0., markersize=4.8,
                      label=f"{text} ({len(counts[key])})") for key, (text, color, marker) in DOMAINS.items()]
    figure.legend(handles=physics, ncol=4, loc="center", bbox_to_anchor=(.535, .513), frameon=False,
                  handlelength=.9, handletextpad=.33, columnspacing=1.13, borderaxespad=0.)
    styles = [Line2D([], [], marker=marker, color=color, lw=0., markersize=4.8, label=text)
              for text, color, marker in METHODS.values()]
    figure.legend(handles=styles, ncol=4, loc="center", bbox_to_anchor=(.535, .091), frameon=False,
                  handlelength=.9, handletextpad=.42, columnspacing=1.35, borderaxespad=0.)
    status = [Line2D([], [], marker="o", color=INK, lw=0., markersize=4.4, label="Fixed background GLS"),
              Line2D([], [], marker="o", color=INK, markerfacecolor="white", lw=0., markersize=4.4,
                     label="Known instrument")]
    if any(not r["qualified"][h] and positive(r[h]) for r in rows for h in ("h1", "h2")):
        status.append(Line2D([], [], marker="x", color=INK, lw=0., markersize=4.4, label="Grid refinement unresolved"))
    figure.legend(handles=status, ncol=len(status), loc="center", bbox_to_anchor=(.535, .041), frameon=False,
                  handlelength=.9, handletextpad=.42, columnspacing=1.27, borderaxespad=0.)
    layout_check(figure)
    return figure


def summarize(rows, spectra, unresolved, budget, counts):
    """Emit author-facing counts and medians from the data actually drawn."""
    report = {"fit_budget_s": budget, "independent_material_counts": {key: len(group) for key, group in counts.items()},
              "spectra_unresolved_count": len(unresolved), "rows": len(rows), "metrics": {},
              "rho_below_1": sum(value[0] < 1 for value in spectra.values()),
              "shift_radius_below_1": sum(positive(value[1]) and value[1] < 1 for value in spectra.values()),
              "paired_fixed_minus_known": {}, "paired_native_backend_minus_dbim": {}}
    fields = ("material", "h1", "h2", "wall")

    def available(row, key):
        return positive(row[key]) and row["qualified"].get(key, True)

    def summarize_pairs(left, right):
        shared = set(left).intersection(right)
        result = {}
        for key in fields:
            difference = [left[c][key] - right[c][key] for c in shared
                          if available(left[c], key) and available(right[c], key)]
            result[key] = {"n": len(difference), "median_difference": median(difference) if difference else None,
                           "lower": sum(item < 0. for item in difference), "higher": sum(item > 0. for item in difference)}
        return result

    indexed = defaultdict(dict)
    for row in rows:
        indexed[row["domain"], row["front"], row["method"]][row["mother"]] = row
    for domain, front, method in product(DOMAINS, ("fixed", "known"), METHODS):
        use = indexed[domain, front, method].values()
        values = {key: [r[key] for r in use if available(r, key)] for key in fields}
        report["metrics"][f"{domain}/{front}/{method}"] = {key: {"n": len(vals), "median": median(vals) if vals else None}
                                                            for key, vals in values.items()}
    for domain, method in product(DOMAINS, METHODS):
        fixed, known = indexed[domain, "fixed", method], indexed[domain, "known", method]
        name = f"{domain}/{method}"
        report["paired_fixed_minus_known"][name] = summarize_pairs(fixed, known)
        if method != "dbim":
            report["paired_native_backend_minus_dbim"][name] = summarize_pairs(fixed, indexed[domain, "fixed", "dbim"])
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tm-scores", type=Path, default=OUT / "backends/tm/scores")
    p.add_argument("--vector-scores", type=Path, default=OUT / "scores")
    p.add_argument("--current", type=Path, default=OUT / "backends/current")
    p.add_argument("--out", type=Path, default=HERE / "figures/fig3_backends")
    p.add_argument("--summary", type=Path, default=OUT / "backends/fig3_sources.json")
    args = p.parse_args()
    rows, spectra, cases, unresolved, budget, counts = read_inputs(args.tm_scores, args.vector_scores, args.current)
    figure = render(rows, spectra, cases, unresolved, budget, counts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out.with_suffix(".pdf"))
    figure.savefig(args.out.with_suffix(".png"), dpi=600)
    plt.close(figure)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summarize(rows, spectra, unresolved, budget, counts), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
