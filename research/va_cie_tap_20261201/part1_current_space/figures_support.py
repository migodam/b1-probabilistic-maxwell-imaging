"""Draw the sealed Part 1 trajectory diagnostics and remaining Fresnel figures."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from math import isqrt
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import PowerNorm
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
import numpy as np

from part1_io import HERE, read_json
from cpu_reference import score_material


FACTORIAL = ("hard_cie", "vl_hard_cie", "soft_cie", "vl_soft_cie")
METHOD = {
    "hard_cie": "Hard-CIE",
    "vl_hard_cie": "VL-Hard-CIE",
    "soft_cie": "Soft-CIE",
    "vl_soft_cie": "VL-Soft-CIE",
    "nie_common": "NIE (matched)",
    "nie_native": "NIE (paper β)",
    "som": "SOM",
    "csi": "CSI",
}
COLORS = dict(zip(FACTORIAL, ("#314385", "#087d87", "#8a385c", "#bd5b20"), strict=True))
PHASE = ("#dbeaf0", "#eaf1f3", "#f3f4f5")
BLOCK_LABELS = {
    "fresnel_original": "2005 archive · source holdouts",
    "fresnel_2001": "2001 balanced layouts · source and receiver holdouts",
    "fresnel_2005_balanced": "2005 balanced layouts · source and receiver holdouts",
}
INK = "#1b2433"
MUTED = "#4b5669"
NORM = PowerNorm(gamma=0.5, vmin=0.0, vmax=20.0, clip=True)
CMAP = "viridis"
SCALE_TICKS = (0, 0.5, 1, 2, 4, 8, 12, 20)


def settings():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#c3cbd5",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def sealed_observations(roster, contract, production):
    freeze = read_json(contract)
    rows = [row for row in read_json(roster)["observations"] if row["group"] != "development"]
    run = read_json(production / "RUN_RECEIPT.json")
    arm_order = tuple(freeze["arm_order"])
    if (
        freeze["state"] != "FROZEN_AFTER_DEVELOPMENT"
        or run["status"] != "SEALED"
        or run.get("missing")
        or run["suite"] != "production"
        or run["schedule"] != freeze["schedule"]
        or tuple(run["arms"]) != arm_order
        or Counter(row["group"] for row in rows) != freeze["production_group_counts"]
        or len(rows) != len(run["ids"])
        or {row["id"] for row in rows} != set(run["ids"])
    ):
        raise ValueError("Figure generation requires the complete sealed production cohort and frozen contract")
    return {row["id"]: row for row in rows}, arm_order


def load_prediction(production, obs, arm, *, trajectory=False):
    stem = production / "predictions" / f"{obs}__{arm}"
    receipt = read_json(Path(f"{stem}.json"))
    if receipt["status"] != "SEALED" or receipt["observation_id"] != obs or receipt["arm"] != arm:
        raise ValueError(f"Unsealed or mismatched observation/method {obs}/{arm}")
    best_index = receipt["best_index"]
    if best_index is None:
        raise ValueError(f"No qualified selected candidate {obs}/{arm}")
    best = receipt["audits"][best_index]
    if not best["qualified"] or not best["within_wall_budget"] or best["step"] != receipt["best_step"]:
        raise ValueError(f"Invalid selected candidate {obs}/{arm}")
    with np.load(Path(f"{stem}.npz"), allow_pickle=False) as archive:
        material = archive["material"].reshape(-1)
        if not trajectory:
            return material, receipt
        candidates = archive["candidate_chi"].reshape(len(receipt["audits"]), -1)
        candidate_steps = archive["candidate_step"]
    np.testing.assert_array_equal(candidate_steps, [row["step"] for row in receipt["audits"]])
    np.testing.assert_array_equal(material, candidates[best_index])
    return material, receipt, candidates


def material_map(ax, material):
    n = isqrt(material.size)
    if n * n != material.size or not np.isfinite(material).all():
        raise ValueError("Expected a finite square contrast map")
    ax.imshow(material.reshape(n, n), cmap=CMAP, norm=NORM, origin="lower",
              interpolation="nearest", aspect="equal")
    ax.set_axis_off()


def color_scale(fig, ax, *, orientation):
    scale = fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=ax, orientation=orientation)
    scale.set_ticks(SCALE_TICKS)
    scale.set_ticklabels([f"{value:g}" for value in SCALE_TICKS])
    scale.ax.tick_params(labelsize=7, length=2)
    scale.outline.set_linewidth(0.65)
    scale.set_label(r"Contrast $\chi$", fontsize=9, labelpad=3)


def save_plot(fig, path):
    temporary = path.with_name(f".{path.name}.tmp")
    fig.savefig(temporary, format=path.suffix.removeprefix("."), dpi=250)
    temporary.replace(path)


def annotation(arm, field, rows, ax):
    step = np.asarray([row["step"] for row in rows])
    data = np.asarray([row[field] if row["qualified"] else np.nan for row in rows], dtype=float)
    lossless = arm in ("hard_cie", "soft_cie")
    line, = ax.plot(step, data, color=COLORS[arm], label=METHOD[arm],
                   linewidth=1.6, marker=".", markersize=4, linestyle="--" if lossless else "-",
                   zorder=3 if lossless else 2)
    selected = next(i for i, row in enumerate(rows) if row["selected"])
    ax.scatter(step[selected], data[selected], marker="D", s=32, zorder=4,
               facecolors="white", edgecolors=line.get_color(), linewidths=1.35, clip_on=False)
    return line


def plot_diagnostic(entry, rank, production, sealed_truth, out):
    observation = entry["id"]
    object_id = entry["object_id"]
    bins = (entry["control"], entry["vl"])
    if bins not in (FACTORIAL[:2], FACTORIAL[2:]):
        raise ValueError(f"Invalid causal pair {bins}")
    with np.load(sealed_truth / f"{object_id}.npz", allow_pickle=False) as archive:
        truth = archive["material_coarse"].astype(np.float64).reshape(-1)

    variant = {}
    for arm in FACTORIAL:
        material, receipt, candidates = load_prediction(production, observation, arm, trajectory=True)
        length = (receipt.get("dose") or {}).get("public_roi_L")
        curve = []
        for i, (audit, chi) in enumerate(zip(receipt["audits"], candidates, strict=True)):
            stage = audit["stage"]
            alpha = 0.0 if stage < 0 else receipt["planned_alpha"][stage]
            curve.append(dict(
                observation_id=observation, object_id=object_id, method=arm,
                step=audit["step"], stage=stage, alpha=alpha,
                alpha_L=alpha * length if length is not None else 0.0, phi=audit["phi"],
                elapsed_online_wall_s=audit["online_wall_s"], qualified=audit["qualified"],
                selected=i == receipt["best_index"], train_res=audit["train_res"],
                auxiliary_original_state_relres=audit.get("auxiliary_original_state_relres"),
                **score_material(chi.astype(np.float64), truth),
            ))
        variant[arm] = (material, receipt, curve)

    selected = {arm: rows[metadata["best_index"]] for arm, (_, metadata, rows) in variant.items()}
    vl = variant[bins[1]][1]
    change = selected[bins[1]]["rel_l2"] - selected[bins[0]]["rel_l2"]
    if not np.isclose(change, entry["delta_full_L2"], rtol=1e-6, atol=1e-8):
        raise ValueError(f"Selected pair's reported full L2 change disagrees with its sealed materials: {observation}")
    direction = {"positive": "benefit", "negative": "regression", "tie": "tie"}[entry["direction"]]
    suffix = re.sub(r"[^\w-]+", "_", observation).strip("_")
    stem = out / f"diagnostic_{rank:02d}_{direction}_{suffix}_{bins[1]}"

    fig = plt.figure(figsize=(13.1, 7.7))
    grid = fig.add_gridspec(3, 1, left=0.080, right=0.934, bottom=0.125, top=0.833, hspace=0.49,
                            height_ratios=(3.3, 0.30, 2.15))
    fig.text(0.080, 0.950, f"Virtual absorption · {direction}", fontsize=20, weight="bold")
    fig.text(0.080, 0.905, f"{observation}   |   {METHOD[bins[1]]} vs {METHOD[bins[0]]}"
             f"   |   Δ full relative L2 (VL − control) = {change:+.3f}", color=MUTED)

    maps = grid[0].subgridspec(1, 6, width_ratios=(1, 1, 1, 1, 1, 0.08), wspace=0.23)
    axis = fig.add_subplot(maps[0, 0])
    material_map(axis, truth)
    axis.set_title("Reference", weight="bold", pad=7)
    for i, arm in enumerate(FACTORIAL, start=1):
        ax = fig.add_subplot(maps[0, i])
        material_map(ax, variant[arm][0])
        audit = selected[arm]
        title = f"{METHOD[arm]}\nFull L2 {audit['rel_l2']:.3f}"
        ax.set_title(title, color=COLORS[arm], weight="bold", pad=7)
        ax.text(0.5, -0.045, f"Step {audit['step']} · Φ {audit['phi']:.4g}",
                fontsize=8, color=MUTED, ha="center", va="top", transform=ax.transAxes)
    color_scale(fig, fig.add_subplot(maps[0, 5]), orientation="vertical")

    ribbon = fig.add_subplot(grid[1])
    ribbon.set_axis_off()
    line_grid = grid[2].subgridspec(1, 2, wspace=0.25)
    axes = [fig.add_subplot(line_grid[0, i]) for i in range(2)]
    length = float(vl["dose"]["public_roi_L"])
    start = 0
    for stage, tone in zip(vl["stages"], PHASE, strict=True):
        end = stage["end_step"]
        alpha_l = stage["alpha"] * length
        ribbon.axvspan(start, end, color=tone)
        ribbon.text((start + end) / 2, 0.52, rf"VL stage {stage['stage'] + 1}   ·   $\alpha L={alpha_l:.3g}$",
                    ha="center", va="center", color=MUTED, fontsize=8, transform=ribbon.get_xaxis_transform())
        for ax in axes:
            ax.axvspan(start, end, color=tone, linewidth=0)
        start = end
    ribbon.set_xlim(0, start)

    field_labels = (("train_res", "Original-frequency training residual"),
                    ("int_l2", "Interior relative L2"))
    handles = []
    for ax, (field, label) in zip(axes, field_labels, strict=True):
        ax.set_title(label, fontsize=10, weight="bold", pad=7, loc="left")
        handles = [annotation(arm, field, variant[arm][2], ax) for arm in FACTORIAL]
        ax.set_xlim(0, start)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#d2d8e1", linewidth=0.6)
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(0.5, 0.082, "Alternating updates", ha="center")
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.040),
               frameon=False, handlelength=2.2, columnspacing=2.0)
    fig.text(0.080, 0.025, "Diamonds mark each arm’s online minimum Φ. Interior uses the fixed 10% reference-peak mask.",
             color=MUTED, fontsize=8)
    for extension in ("png", "pdf"):
        save_plot(fig, stem.with_suffix(f".{extension}"))
    plt.close(fig)

    curves = [row for _, _, rows in variant.values() for row in rows]
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    return stem.name


def score_rows(path, observation_ids):
    selected = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        fields = {"observation_id", "method", "mode", "held_source_primary", "held_receiver_res"}
        if not fields.issubset(rows.fieldnames or ()):
            raise ValueError(f"Missing Fresnel score columns: {sorted(fields.difference(rows.fieldnames or ()))}")
        for row in rows:
            if row["mode"] == "full" and row["observation_id"] in observation_ids:
                key = row["observation_id"], row["method"]
                if key in selected:
                    raise ValueError(f"Repeated full score for {key}")
                selected[key] = row
    return selected


def score_text(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return "—"
    return f"{number:.3f}" if np.isfinite(number) else "—"


def fresnel_label(obs):
    key = obs["id"]
    frequency = re.search(r"([\d.]+)GHz", key)
    frequency = f"{frequency.group(1)} GHz" if frequency else ""
    name = {"FoamTwinDiel": "Foam twin", "FoamDielInt": "Foam interior",
            "FoamDielExt": "Foam exterior"}.get(obs["object_id"], obs["object_id"])
    source_count = re.search(r"_(\d+)tx$", key)
    layout = f"{source_count.group(1)} training Tx" if source_count else key.rsplit("__", 1)[-1].title()
    return f"{name}\n{frequency}\n{layout}"


def plot_fresnel(rows, arms, production, scores, out):
    batches = []
    for block, title in BLOCK_LABELS.items():
        group = [row for row in rows if row["block"] == block]
        batches.extend((title, group[i:i + 4]) for i in range(0, len(group), 4))
    if sum(len(batch) for _, batch in batches) != len(rows):
        raise ValueError("A registered Fresnel block was omitted from the figure")
    pdf_name = out / "fresnel_blind.pdf"
    temporary = pdf_name.with_name(".fresnel_blind.tmp.pdf")
    with PdfPages(temporary, metadata={"Title": "Institut Fresnel blind reconstructions"}) as pdf:
        for page, (title, batch) in enumerate(batches, start=1):
            height = 2.08 * len(batch) + 1.85
            fig = plt.figure(figsize=(16.3, height))
            grid = fig.add_gridspec(len(batch), len(arms) + 1,
                                   width_ratios=(1.05,) + (1,) * len(arms),
                                   top=0.80 if len(batch) <= 2 else 0.865,
                                   bottom=0.18 if len(batch) <= 2 else 0.115,
                                   left=0.033, right=0.969, wspace=0.08, hspace=0.25)
            fig.text(0.037, 1 - 0.36 / height, "Institut Fresnel · blind reconstructions",
                     fontsize=20, weight="bold")
            fig.text(0.037, 1 - 0.65 / height, title, fontsize=10, color=MUTED)
            fig.text(0.968, 1 - 0.36 / height, f"{page} / {len(batches)}",
                     fontsize=9, ha="right", color=MUTED)
            for i, obs in enumerate(batch):
                label_axis = fig.add_subplot(grid[i, 0])
                label_axis.axis("off")
                label_axis.text(0, 0.52, fresnel_label(obs), va="center", fontsize=9, weight="bold")
                for j, arm in enumerate(arms, start=1):
                    ax = fig.add_subplot(grid[i, j])
                    map_, receipt = load_prediction(production, obs["id"], arm)
                    material_map(ax, map_)
                    if i == 0:
                        ax.set_title(METHOD[arm], fontsize=9, weight="bold", pad=6)
                    score = scores[obs["id"], arm]
                    if score.get("best_step") and int(score["best_step"]) != receipt["best_step"]:
                        raise ValueError(f"Fresnel score does not match the sealed selected step: {obs['id']}/{arm}")
                    source = score_text(score["held_source_primary"])
                    receiver = score_text(score["held_receiver_res"])
                    ax.text(0.5, -0.038, f"S {source}   R {receiver}", color=MUTED, fontsize=7.6,
                            ha="center", va="top", transform=ax.transAxes)
            color_scale(fig, fig.add_axes([0.739, 0.42 / height, 0.230, 0.075 / height]),
                        orientation="horizontal")
            fig.text(0.037, 0.071, "S / R = relative complex-field error on held-out sources / receivers. — = unavailable.",
                     fontsize=8, color=MUTED)
            fig.text(0.037, 0.039, "Materials selected online at the original frequency. All panels share the same square-root contrast scale.",
                     fontsize=8, color=MUTED)
            page_path = out / f"fresnel_blind_page_{page:02d}.png"
            save_plot(fig, page_path)
            pdf.savefig(fig, dpi=250)
            plt.close(fig)
    temporary.replace(pdf_name)
    return pdf_name.name, len(batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", choices=("all", "diagnostics", "fresnel"), default="all")
    parser.add_argument("--roster", type=Path, default=HERE / "ROSTER.json")
    parser.add_argument("--contract", type=Path, default=HERE / "FROZEN_CONTRACT.json")
    parser.add_argument("--production", type=Path, default=HERE / "production")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--sealed-primary", type=Path, default=HERE / "sealed" / "primary")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    rows, arms = sealed_observations(args.roster, args.contract, args.production)
    args.figures.mkdir(parents=True, exist_ok=True)
    settings()
    if args.suite in ("all", "diagnostics"):
        selection = read_json(args.results / "DIAGNOSTIC_SELECTION.json")
        entries = selection if isinstance(selection, list) else selection["entries"]
        for i, entry in enumerate(entries, start=1):
            registered = rows[entry["id"]]
            if registered["group"] != "primary" or registered["object_id"] != entry["object_id"]:
                raise ValueError(f"Diagnostic selection is not a registered primary observation: {entry['id']}")
            result = plot_diagnostic(entry, i, args.production, args.sealed_primary, args.figures)
            print(result)
        print(f"Material diagnostics: {len(entries)}")
    if args.suite in ("all", "fresnel"):
        fresnel = [row for row in rows.values() if row["group"] == "fresnel"]
        results = score_rows(args.results / "SCORES.csv", {row["id"] for row in fresnel})
        missing = {(row["id"], arm) for row in fresnel for arm in arms}.difference(results)
        if missing:
            raise ValueError(f"Missing full Fresnel score rows: {sorted(missing)}")
        path, pages = plot_fresnel(fresnel, arms, args.production, results, args.figures)
        print(f"{path}: {len(fresnel)} conditions × {len(arms)} arms over {pages} pages")


if __name__ == "__main__":
    main()
