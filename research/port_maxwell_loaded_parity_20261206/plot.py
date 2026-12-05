"""Figures from the archived complex waves and independent loaded fields."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TEAL = "#1a6a7d"
ORANGE = "#a95c27"
VIOLET = "#6b597d"
MUTED = "#46576f"


def _case(pairs, token):
    return next(i for i, pair in enumerate(pairs) if token in pair)


def _style(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(alpha=0.21, linewidth=0.75)
    ax.set_axisbelow(True)


def waveform_figure(out):
    with np.load(out / "scalar_wave_replay.npz") as f:
        names = f["pairs"].tolist()
        replay = f["single_topology_wave"][_case(names, "cavity_ellipsoid")]
        truth, prediction = f["target_raw_wave"], f["fit_predicted_wave"]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.15), layout="constrained")
    panel = axes[0]
    states = np.arange(len(replay[0]))
    for branch, color, label, marker in (
        (1, ORANGE, "Wrong material, known chain", "o"),
        (2, TEAL, "Wrong material, passive alternate chain", "D"),
    ):
        panel.plot(states, np.maximum(abs(replay[branch] - replay[0]), 1e-17), color=color,
                   marker=marker, label=label, linewidth=1.6, markersize=5)
    panel.set(title="One bridge family · exact ambiguity", xlabel="Bridge state in archived sweep",
              ylabel="Absolute raw reflection error", yscale="log", xticks=states,
              ylim=(4e-18, 2e-3))
    panel.legend(loc="center left", frameon=False, fontsize=8.5)

    panel = axes[1]
    cases = (("ellipse_-1_f1.00000", "2D TE ellipse"), ("two_disks_-1_f1.00000", "2D TE two disks"),
             ("open_near_minus", "3D open near"), ("pec_near_minus", "3D PEC near"))
    x = np.arange(len(cases))
    error_right, error_wrong = [], []
    for fragment, _ in cases:
        index = _case(names, fragment)
        actual = truth[index, 1, 4:6]
        error_right.append(np.linalg.norm(prediction[index, 1, 1, 4:6] - actual))
        error_wrong.append(np.linalg.norm(prediction[index, 1, 0, 4:6] - actual))
    panel.bar(x - 0.18, error_right, 0.36, color=TEAL, label="Correct branch prediction")
    panel.bar(x + 0.18, error_wrong, 0.36, color=ORANGE, label="Wrong branch prediction")
    panel.set(title="Independent phase and termination", ylabel="Held raw-wave error, joint norm",
              yscale="log", xticks=x, xticklabels=[name for _, name in cases])
    panel.set_ylim(2e-6, 6e-3)
    panel.tick_params(axis="x", labelrotation=20)
    panel.legend(frameon=False, fontsize=8.5)

    panel = axes[2]
    pec_index = _case(names, "pec_near_minus")
    actual = truth[pec_index, 1, 4:6]
    held = 1e3 * (prediction[pec_index, 1, :, 4:6] - actual[None])
    panel.scatter(0, 0, color=MUTED, marker="x", s=72, label="Independent reference")
    panel.scatter(held[1].real, held[1].imag, color=TEAL, marker="o", s=40, label="Correct branch")
    panel.scatter(held[0].real, held[0].imag, color=ORANGE, marker="s", s=40, label="Wrong branch")
    for i, label in enumerate(("Changed bridge phase", "Changed hidden load")):
        panel.annotate(label, (held[0, i].real, held[0, i].imag), xytext=(5, 3),
                       textcoords="offset points", fontsize=8, color=ORANGE)
    panel.set(title="3D PEC · held complex residual", xlabel=r"$10^3\,\mathrm{Re}(\widehat W-W)$",
              ylabel=r"$10^3\,\mathrm{Im}(\widehat W-W)$")
    panel.autoscale()
    panel.margins(x=0.42, y=0.26)
    panel.legend(frameon=False, fontsize=8.5)

    for ax in axes:
        ax.title.set_fontweight("bold")
        _style(ax)
    fig.savefig(out / "held_wave_branches.png", dpi=180, facecolor="white")
    plt.close(fig)


def field_figure(out, inputs):
    archive = inputs / "vector_fields.npz"
    if not archive.exists():
        return
    with np.load(archive) as data:
        ids = data["ids"].tolist()
        minus = _case(ids, "pec_near_minus")
        plus = _case(ids, "pec_near_plus")
        n = int(data["n"])
        shape = (n, n, n)
        points = data["cell_centers"].reshape(shape + (3,))
        mask = data["support_mask"].reshape(shape)
        fields = data["bridge_e"][[minus, plus], 1].reshape((2,) + shape + (3,))
    planes = [(0, "yz", 1, 2), (1, "xz", 0, 2), (2, "xy", 0, 1)]
    magnitude = np.where(mask, np.linalg.norm(fields[1], axis=-1), np.nan)
    error = np.where(mask, np.linalg.norm(fields[0] - fields[1], axis=-1), np.nan)
    vmax = max(np.nanmax(magnitude), np.nanmax(error))
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.55), layout="constrained")
    for col, (axis, label, x, y) in enumerate(planes):
        cut = tuple(n // 2 if i == axis else slice(None) for i in range(3))
        coords = points[cut]
        xgrid, ygrid = coords[..., x], coords[..., y]
        for row, field in enumerate((magnitude, error)):
            ax = axes[row, col]
            pcm = ax.pcolormesh(xgrid, ygrid, field[cut], shading="nearest", cmap="viridis",
                                vmin=0, vmax=vmax)
            ax.set_aspect("equal", adjustable="box")
            ax.set(xlabel=f'{"xyz"[x]}/λ', ylabel=f'{"xyz"[y]}/λ')
            ax.set_title(("Loaded |E+| · " if row == 0 else "Wrong sign |E−−E+| · ") + label)
    fig.colorbar(pcm, ax=axes, shrink=0.80, label="Electric field, normalized Vp = 1")
    fig.suptitle("Near PEC, finite apertures and the passive mixed bridge", fontweight="bold")
    fig.savefig(out / "loaded_vector_fields.png", dpi=180, facecolor="white")
    plt.close(fig)


def te_figure(out, inputs):
    summary = inputs / "te_shrink_summary.json"
    fields = inputs / "te_field_cases.npz"
    if not (summary.exists() and fields.exists()):
        return
    data = json.loads(summary.read_text(encoding="utf-8"))
    size = np.asarray(data["scales"])
    def magnitude(name, finest=False):
        values = np.asarray(data[name])
        return np.linalg.norm(values[-1] if finest else values, axis=-1)

    fig, axes = plt.subplots(1, 3, figsize=(13.15, 4.12), layout="constrained")
    ax = axes[0]
    ax.plot(size, magnitude("odd_per_area_hz"), marker="s", color=MUTED, label="Independent Hz flux solve")
    ax.plot(size, magnitude("odd_per_area_full", True), marker="o", color=TEAL, label="Full vector")
    ax.plot(size, magnitude("odd_per_area_no_longitudinal", True), marker="D", color=ORANGE,
            label="Longitudinal term removed")
    static = magnitude("center_quasistatic_odd_per_area", True)
    ax.axhline(static, color=VIOLET, linestyle="--", label="Local polarization tensor")
    ax.set(xlabel="Linear size relative to original ellipse", ylabel=r"$|\Delta Z_{qp}^{\rm odd}|/$ area",
           title="Finite-aperture TE · shrink test", xticks=size, ylim=(0, 0.235))
    ax.legend(frameon=False, loc="upper left", fontsize=8.1)
    _style(ax)
    with np.load(fields) as saved:
        x, y = saved["x_cells"], saved["y_cells"]
        e = saved["e_loaded"][:2] / saved["v_loaded"][:2, 0, None, None, None]
        target = saved["fraction"][:2]
    extent = (target[0] + target[1]) > 0
    ix, iy = np.where(extent)
    cut = (
        slice(max(0, min(ix) - 9), min(len(x), max(ix) + 10)),
        slice(max(0, min(iy) - 9), min(len(y), max(iy) + 10)),
    )
    grid_x, grid_y = x[cut[0]], y[cut[1]]
    field = np.linalg.norm(e[1][:, cut[0], cut[1]], axis=0)
    error = np.linalg.norm((e[0] - e[1])[:, cut[0], cut[1]], axis=0)
    vmax = max(np.max(field), np.max(error))
    for panel, measured, title in zip(
        axes[1:], (field, error), ("Loaded TE |E+|", "Wrong sign |E−−E+|"),
    ):
        image = panel.pcolormesh(grid_x, grid_y, measured.T, cmap="viridis",
                                 shading="nearest", vmin=0, vmax=vmax)
        panel.contour(grid_x, grid_y, target[1][cut].T, levels=[0.5],
                      colors=["#ff9e5e"], linewidths=[1.3])
        panel.set(xlabel="x/λ", ylabel="y/λ", title=title)
        panel.set_aspect("equal", adjustable="box")
    for ax in axes:
        ax.title.set_fontweight("bold")
    fig.colorbar(image, ax=axes[1:], shrink=0.82, label="Electric field, normalized Vp = 1")
    fig.savefig(out / "te_depolarization_and_field.png", dpi=180, facecolor="white")
    plt.close(fig)


def create_figures(out, inputs):
    waveform_figure(out)
    field_figure(out, inputs)
    te_figure(out, inputs)
