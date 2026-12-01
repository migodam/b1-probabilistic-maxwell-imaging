"""Render predeclared historical material trajectories and separate unseen-port figures."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from inputs_track3 import load_online
from offline_track3 import load_offline

PANEL = {
    "va1_hold_005__full10": "005 · closed double ring",
    "va1_hold_016__full10": "016 · open cavity",
    "r13_fresh_0021": "R13 0021 · sparse dual body",
}
METHOD_LABELS = {"a_td": "Topology and boundary edits", "d_block": "Finite-block response",
                 "d_margin": "Finite-block response with noise margin",
                 "d_amplitude": "Finite-block response with exact amplitude",
                 "voxel": "Continuous material updates"}
STAGE_TITLES = ("Shared compensated seed", "First accepted hole or core",
                "First accepted boundary edit", "Online-selected endpoint", "Material reference")


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    index: int | None
    stage: str
    misfit: float | None


def _is_nucleation(label):
    return any(name in label for name in ("nucleate_hole", "nucleate_core"))


def _is_boundary(label):
    return any(name in label for name in ("shape_erode", "shape_dilate"))


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _trajectory(run, key, method):
    stem = run / f"{key}__{method}"
    receipt_path, state_path = stem.with_suffix(".json"), stem.with_suffix(".npz")
    if not receipt_path.is_file():
        return (None,) * 4, "No run record"
    receipt = json.loads(receipt_path.read_text())
    if receipt["status"] != "selected" or receipt["selected_index"] is None or not state_path.is_file():
        return (None,) * 4, str(receipt["status"])
    by_index = {row["index"]: row for row in receipt["rows"]}
    with np.load(state_path, allow_pickle=False) as archive:
        indices = archive["incumbent_indices"]
        material_history = archive["material_history"]
        endpoint = archive["material"]
    if (indices.size != len(material_history) or not indices.size
            or np.any(np.diff(indices) <= 0) or int(indices[-1]) != receipt["selected_index"]
            or not np.array_equal(material_history[-1], endpoint)):
        raise ValueError(f"{key}/{method}: selected receipt and archive trajectory disagree")
    states = []
    for index, material in zip(indices, material_history, strict=True):
        row = by_index[int(index)]
        if row["status"] != "qualified" or not row.get("incumbent"):
            raise ValueError(f"{key}/{method}: saved frame {index} lacks original audit or selection")
        states.append(Frame(material, int(index), row["stage"], row["misfit"]))
    initial = next((state for state in reversed(states) if state.stage.startswith("compensation_")), None)
    nucleation = next((state for state in states if _is_nucleation(state.stage)), None)
    boundary = next((state for state in states if _is_boundary(state.stage)), None)
    return (initial, nucleation, boundary, states[-1]), receipt["status"]


def _panel_values(frame, case):
    table = frame.image.reshape(case.shape)
    grid = case.centers.reshape((*case.shape, 2))
    if abs(grid[0, 1, 1]-grid[0, 0, 1]) > abs(grid[0, 1, 0]-grid[0, 0, 0]):
        table, grid = table.T, grid.transpose(1, 0, 2)
    if grid[0, -1, 0] < grid[0, 0, 0]:
        table = table[:, ::-1]
    if grid[-1, 0, 1] < grid[0, 0, 1]:
        table = table[::-1]
    return table


def _blank(axis, text):
    axis.set_facecolor("#f2f4f5")
    axis.text(.5, .5, text, transform=axis.transAxes, ha="center", va="center",
              color="#53606a", fontsize=9, wrap=True)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _caption(frame):
    token = frame.stage
    if token.endswith("nucleate_hole"):
        detail = "Hole"
    elif token.endswith("nucleate_core"):
        detail = "New core"
    elif token.endswith("shape_erode"):
        detail = "Erosion"
    elif token.endswith("shape_dilate"):
        detail = "Dilation"
    else:
        detail = ""
    prefix = f"{detail} · " if detail else ""
    return f"{prefix}audit {frame.index} · train {frame.misfit:.3f}"


def _save(figure, out, name):
    for extension in ("png", "pdf"):
        figure.savefig(out/f"{name}.{extension}", dpi=220)
    plt.close(figure)


def plot_material(run, method, out):
    figure, axes = plt.subplots(len(PANEL), 5, figsize=(12.4, 7.4), layout="constrained", squeeze=False)
    figure.suptitle(f"Material trajectories · {METHOD_LABELS.get(method, method)}",
                    fontsize=16, fontweight="bold")
    records = {}
    for row, (key, title) in enumerate(PANEL.items()):
        case, = load_online(key)
        reference = load_offline(key)
        stages, status = _trajectory(run, key, method)
        truth = Frame(np.asarray(reference.material), None, "truth", None)
        frames = (*stages, truth)
        limit = float(max(np.max(frame.image) for frame in frames if frame is not None))
        normalization = Normalize(0., limit)
        has_image = None
        for col, (axis, frame) in enumerate(zip(axes[row], frames, strict=True)):
            if row == 0:
                axis.set_title(STAGE_TITLES[col], fontsize=10, pad=8)
            if frame is None:
                text = "No accepted edit" if status == "selected" and col in (1, 2) else "Stage unavailable"
                _blank(axis, text)
                axis.set_box_aspect(1)
                continue
            pixels = _panel_values(frame, case)
            has_image = axis.imshow(pixels, origin="lower", cmap="viridis", norm=normalization,
                                    interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if frame.index is not None:
                axis.set_xlabel(_caption(frame), fontsize=9)
        axes[row, 0].set_ylabel(title, fontsize=10, labelpad=11)
        bar = figure.colorbar(has_image, ax=axes[row].tolist(), fraction=.022, pad=.012)
        bar.set_label("Contrast χ")
        stem = run / f"{key}__{method}"
        files = {name: _sha256(path) for name, path in
                 (("receipt_sha256", stem.with_suffix(".json")),
                  ("state_sha256", stem.with_suffix(".npz"))) if path.is_file()}
        records[key] = {"method": method, "status": status, "inverse_shape": list(case.shape),
                        "reference_object_id": reference.object_id, **files,
                        "color_limits": [0., limit],
                        "frames": {STAGE_TITLES[col]: None if frame is None else
                                   {"index": frame.index, "stage": frame.stage, "training": frame.misfit}
                                   for col, frame in enumerate(frames)}}
    _save(figure, out, "carving_evolution")
    return records


def _finite_amplitude(*matrices):
    values = [float(np.max(np.abs(array.compressed()))) for array in matrices if array.count()]
    return max((*values, np.finfo(float).eps))


def plot_ports(scored, method, material_records, out):
    scores_path = scored / "scores.csv"
    with scores_path.open(newline="", encoding="utf-8") as stream:
        score_rows = {row["id"]: row for row in csv.DictReader(stream) if row["method"] == method}
    figure, axes = plt.subplots(len(PANEL), 5, figsize=(12.4, 5.7), layout="constrained", squeeze=False)
    figure.suptitle(f"Independent unseen complex ports · {METHOD_LABELS.get(method, method)}",
                    fontsize=16, fontweight="bold")
    records = {}
    for row, (key, title) in enumerate(PANEL.items()):
        reference = load_offline(key)
        for col, axis in enumerate(axes[row]):
            if row == 0:
                axis.set_title(("Observed Re", "Predicted Re", "Observed Im", "Predicted Im",
                                "|Prediction − observation|")[col], fontsize=10, pad=8)
        axes[row, 0].set_ylabel(title, fontsize=10, labelpad=11)
        path = scored/"heldout_predictions"/f"{key}__{method}.npz"
        if not reference.holdouts or not path.is_file():
            text = "No independent ports archived" if not reference.holdouts else "No qualified held-out prediction"
            axes[row, 0].set_ylabel(title.split(" · ", 1)[0], fontsize=9, labelpad=11)
            for col, axis in enumerate(axes[row]):
                _blank(axis, text if col == 2 else "")
            records[key] = {"status": text}
            continue
        endpoint = material_records[key]["frames"][STAGE_TITLES[3]]
        score = score_rows.get(key, {})
        if (endpoint is None or score.get("status") != "selected"
                or int(score["selected_index"]) != endpoint["index"]
                or not np.isclose(float(score["training"]), endpoint["training"], rtol=1e-10, atol=1e-12)):
            raise ValueError(f"{key}/{method}: scoring row does not identify the plotted online endpoint")
        holdout = next(item for item in reference.holdouts if item.split == "source_and_receiver")
        split = holdout.split
        with np.load(path, allow_pickle=False) as raw:
            predicted = raw[f"{split}_prediction"]
            if (not np.array_equal(raw[f"{split}_ids_tx"], holdout.source_ids)
                    or not np.array_equal(raw[f"{split}_ids_rx"], holdout.receiver_ids)
                    or predicted.shape != holdout.Y.shape):
                raise ValueError(f"{key}/{method}: held-out physical channel identities disagree")
        observed = np.ma.array(holdout.Y, mask=~holdout.mask)
        predicted = np.ma.array(predicted, mask=~holdout.mask)
        panels = observed.real, predicted.real, observed.imag, predicted.imag, np.abs(predicted-observed)
        units, error = _finite_amplitude(*panels[:4]), _finite_amplitude(panels[-1])
        for col, (axis, matrix) in enumerate(zip(axes[row], panels, strict=True)):
            limit = error if col == 4 else units
            image = axis.imshow(matrix, origin="lower", cmap="magma" if col == 4 else "RdBu_r",
                                vmin=0. if col == 4 else -limit, vmax=limit, aspect="auto",
                                interpolation="nearest")
            if col == 4:
                figure.colorbar(image, ax=axis, fraction=.075, pad=.025, format="%.2g")
            if col == 3:
                figure.colorbar(image, ax=axes[row, :4].tolist(), fraction=.016, pad=.01, format="%.2g")
            if col == 2:
                axis.set_xlabel("Unseen source index")
            if col == 0:
                axis.set_ylabel(f"{title}\nUnseen receiver index", fontsize=9)
        resid = float(np.linalg.norm((predicted-observed).compressed()) / np.linalg.norm(observed.compressed()))
        axes[row, 4].set_xlabel(f"Relative complex residual {resid:.3f}", fontsize=9)
        if not np.isclose(resid, float(score[f"hold_{split}"]), rtol=1e-10, atol=1e-12):
            raise ValueError(f"{key}/{method}: plotted held-out prediction disagrees with scoring row")
        records[key] = {"status": "plotted", "split": split, "channels": int(holdout.mask.sum()),
                        "prediction_sha256": _sha256(path),
                        "relative_complex_field_residual": resid, "complex_scale": [-units, units],
                        "residual_scale": [0., error]}
    _save(figure, out, "unseen_ports")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scored", type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_cfg = json.loads((args.run/"RUN.json").read_text())
    if "finished" not in run_cfg or args.method not in run_cfg["methods"]:
        parser.error("Choose a method from a sealed online run")
    args.out.mkdir(parents=True, exist_ok=True)
    reports = {"method": args.method, "run": str(args.run.resolve()),
               "run_sha256": _sha256(args.run/"RUN.json"),
               "material": plot_material(args.run, args.method, args.out)}
    if args.scored is not None:
        if not (args.scored/"scores.csv").is_file():
            parser.error("Provide the separate sealed scoring output")
        reports["scored"] = str(args.scored.resolve())
        reports["scores_sha256"] = _sha256(args.scored/"scores.csv")
        reports["unseen_ports"] = plot_ports(args.scored, args.method, reports["material"], args.out)
    (args.out/"FIGURE_SOURCES.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
