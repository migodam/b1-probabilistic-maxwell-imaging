"""Plot predeclared Track 3 confirmation anchors after scoring the sealed run."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from inputs_track3 import FRESH_IDS, FRESNEL_IDS, LARGE_IDS, load_online, tap
from offline_track3 import load_offline
from plot_track3 import Frame, _blank, _caption, _finite_amplitude, _panel_values, _sha256, _trajectory, plt
from seal_track3 import verify

D_METHODS = ("d_margin", "d_amplitude")
CONTROLS = ("hard_cie", "soft_cie", "nie", "som", "dbim")
METHOD_LABELS = dict(zip((*D_METHODS, *CONTROLS),
                         ("D1", "D2", "Hard-CIE", "Soft-CIE", "NIE", "SOM", "DBIM"), strict=True))
ANCHORS = {
    "fresh": tuple((FRESH_IDS[i], f"Fresh {i:03}") for i in (0, 5, 10)),
    "large": ((LARGE_IDS[0], "6λ · 0000"),
              (next(key for key in LARGE_IDS if key.endswith("__8l")), "8λ · 0005")),
    "fresnel": (("fresnel_2001_twodielTM_8f_2GHz__continuous", "2001 · Twin dielectric · 2 GHz"),
                ("fresnel_2005_FoamTwinDielTM_8GHz__continuous", "2005 · Foam twin · 8 GHz")),
    "history": (("r13_fresh_0010__paired_full", "R13 0010 · D1 lowest material NRMSE"),
                ("s2d_017__pw180_10x20", "SRAP 017 · D1 highest material NRMSE")),
}
ROSTERS = {"fresh": FRESH_IDS, "large": LARGE_IDS, "fresnel": FRESNEL_IDS,
           "history": tap.PAIRED_APERTURE_IDS}


@dataclass(frozen=True)
class Anchor:
    key: str
    label: str
    case: object
    reference: object
    arms: dict
    statuses: dict


def _save_figure(figure, out, name):
    for extension in ("png", "pdf"):
        figure.savefig(out/f"{name}.{extension}", dpi=220, bbox_inches="tight", pad_inches=.09)
    plt.close(figure)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _completed_panel(panel, run, scored):
    """Verify the online and offline ledgers before any acquisition reference opens."""
    if not (run/"ONLINE_SEAL.json").is_file():
        raise ValueError("The formal panel requires an existing ONLINE_SEAL.json")
    manifest = _json(run/"RUN.json")
    if (manifest["phase"] != "main" or manifest["panel"] != panel
            or tuple(manifest["object_ids"]) != ROSTERS[panel] or not manifest.get("finished")
            or not set(D_METHODS + CONTROLS).issubset(manifest["methods"])):
        raise ValueError("The online manifest does not describe the complete formal panel")
    expected = set(product(manifest["object_ids"], manifest["methods"]))
    completion = _json(scored/"OFFLINE_COST.json")
    with (scored/"scores.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    scores = {(row["id"], row["method"]): row for row in rows}
    if (len(rows) != len(expected) or set(scores) != expected
            or completion["expected"] != len(expected)
            or set(completion["costs"]) | set(completion["errors"]) != set(manifest["object_ids"])):
        raise ValueError("The completed score ledger does not cover every planned arm and observation")
    seal = verify(run)
    if seal["schema"] != "track3_online_seal_v1" or seal["finished"] != manifest["finished"]:
        raise ValueError("The online seal does not describe this formal panel")
    return manifest, scores, seal


def _collect(run, anchors, methods, side=None, seal=None):
    items = []
    for key, label in anchors:
        arms, statuses = {}, {}
        for method in methods:
            frames, status = _trajectory(run, key, method)
            if seal is not None:
                prefix = f"{key}__{method}"
                files = seal["artifact_sha256"]
                if status == "No run record":
                    if prefix not in seal["missing_arm_records"]:
                        raise ValueError(f"{prefix}: missing outcome absent from the online seal")
                elif f"{prefix}.json" not in files:
                    raise ValueError(f"{prefix}: receipt absent from the online seal")
                if frames[-1] is not None and f"{prefix}.npz" not in files:
                    raise ValueError(f"{prefix}: selected trajectory absent from the online seal")
            arms[method], statuses[method] = frames, status
        try:
            case, = load_online(key, side=side)
            reference = load_offline(key, side=side)
        except (FileNotFoundError, KeyError):
            if any(status == "selected" for status in statuses.values()):
                raise
            case, reference = None, None
        items.append(Anchor(key, label, case, reference, arms, statuses))
    return items


def _material_columns(panel, methods):
    if panel == "fresh":
        return [(f"{METHOD_LABELS.get(m, m)}\n{title}", m, stage)
                for m in methods for stage, title in ((1, "Hole or core"), (2, "Interface edit"), (3, "Endpoint"))]
    return [(METHOD_LABELS.get(m, m), m, 3) for m in methods]


def _status_for_frame(anchor, method, stage):
    if method is None:
        return "No pixel reference" if anchor.reference is not None else "Reference unavailable"
    status = anchor.statuses[method]
    if status == "selected" and stage in (1, 2):
        return "No accepted edit"
    return status if status != "selected" else "State unavailable"


def draw_material(anchors, panel, methods, out):
    columns = [("Shared\ncompensation", None, 0), *_material_columns(panel, methods),
               ("Material\nreference", None, 4)]
    figure, axes = plt.subplots(len(anchors), len(columns), figsize=(14.2, 2.8*len(anchors)),
                                layout="constrained", squeeze=False)
    title = "Sealed material trajectories" if panel == "fresh" else "Sealed material endpoints"
    figure.suptitle(title, fontsize=16, fontweight="bold")
    records = {}
    for row, anchor in enumerate(anchors):
        seeds = [frames[0] for frames in anchor.arms.values() if frames[0] is not None]
        seeds_agree = all(np.array_equal(frame.image, seeds[0].image) for frame in seeds[1:])
        if not seeds:
            seed_note = "Seed unavailable"
        elif len(seeds) == 1 and len(methods) > 1:
            seed_note = "Only one seed recorded"
        else:
            seed_note = "Compensation endpoints differ"
        common = seeds[0] if len(seeds) >= min(2, len(methods)) and seeds_agree else None
        reference = None if anchor.reference is None else anchor.reference.material
        truth = Frame(np.asarray(reference), None, "truth", None) if reference is not None else None
        frames = [common, *(anchor.arms[method][stage] for _, method, stage in columns[1:-1]), truth]
        vmax = max((float(frame.image.max()) for frame in frames if frame is not None), default=0.)
        vmax = max(vmax, np.finfo(float).eps)
        panel_records, last_image = {}, None
        for col, ((label, method, stage), frame) in enumerate(zip(columns, frames, strict=True)):
            axis = axes[row, col]
            if row == 0:
                axis.set_title(label, fontsize=10)
            if frame is None:
                note = seed_note if stage == 0 else _status_for_frame(anchor, method, stage)
                _blank(axis, note.replace("_", " "))
                axis.set_box_aspect(1)
                panel_records[label] = {"status": note}
                continue
            image = _panel_values(frame, anchor.case)
            last_image = axis.imshow(image, origin="lower", vmin=0., vmax=vmax, cmap="viridis",
                                    interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if frame.index is not None:
                axis.set_xlabel(_caption(frame).replace(" · train ", "\ntrain "), fontsize=8)
            panel_records[label] = {"status": "plotted",
                                    "index": frame.index, "stage": frame.stage, "training": frame.misfit}
        axes[row, 0].set_ylabel(anchor.label, fontsize=9)
        if last_image is not None:
            bar = figure.colorbar(last_image, ax=axes[row].tolist(), fraction=.022, pad=.008)
            bar.set_label("Contrast χ", fontsize=9)
        records[anchor.key] = {"statuses": anchor.statuses, "contrast_limits": [0., vmax], "frames": panel_records}
    _save_figure(figure, out, "confirmation_material")
    return records


def _qualified_port_prediction(anchor, split, method, scored, scores):
    receipt = scores[anchor.key, method]
    frame = anchor.arms[method][-1]
    field = f"hold_{split.split}"
    path = scored/"heldout_predictions"/f"{anchor.key}__{method}.npz"
    if frame is None or receipt["status"] != "selected":
        return None, anchor.statuses[method] if frame is None else receipt["status"]
    if (not receipt.get("training")
            or int(receipt["selected_index"]) != frame.index
            or not np.isclose(float(receipt["training"]), frame.misfit, atol=1e-12, rtol=1e-10)):
        raise ValueError(f"{anchor.key}/{method}: score row does not match the sealed endpoint")
    if receipt.get("numerically_qualified", "").lower() in ("false", "0"):
        return None, "Original audit not qualified"
    if not receipt.get(field) or not path.is_file():
        return None, receipt.get("heldout_error") or "No qualified held-out prediction"
    prefix = split.split
    with np.load(path, allow_pickle=False) as data:
        predicted = data[f"{prefix}_prediction"]
        if (not np.array_equal(data[f"{prefix}_ids_tx"], split.source_ids)
                or not np.array_equal(data[f"{prefix}_ids_rx"], split.receiver_ids)
                or predicted.shape != split.Y.shape):
            raise ValueError(f"{anchor.key}/{method}: independent channel IDs disagree")
    masked = np.ma.array(predicted, mask=~split.mask)
    observed = np.ma.array(split.Y, mask=~split.mask)
    residual = float(np.linalg.norm((masked-observed).compressed()) /
                     max(np.linalg.norm(observed.compressed()), 1.e-30))
    if not np.isclose(residual, float(receipt[field]), atol=1e-12, rtol=1e-10):
        raise ValueError(f"{anchor.key}/{method}: port data disagree with the metric CSV")
    return masked, {"complex_relative_error": residual, "prediction_sha256": _sha256(path)}


def draw_ports(anchors, panel, methods, scored, scores, out):
    split_order = {"fresh": ("source_and_receiver",), "large": ("source",), "fresnel": ("source", "receiver")}
    display_split = {"source_and_receiver": "new Tx and Rx", "source": "new Tx", "receiver": "new Rx"}
    entries = [(anchor, name) for anchor in anchors for name in split_order[panel]]
    columns = ("Observed\nRe", "Observed\nIm",
               *(f"{METHOD_LABELS.get(m, m)}\n{component}" for m in methods for component in ("Re", "Im")),
               *(f"{METHOD_LABELS.get(m, m)}\n|error|" for m in methods))
    figure, axes = plt.subplots(len(entries), len(columns), figsize=(13.6, 2.25*len(entries)+.6),
                                layout="constrained", squeeze=False)
    figure.suptitle("Independent complex port predictions", fontsize=16, fontweight="bold")
    records = {}
    for row, (anchor, split_name) in enumerate(entries):
        for col, title in enumerate(columns):
            if row == 0:
                axes[row, col].set_title(title, fontsize=10)
        axes[row, 0].set_ylabel(f"{anchor.label}\n{display_split[split_name]} · Rx row", fontsize=8)
        reference = anchor.reference
        split = None if reference is None else next((item for item in reference.holdouts if item.split == split_name), None)
        key = f"{anchor.key}/{split_name}"
        if split is None:
            for col, axis in enumerate(axes[row]):
                _blank(axis, "No archived holdout" if col == 0 else "")
            records[key] = {"status": "No archived holdout"}
            continue
        predictions = [_qualified_port_prediction(anchor, split, method, scored, scores) for method in methods]
        observed = np.ma.array(split.Y, mask=~split.mask)
        signed = [observed.real, observed.imag]
        for pred, _ in predictions:
            signed.extend((pred.real, pred.imag) if pred is not None else (None, None))
        errors = [np.abs(pred-observed) if pred is not None else None for pred, _ in predictions]
        signed_scale = _finite_amplitude(*(array for array in signed if array is not None))
        error_scale = _finite_amplitude(*(array for array in errors if array is not None))
        images = []
        for col, matrix in enumerate((*signed, *errors)):
            axis = axes[row, col]
            error_col = col >= len(signed)
            if matrix is None:
                j = col-len(signed) if error_col else (col-2)//2
                status = predictions[j][1]
                _blank(axis, str(status).replace("_", " "))
                images.append(None)
                continue
            limit = error_scale if error_col else signed_scale
            cmap = plt.get_cmap("magma" if error_col else "RdBu_r").with_extremes(bad="#e5e8ea")
            images.append(axis.imshow(matrix, origin="lower", cmap=cmap,
                                      vmin=0. if error_col else -limit, vmax=limit, aspect="auto",
                                      interpolation="nearest"))
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            axis.tick_params(labelsize=7)
            if row == len(entries)-1:
                axis.set_xlabel("Holdout source column", fontsize=8)
            if error_col:
                error = predictions[col-len(signed)][1]["complex_relative_error"]
                axis.set_xlabel(f"Relative error {error:.3f}", fontsize=8)
        for start, stop in ((0, len(signed)), (len(signed), len(columns))):
            representative = next((image for image in images[start:stop] if image is not None), None)
            if representative is not None:
                figure.colorbar(representative, ax=axes[row, start:stop].tolist(), fraction=.025,
                                pad=.012, format="%.2g")
        records[key] = {"channels": int(split.mask.sum()), "signed_scale": [-signed_scale, signed_scale],
                        "absolute_error_scale": [0., error_scale],
                        "prediction": {method: detail for method, (_, detail) in zip(methods, predictions, strict=True)}}
    _save_figure(figure, out, "confirmation_unseen_ports")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=tuple(ANCHORS))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest, scores, seal = _completed_panel(args.panel, args.run, args.scored)
        methods = D_METHODS if args.panel == "fresh" else (*D_METHODS, *CONTROLS)
        anchors = _collect(args.run, ANCHORS[args.panel], methods, manifest["side"], seal)
        args.out.mkdir(parents=True, exist_ok=True)
        report = {"panel": args.panel, "run": str(args.run.resolve()), "scored": str(args.scored.resolve()),
                  "online_seal_sha256": _sha256(args.run/"ONLINE_SEAL.json"),
                  "scores_sha256": _sha256(args.scored/"scores.csv"),
                  "offline_cost_sha256": _sha256(args.scored/"OFFLINE_COST.json"),
                  "material": draw_material(anchors, args.panel, methods, args.out)}
        if args.panel != "history":
            report["unseen_ports"] = draw_ports(anchors, args.panel, D_METHODS, args.scored, scores, args.out)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    (args.out/"FIGURE_SOURCES.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
