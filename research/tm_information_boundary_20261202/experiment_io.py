"""Dataset roles, paired metrics and sealed-run I/O."""
from __future__ import annotations

from dataclasses import dataclass
import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from physics import TMOperator
from specimens import render


HERE = Path(__file__).resolve().parent
ARTIFACT = HERE.parents[1] / ".artifacts/tm_information_boundary_20261202"
SIZES = (1.0, 2.5, 4.0, 6.0)
APERTURES = (360, 180, 90)
NOISES = (1, 10, 25)
SPECIMENS = ("tm01", "tm02", "tm03", "tm04")
REGIONS = ("strong", "weak", "cavity", "background")


def prefix(specimen, size):
    return f"{specimen}__d{float(size)}".replace(".", "p")


def obs_id(specimen, size, aperture, noise):
    return f"{prefix(specimen, size)}__a{aperture}__n{noise:02d}"


def unpack_id(identifier):
    specimen, size, aperture, noise = identifier.split("__")
    return specimen, float(size[1:].replace("p", ".")), int(aperture[1:]), int(noise[1:])


@dataclass(frozen=True)
class Observation:
    id: str
    y: np.ndarray
    tx: np.ndarray
    rx: np.ndarray
    width: float
    k: float
    radius_rx: float
    loss: float
    noise_radius: float
    sigma: float
    inverse_side: int
    inverse_quadrature: str
    receiver_order: int

    def op(self, side=None, tx=None, rx=None, **kwargs):
        tx = self.tx if tx is None else tx
        rx = self.rx if rx is None else rx
        kwargs.setdefault("quadrature", self.inverse_quadrature)
        kwargs.setdefault("receiver_order", self.receiver_order)
        return TMOperator(side or self.inverse_side, self.width, self.k, tx, rx, self.radius_rx, self.loss, **kwargs)


def load_observation(artifact, identifier):
    with np.load(artifact / "online" / f"{identifier}.npz") as r:
        return Observation(
            identifier, r["Y"], r["tx_angles"], r["rx_angles"], float(r["width"]),
            float(r["k"]), float(r["rx_radius"]), float(r["loss"]), float(r["radius"]),
            float(r["sigma"]), int(r["inverse_side"]), str(r["inverse_quadrature"].item()),
            int(r["receiver_order"]) if "receiver_order" in r else 4,
        )


def angular_indices(master, active):
    idx = np.argmin(np.abs(master[:, None] - active[None, :]), axis=0)
    if not np.allclose(master[idx], active, rtol=0, atol=1e-12):
        raise ValueError("Port positions differ from the sealed master acquisition")
    return idx


def truth_from_id(identifier, side):
    return render(unpack_id(identifier)[0], side)


def material_metrics(material, truth):
    delta = np.asarray(material).reshape(truth.m.shape) - truth.m
    metrics = {
        "relative_l2": float(np.linalg.norm(delta) / np.linalg.norm(truth.m)),
        "material_rms": float(np.sqrt(np.mean(delta**2))),
        "peak": float(np.max(material)),
    }
    for region in REGIONS:
        w = getattr(truth, region)
        metrics[f"{region}_rms"] = float(np.sqrt(np.sum(w * delta**2) / w.sum())) if w.any() else None
        metrics[f"{region}_bias"] = float(np.sum(w * delta) / w.sum()) if w.any() else None
    return metrics


def passes_material(metrics):
    thresholds = {"relative_l2": .35, "strong_rms": .40, "weak_rms": .20,
                  "cavity_rms": .20, "background_rms": .15}
    return all(metrics[key] is None or metrics[key] <= threshold for key, threshold in thresholds.items())


def relative(z, reference):
    return float(np.linalg.norm(z) / max(np.linalg.norm(reference), np.finfo(float).tiny))


def score_endpoint(m, data, truth, observation, y_clean, model_misfit):
    row = material_metrics(m, truth)
    row.update(
        rel_y_fit=relative(data-observation.y, observation.y),
        rel_clean_fit=relative(data-y_clean, y_clean),
        residual_over_noise=float(np.linalg.norm(data-observation.y) / observation.noise_radius),
        truth_grid_floor_over_noise=model_misfit/observation.noise_radius,
        residual_over_noise_and_grid=float(np.linalg.norm(data-observation.y) /
                                           (observation.noise_radius + model_misfit)),
    )
    row["pass_material"] = passes_material(row)
    row["pass_data"] = row["residual_over_noise_and_grid"] <= 1.01
    row["pass_joint"] = bool(row["pass_material"] and row["pass_data"])
    return row


def _atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        writer(pending)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def save_arrays(path, **arrays):
    def write(temp):
        with temp.open("wb") as f:
            np.savez_compressed(f, **arrays)
    _atomic(path, write)


def save_record(path, record):
    def write(temp):
        temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _atomic(path, write)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    def write(temp):
        with temp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    _atomic(path, write)
