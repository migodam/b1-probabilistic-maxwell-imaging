"""Offline original-frequency port scores for sealed fixed-material predictions."""
from __future__ import annotations

from collections import Counter
import os
from time import perf_counter, process_time

import numpy as np

import part1_io  # Put the frozen TAP operator and observation modules on sys.path.
import campaign_inputs as archive
from cpu_reference import PhysicalAudit


STATE_RTOL = 5e-8


def _fixed_material(case, chi):
    material = np.asarray(chi)
    if np.iscomplexobj(material):
        raise ValueError("Held-out scoring expects the fixed real contrast")
    material = np.asarray(material, dtype=np.float64).reshape(-1)
    if (material.shape != (case.n,) or not np.isfinite(material).all()
            or np.any(material < case.lower) or np.any(material > case.upper)):
        raise ValueError("Fixed contrast must be finite and within the original material box")
    return material


def _exact_current(case, material, incident, counts):
    """Solve the original VIE by a single double-precision LU for all RHS."""
    start = perf_counter()
    incident = np.asarray(incident, dtype=np.complex128)
    if incident.ndim != 2 or incident.shape[0] != case.n or incident.shape[1] < 1:
        raise ValueError("Held-out incident fields must have one column per source on the inverse grid")
    if not np.isfinite(incident).all():
        raise ValueError("Held-out incident fields must be finite")
    green = case.green(0., counts)
    rhs = material[:, None] * incident
    active = np.flatnonzero(material)
    solver = PhysicalAudit(case, green, counts)
    counts["physical_audits"] += 1
    counts["physical_RHS"] += incident.shape[1]
    if len(active):
        current = solver.direct(material, rhs, active)
        counts["LU_RHS"] += incident.shape[1]
    else:
        current = np.zeros_like(rhs)
    defect = current - material[:, None] * green.apply(current) - rhs
    absolute = np.linalg.norm(defect, axis=0)
    rhs_norm = np.linalg.norm(rhs, axis=0)
    relative = absolute / np.where(rhs_norm > 0., rhs_norm, 1.)
    if not np.isfinite(relative).all() or np.any(relative > STATE_RTOL):
        raise ValueError(f"Offline Maxwell solve for {case.id} has state residual {relative.max():g}")
    return current, absolute, relative, perf_counter() - start


def _relative_field(prediction, observed, mask):
    reference = observed[mask]
    denom = np.linalg.norm(reference)
    if not np.isfinite(denom) or denom <= 0.:
        raise ValueError("Held-out field score requires finite, nonzero observed-channel energy")
    score = float(np.linalg.norm(prediction[mask] - reference) / denom)
    if not np.isfinite(score):
        raise ValueError("Nonfinite held-out prediction")
    return score


def _shared_incident(splits):
    """Gather each physical source once, preserving each split's column order."""
    model = next(iter(splits.values()))
    columns = {}
    incident = []
    split_indices = {}
    for name, case in splits.items():
        if (case.shape != model.shape or case.k0 != model.k0
                or not np.array_equal(case.centers, model.centers)
                or not np.array_equal(case._kernel0, model._kernel0)):
            raise ValueError("Fresnel splits disagree on the original discretization")
        indices = []
        for source_id, field in zip(case.source_ids, case.B.T, strict=True):
            source_id = int(source_id)
            if source_id not in columns:
                columns[source_id] = len(incident)
                incident.append(field)
            index = columns[source_id]
            if not np.array_equal(incident[index], field):
                raise ValueError(f"Fresnel splits disagree on the calibration of source {source_id}")
            indices.append(index)
        split_indices[name] = np.asarray(indices, dtype=np.intp)
    return model, np.column_stack(incident), split_indices


def _original_source_mask(train, held):
    """Apply the TAP campaign's unordered physical-port orbit for original F05."""
    nt = max(np.max(train.source_ids), np.max(held.source_ids)) + 1

    def edges(case):
        tx = (case.source_ids * 360 // nt)[None, :]
        rx = case.receiver_ids[:, None]
        return np.minimum(tx, rx) * 360 + np.maximum(tx, rx)

    return held.mask & ~np.isin(edges(held), edges(train)[train.mask])


def score_measured(key, chi):
    """Return Fresnel metrics and derived arrays, including only predicted fields."""
    started, cpu_started = perf_counter(), process_time()
    original = key in archive.FRESNEL_2005_IDS
    if not original and key not in archive.FRESNEL_2001_IDS + archive.FRESNEL_2005_BALANCED_IDS:
        raise ValueError(f"Unknown Part 1 Fresnel observation: {key}")
    names = ("source",) if original else ("source", "receiver")
    restored = os.environ.get("VA_PART1_FRESNEL_RESTORED")
    if restored:
        from fresnel_restore.offline import load_measured

        train, splits = load_measured(restored, key, names)
    else:
        train = archive.load_case(key) if original else None
        splits = {name: archive.load_heldout(key, name) for name in names}
    model, B, indices = _shared_incident(splits)
    material = _fixed_material(model, chi)
    counts = Counter()
    J, absolute, relative, solve_wall = _exact_current(model, material, B, counts)
    metrics, arrays = {}, {}
    for name, case in splits.items():
        start = perf_counter()
        cols = indices[name]
        prediction = np.where(case.mask, case.S @ J[:, cols], 0.)
        counts["receiver_forward_RHS"] += len(cols)
        metrics.update({f"held_{name}_res": _relative_field(prediction, case.Y, case.mask),
                        f"held_{name}_channels": int(case.mask.sum()),
                        f"held_{name}_state_res": float(relative[cols].max())})
        arrays.update({f"{name}_pred": prediction, f"{name}_mask": case.mask,
                       f"{name}_source_ids": case.source_ids, f"{name}_receiver_ids": case.receiver_ids,
                       f"{name}_state_absolute_residual": absolute[cols],
                       f"{name}_state_relative_residual": relative[cols]})
        if original:
            keep = _original_source_mask(train, case)
            metrics["held_source_reciprocal_res"] = _relative_field(prediction, case.Y, keep)
            metrics["held_source_reciprocal_channels"] = int(keep.sum())
            arrays["source_reciprocal_mask"] = keep
        metrics[f"held_{name}_offline_wall_s"] = perf_counter() - start
    metrics.update(
        held_source_primary=metrics["held_source_reciprocal_res" if original else "held_source_res"],
        held_source_primary_channels=metrics["held_source_reciprocal_channels" if original else "held_source_channels"],
        held_exact_solve_wall_s=solve_wall,
        held_offline_wall_s=perf_counter() - started,
        held_offline_CPU_s=process_time() - cpu_started,
        held_offline_LU=counts["LU"],
        held_offline_LU_RHS=counts["LU_RHS"],
        held_offline_exact_RHS=counts["physical_RHS"],
    )
    return metrics, arrays


def score_generated(case, chi, sealed_npz_path):
    """Score the fine-grid field on the independently placed unseen ports."""
    started, cpu_started = perf_counter(), process_time()
    material = _fixed_material(case, chi)
    with np.load(sealed_npz_path, allow_pickle=False) as sealed:
        S, B, observed = (sealed[field] for field in ("held_s", "held_b", "held_y"))
        arrays = {field: sealed[field] for field in ("held_tx_angles", "held_rx_angles") if field in sealed.files}
    if (S.ndim != 2 or B.ndim != 2 or S.shape[1] != case.n
            or observed.shape != (S.shape[0], B.shape[1]) or not np.isfinite(S).all()):
        raise ValueError("Independent synthetic ports must match the original inverse grid and each other")
    counts = Counter()
    J, absolute, relative, solve_wall = _exact_current(case, material, B, counts)
    prediction = S @ J
    mask = np.ones(observed.shape, dtype=bool)
    arrays.update(held_pred=prediction, held_mask=mask,
                  held_source_ids=np.arange(prediction.shape[1], dtype=np.int64),
                  held_receiver_ids=np.arange(prediction.shape[0], dtype=np.int64),
                  held_state_absolute_residual=absolute, held_state_relative_residual=relative)
    error = _relative_field(prediction, observed, mask)
    metrics = dict(held_field_res=error, held_field_channels=int(mask.sum()),
                   held_field_state_res=float(relative.max()), held_exact_solve_wall_s=solve_wall,
                   held_offline_wall_s=perf_counter() - started, held_offline_CPU_s=process_time() - cpu_started,
                   held_offline_LU=counts["LU"], held_offline_LU_RHS=counts["LU_RHS"],
                   held_offline_exact_RHS=counts["physical_RHS"])
    return metrics, arrays
