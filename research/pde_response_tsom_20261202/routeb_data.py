"""Frozen original scalar-TM inputs and explicitly offline Route B diagnostics."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ROUTEB_PROJECT_ROOT", HERE.parents[1])).expanduser().resolve()
ROUTE_A = ROOT / ".artifacts/pcie_fft_tsom_20261202"
PART2 = ROOT / ".artifacts/va_cie_tap_20261201/part2_large_scale_engine"
PCIE_OFFLINE = ROUTE_A / "data/pcie_data_truth.py"
PART2_DATA = PART2 / "dataset_multiband"
MANIFEST_DIR = HERE / "data"
TRAINING_QUEUES = ("austria", "part1", "historical", "fresnel", "part2")
AUSTRIA_IDS = (
    "austria_eps4_400MHz",
    "austria_eps7_400MHz",
    "austria_eps3p5_400MHz_limited180",
)
PART1_IDS = ("va1_hold_005__full10", "va1_hold_011__full10", "va1_hold_016__full10",
             "va1_hold_018__full10")
PART2_DIAGNOSTIC = "part2_main_0012__6l"
DARKROOM_DIAGNOSTIC = "fresnel_2005_FoamTwinDielTM_6GHz__interleaved"
DIAGNOSTIC_IDS = (*AUSTRIA_IDS, *PART1_IDS, PART2_DIAGNOSTIC, DARKROOM_DIAGNOSTIC)


@dataclass(frozen=True)
class Snapshot:
    material: np.ndarray
    archive: str
    receipt: str
    origin: str
    original_side: int
    candidate_index: int
    step: int | None
    paid_wall_s: float
    train_residual: float
    auxiliary_current: np.ndarray | None = None


@dataclass(frozen=True)
class Diagnostic:
    case: object
    material_reference: np.ndarray | None
    material_fine: np.ndarray | None
    early: Snapshot
    warm: Snapshot | None
    warm_2lambda: Snapshot | None
    holdouts: dict
    provenance: dict

    @property
    def early_material(self):
        return self.early.material

    @property
    def early_current(self):
        return self.early.auxiliary_current

    @property
    def warm_material(self):
        return None if self.warm is None else self.warm.material


@dataclass(frozen=True)
class HeldPorts:
    split: str
    S: np.ndarray
    B: np.ndarray
    Y: np.ndarray
    M: np.ndarray
    source_ids: np.ndarray
    receiver_ids: np.ndarray
    Y_noisy: np.ndarray | None = None


@lru_cache(maxsize=None)
def _dataset(name, source):
    source = Path(source)
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _pcie_data():
    # The independent offline adapter deliberately imports the same training adapter.
    if "pcie_data" in sys.modules:
        module = sys.modules["pcie_data"]
        if Path(module.__file__).resolve() != ROUTE_A / "pcie_data.py":
            raise ImportError("The loaded P-CIE adapter is from a different workspace")
        return module
    return _dataset("pcie_data", ROUTE_A / "pcie_data.py")


def _part2_data():
    return _dataset("routeb_part2_multiband", PART2 / "multiband_data.py")


def _relative(path):
    return str(path.relative_to(ROOT))


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _readonly(*arrays):
    for array in arrays:
        array.setflags(write=False)


def _part2_training(case_id, side, frequency):
    pcie, source = _pcie_data(), _part2_data()
    path = PART2_DATA / "online" / f"{case_id}.npz"
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(archive["metadata"].item())
        if manifest["id"] != case_id:
            raise ValueError(f"Wrong Part 2 observation: {path}")
        entry, = [row for row in manifest["bands"] if row["electrical"] == frequency]
    declared = tuple(manifest["coarse_sides"])
    side = declared[0] if side is None else side
    probe_only = case_id == PART2_DIAGNOSTIC and frequency == 6 and side == 48
    if side not in declared and not probe_only:
        raise ValueError(f"Unregistered Part 2 grid {side} for {case_id}")
    centers, radius, roi_mask = source._grid(side)
    if probe_only:
        # Same saved observation, and the original physical port constructor
        # evaluated on a smaller diagnostic grid.
        with np.load(path, allow_pickle=False) as archive:
            stamp = source._stamp(frequency)
            source_ids = archive[stamp + "tx_index"]
            receiver_ids = archive[stamp + "rx_index"]
            Y, M = archive[stamp + "Y"], archive[stamp + "mask"]
        B = source.track.source_matrix(centers, frequency, source.track.angles(source_ids))
        S = source.track.receiver_matrix(centers, side, frequency, source.track.angles(receiver_ids))
        k = 2 * np.pi * frequency / manifest["domain_size"]
    else:
        band = source.load_band(PART2_DATA, case_id, side, frequency)
        source_ids, receiver_ids = band.tx_index, band.rx_index
        B, S, Y, M, k = band.B, band.S, band.Y, band.mask, band.k
    if (M.dtype != np.bool_ or M.shape != Y.shape or not M.any(axis=0).all()
            or np.any(Y[~M] != 0) or not np.isfinite(Y).all()):
        raise ValueError(f"Invalid Part 2 observation and mask for {case_id}")
    kernel = pcie._disk_kernel(centers, side, radius, k)
    initial = np.zeros(side * side)
    _readonly(S, B, Y, M, centers, kernel, initial, source_ids, receiver_ids, roi_mask)
    metadata = {
        "archive_path": _relative(path), "inverse_probe_only": probe_only,
        "electrical_side": frequency, "fine_side": manifest["fine_side"],
        "noise_sigma": entry["noise_sigma"], "roi_mask": roi_mask,
        "source_wave": "plane_wave",
    }
    return pcie.BlindCase(case_id, case_id, "part2", S, B, Y, M, pcie.FFTGreen(kernel, side),
                          side, k, manifest["domain_size"] / side, radius, centers,
                          (0., 20.), initial, None, source_ids, receiver_ids, False, metadata)


def load_training(case_id, *, side=None, frequency=None):
    """Open saved training arrays only. Analytic Green kernels use no material."""
    if case_id.startswith("part2_"):
        if frequency is None:
            frequency = 6 if case_id.endswith("6l") else 8
        return _part2_training(case_id, side, frequency)
    if frequency is not None:
        raise ValueError(f"The observation ID already fixes the frequency: {case_id}")
    case = _pcie_data().load_case(case_id)
    if side is not None and side != case.side:
        raise ValueError(f"Expected the archived {case.side}² operator for {case_id}")
    return case


def _on_grid(material, source_side, target_side):
    """Area averages on the common physical square ROI."""
    image = np.asarray(material, dtype=np.float64).reshape(source_side, source_side)
    if source_side == target_side:
        return image
    source = np.linspace(0., 1., source_side + 1)
    target = np.linspace(0., 1., target_side + 1)
    lower = np.maximum(target[:-1, None], source[None, :-1])
    upper = np.minimum(target[1:, None], source[None, 1:])
    weights = np.maximum(upper - lower, 0.) * target_side
    return weights @ image @ weights.T


def _snapshot(material, path, case, origin, original_side, index, step, wall, residual):
    material = _on_grid(material, original_side, case.side)
    material = material.reshape(-1)
    if (not np.isfinite(material).all() or np.min(material) < case.lower - 1e-12
            or np.max(material) > case.upper + 1e-12):
        raise ValueError(f"Material outside the archived box: {path}")
    _readonly(material)
    return Snapshot(material, _relative(path.with_suffix(".npz")), _relative(path.with_suffix(".json")),
                    origin, original_side, index, step, float(wall), float(residual))


def _single_early(case):
    path = ROUTE_A / "production/fixed" / case.id / "fft_soft"
    receipt = _read_json(path.with_suffix(".json"))
    if receipt["observation_id"] != case.id or receipt["operator_side"] != case.side:
        raise ValueError(f"Wrong Route A early source: {path}")
    event = next(row for row in receipt["audits"] if row["step"] > 0
                 and row["qualified"] and row["within_wall_budget"])
    index, step = event["candidate_index"], event["step"]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        if not (archive["candidate_qualified"][index]
                and archive["candidate_within_wall_budget"][index]
                and archive["candidate_step"][index] == step
                and not np.isclose(np.linalg.norm(archive["candidate_chi"][index]), 0.)):
            raise ValueError(f"Invalid original-audited early material in {path}")
        material = archive["candidate_chi"][index]
    return _snapshot(material, path, case, "route_a_fft_soft_first_paid_postzero_audit", case.side,
                     index, step, event["elapsed_wall_s"], event["train_res"])


def _shared_prefix(case_id):
    path = PART2 / "results/inverse_r07/shared_1lambda/prefix" / case_id
    receipt = _read_json(path.with_suffix(".json"))
    settings = _read_json(PART2 / "FROZEN_INVERSE.json")["settings"]
    index = receipt["selected_index"]
    chosen, = [row for row in receipt["events"] if row.get("array_index") == index]
    if not (receipt["observation"] == case_id and receipt["side"] == 24 and receipt["device"] == "cuda"
            and receipt["settings"] == dict(settings, backend="cudss")
            and chosen["selected_in_time"] and chosen["qualified"]):
        raise ValueError(f"Invalid original-audited 1λ warm material in {path}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        material = archive["material"]
        prediction = archive["prediction"]
        if not (np.array_equal(material, archive["candidate_materials"][index])
                and np.array_equal(prediction, archive["candidate_prediction"][index])
                and archive["original_current"].shape == (24**2, 12)):
            raise ValueError(f"Part 2 warm selection mismatch in {path}")
    raw = PART2_DATA / "online" / f"{case_id}.npz"
    with np.load(raw, allow_pickle=False) as archive:
        Y, mask = archive["f1_Y"], archive["f1_mask"]
        residual = np.linalg.norm((prediction - Y)[mask]) / np.linalg.norm(Y[mask])
        if not (mask.shape == (16, 12) and mask.all()
                and np.isclose(residual, chosen["train_residual"], rtol=1e-12)):
            raise ValueError(f"Part 2 warm original training residual mismatch in {path}")
    return material, path, receipt, chosen


def load_shared_prefix(case_id, *, side=None):
    """Read the original-audited 1λ training prefix, with no scoring references."""
    case = load_training(case_id, side=side)
    if case.queue != "part2":
        raise ValueError(f"A paid shared 1λ prefix is only defined on Part 2: {case_id}")
    material, path, receipt, chosen = _shared_prefix(case_id)
    return _snapshot(material, path, case, "part2_r07_shared_1lambda_selected", 24,
                     receipt["selected_index"], None, receipt["wall_seconds"], chosen["train_residual"])


def _part2_snapshots(case):
    warm = load_shared_prefix(case.id, side=case.side)
    path = (PART2 / "results/inverse_r07/6_96" / case.id / "96sq/dense/soft_cie")
    receipt = _read_json(path.with_suffix(".json"))
    stage, = [item for item in receipt["stages"] if item["frequency"] == 6]
    stage2, = [item for item in receipt["stages"] if item["frequency"] == 2]
    if not (receipt["observation"] == case.id and stage["side"] == 96
            and np.array_equal(stage["tx_index"], case.source_ids)
            and np.array_equal(stage["rx_index"], case.receiver_ids)):
        raise ValueError(f"Wrong Part 2 early source: {path}")
    chosen = next(row for row in stage["events"] if row["kind"] == "audit"
                  and row.get("selected_in_time") and row.get("qualified")
                  and row["array_index"] > 1)
    index, index2 = chosen["array_index"], stage2["selected_index"]
    warm2, = [row for row in stage2["events"] if row.get("array_index") == index2]
    if not (warm2["selected_in_time"] and warm2["qualified"]):
        raise ValueError(f"Part 2 2λ material failed its original audit: {path}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        candidates = archive["f6_candidate_materials"]
        low_material = archive["f2_material"]
        if (np.array_equal(candidates[index], candidates[1])
                or not np.array_equal(low_material, archive["f2_candidate_materials"][index2])):
            raise ValueError(f"Part 2 early or 2λ candidate mismatch: {path}")
        material = candidates[index]
    early = _snapshot(material, path, case, "part2_r07_dense_soft_cie_first_paid_6lambda_update",
                      stage["side"], index, int(chosen["stage"].rsplit("_", 1)[-1]),
                      chosen["completed_wall"], chosen["train_residual"])
    warm_2lambda = _snapshot(low_material, path, case, "part2_r07_dense_soft_cie_selected_2lambda",
                             stage2["side"], index2, None, warm2["completed_wall"],
                             warm2["train_residual"])
    return early, warm, warm_2lambda


def _part2_offline(case):
    source = _part2_data()
    root = PART2_DATA / "offline" / f"{case.id}.npz"
    fine = source.load_offline(PART2_DATA, case.id, case.metadata["fine_side"])
    if case.metadata["inverse_probe_only"]:
        reference = _on_grid(fine.material, fine.side, case.side)
    else:
        reference = source.load_offline(PART2_DATA, case.id, case.side).material.reshape(case.shape)
    band, = [item for item in fine.bands if item.electrical == case.metadata["electrical_side"]]
    if (not np.array_equal(band.rx_index, case.receiver_ids)
            or np.intersect1d(band.heldout_index, case.source_ids).size):
        raise ValueError(f"Overlapping Part 2 training and held transmitters: {case.id}")
    B = source.track.source_matrix(case.centers, band.electrical, band.heldout_angles)
    held = HeldPorts("source", case.S, B, band.y_holdout_clean,
                     np.ones(band.y_holdout_clean.shape, dtype=bool),
                     band.heldout_index, band.rx_index, band.y_holdout_noisy)
    return reference, fine.material.reshape(fine.side, fine.side), {"source": held}, _relative(root)


def load_score_references(case_id, *, side=None):
    """Offline material and ports. Call only once the matching predictions are sealed."""
    case = load_training(case_id, side=side)
    if case.queue == "part2":
        return _part2_offline(case)
    scorer = _dataset("routeb_pcie_offline", PCIE_OFFLINE)
    score = scorer.load_score_case(case_id)
    fine = None
    if case.queue in {"p1", "development"}:
        with np.load(score.source, allow_pickle=False) as archive:
            fine = archive["material_fine"]
    holdouts = score.holdouts
    if case.measured:
        # The original 2005 adapter also exposes directed/repeated audit views.
        # The production scorer receives one source split with unique orbits.
        holdouts = {name: value for name, value in holdouts.items()
                    if name in {"source", "receiver"}}
    return score.reference_material, fine, holdouts, _relative(Path(score.source))


def load_diagnostic(case_id, *, side=None):
    """Local labelled microscope data. Keep this entry out of blind workers."""
    if case_id not in DIAGNOSTIC_IDS:
        raise ValueError(f"Not in the frozen Route B diagnostic panel: {case_id}")
    if case_id == PART2_DIAGNOSTIC and side is None:
        side = 48
    case = load_training(case_id, side=side)
    reference, fine, holdouts, source = load_score_references(case_id, side=side)
    early, warm, warm_2lambda = (_part2_snapshots(case) if case.queue == "part2"
                                else (_single_early(case), None, None))
    for array in (reference, fine):
        if array is not None:
            _readonly(array)
    provenance = {"material_or_holdouts": source, "analysis_scope": "offline_diagnostic_only",
                  "early_auxiliary_current": "not persisted in the paid archive"}
    return Diagnostic(case, reference, fine, early, warm, warm_2lambda, holdouts, provenance)


@lru_cache(maxsize=len(TRAINING_QUEUES))
def _training_manifest(queue):
    if queue not in TRAINING_QUEUES:
        raise KeyError(f"Unknown Route B training cohort: {queue}")
    return _read_json(MANIFEST_DIR / f"TRAINING_{queue.upper()}.json")


def training_roster(queue):
    """Dispatcher roster. The case ID is for routing and the object ID is for pairing."""
    return tuple(row["case_id"] for row in _training_manifest(queue)["rows"])


def load_production_training(queue, case_id, *, side=None, frequency=None):
    """Allowlisted Stage 3/4 input. Contains no truth, held-outs, or pilot candidates."""
    rows = _training_manifest(queue)["rows"]
    row = next((item for item in rows if item["case_id"] == case_id), None)
    if row is None:
        raise ValueError(f"Observation is outside the frozen {queue} queue: {case_id}")
    if queue == "part2":
        if side is not None and side not in row["coarse_sides"]:
            raise ValueError(f"Part 2 production grid is outside the registered views: {case_id}")
        frequencies = {band["frequency"] for band in row["bands"]}
        if frequency is not None and frequency not in frequencies:
            raise ValueError(f"Part 2 production frequency is absent from the archive: {case_id}")
    case = load_training(case_id, side=side, frequency=frequency)
    if case.metadata["archive_path"] != row["training_archive"]:
        raise ValueError(f"Training archive identity changed since freeze: {case_id}")
    expected = row
    if queue == "part2":
        expected, = [band for band in row["bands"] if band["frequency"] == case.metadata["electrical_side"]]
    if (not np.array_equal(case.source_ids, expected["source_ids"])
            or not np.array_equal(case.receiver_ids, expected["receiver_ids"])
            or not np.array_equal(case.M.sum(axis=0), expected["per_source_train_channels"])):
        raise ValueError(f"Physical training port contract changed since freeze: {case_id}")
    safe_metadata = {key: case.metadata[key] for key in
                     ("group", "aperture", "source_wave", "frequency_Hz", "noise_sigma", "roi_mask",
                      "electrical_side", "archive_path")
                     if key in case.metadata}
    return replace(case, metadata=safe_metadata)


def freeze_training_manifests():
    """Reproduce the five Route B allowlists from authenticated training assets."""
    parent = ROUTE_A / "data/TRAINING_MANIFEST.json"
    single = _read_json(parent)["rows"]
    rows_by_queue = {
        "austria": [row for row in single if row["queue"] == "austria"],
        "part1": [row for row in single if row["queue"] == "p1"],
        "historical": [row for row in single if row["queue"] in {"r13", "r14", "srap"}],
        "fresnel": [row for row in single if row["queue"] == "fresnel"],
    }
    counts = {"austria": (6, 1), "part1": (60, 20), "historical": (120, 96), "fresnel": (22, 5)}
    for queue, rows in rows_by_queue.items():
        observations, objects = counts[queue]
        if len(rows) != observations or len({row["object_id"] for row in rows}) != objects:
            raise ValueError(f"Wrong frozen count for {queue}")
        seen = set()
        output = []
        for row in rows:
            case_id = row["case_id"]
            case = load_training(case_id)
            if (case_id in seen or case.object_id != row["object_id"]
                    or case.metadata["archive_path"] != row["observation"]
                    or not np.array_equal(case.source_ids, row["source_ids"])
                    or not np.array_equal(case.receiver_ids, row["receiver_ids"])
                    or not np.array_equal(case.M.sum(axis=0), row["per_source_train_channels"])
                    or tuple(case.shape) != tuple(row["shape"])):
                raise ValueError(f"Frozen training identity mismatch: {case_id}")
            seen.add(case_id)
            output.append({
                "case_id": case_id, "object_id": row["object_id"], "parent_queue": row["queue"],
                "parent_group": row["group"], "training_archive": row["observation"],
                "operator_archive": row["operator"], "inverse_side": case.side,
                "measured": case.measured, "k": case.k, "dx": case.dx, "delta": case.delta,
                "material_bounds": list(case.bounds), "training_channels": int(case.M.sum()),
                "source_ids": case.source_ids.tolist(), "receiver_ids": case.receiver_ids.tolist(),
                "per_source_train_channels": case.M.sum(axis=0).tolist(),
            })
        _write_manifest(queue, output, parent, objects, observations)

    parent = ROUTE_A / "data/PART2_SOURCES.json"
    views = Counter()
    output = []
    for row in _read_json(parent)["rows"]:
        case_id, terminal = row["observation_id"], row["terminal_electrical_side"]
        path = PART2_DATA / "online" / f"{case_id}.npz"
        material, warm_path, receipt, selected = _shared_prefix(case_id)
        bands = []
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            if (metadata["id"] != case_id or metadata["scale"] != terminal
                    or metadata["schedules"] != row["source_frequencies"]
                    or metadata["coarse_sides"] != row["coarse_sides"]
                    or _relative(path) != row["training_archive"]
                    or _relative(warm_path.with_suffix(".npz")) != row["warm_archive"]
                    or _relative(warm_path.with_suffix(".json")) != row["warm_receipt"]
                    or material.shape != (24**2,)):
                raise ValueError(f"Frozen Part 2 original source mismatch: {case_id}")
            for entry in metadata["bands"]:
                frequency = entry["electrical"]
                stamp = _part2_data()._stamp(frequency)
                Y, M = archive[stamp + "Y"], archive[stamp + "mask"]
                source_ids, receiver_ids = archive[stamp + "tx_index"], archive[stamp + "rx_index"]
                if (Y.shape != (entry["n_rx"], entry["n_tx"]) or M.dtype != np.bool_
                        or Y.shape != M.shape or not M.any(axis=0).all() or np.any(Y[~M] != 0)
                        or not np.isfinite(Y).all()
                        or len(np.unique(source_ids)) != Y.shape[1]
                        or len(np.unique(receiver_ids)) != Y.shape[0]):
                    raise ValueError(f"Invalid frozen Part 2 band archive: {case_id}/{frequency}")
                bands.append({
                    "frequency": frequency, "noise_sigma": entry["noise_sigma"],
                    "training_channels": int(M.sum()), "source_ids": source_ids.tolist(),
                    "receiver_ids": receiver_ids.tolist(),
                    "per_source_train_channels": M.sum(axis=0).tolist(),
                })
        for side in row["coarse_sides"]:
            views[(terminal, side)] += 1
        output.append({
            "case_id": case_id, "object_id": case_id, "training_archive": row["training_archive"],
            "terminal_electrical_side": terminal, "coarse_sides": row["coarse_sides"],
            "schedules": row["source_frequencies"], "bands": bands,
            "shared_prefix_1lambda": {
                "archive": row["warm_archive"], "receipt": row["warm_receipt"], "side": 24,
                "elapsed_wall_s": receipt["wall_seconds"], "selected_index": receipt["selected_index"],
                "train_residual": selected["train_residual"],
            },
        })
    if (len(output) != 24 or len({row["object_id"] for row in output}) != 24
            or views != {(6, 96): 12, (6, 128): 12, (8, 128): 12}):
        raise ValueError("Wrong frozen Part 2 matrix")
    _write_manifest("part2", output, parent, 24, sum(views.values()))


def _write_manifest(queue, rows, parent, objects, views):
    MANIFEST_DIR.mkdir(exist_ok=True)
    manifest = {
        "schema": "routeb.training.v1", "queue": queue, "upstream_audit": _relative(parent),
        "independent_object_groups": objects, "observation_ids": len(rows), "operator_views": views,
        "role": "online_training_only", "rows": rows,
    }
    path = MANIFEST_DIR / f"TRAINING_{queue.upper()}.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-training", action="store_true", required=True)
    parser.parse_args()
    freeze_training_manifests()
