"""Read and authenticate Route B's staged Part 2 prediction receipts on the scorer host."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path
import re

import numpy as np

from routeb_data import PART2, PART2_DATA, _read_json, _shared_prefix, _training_manifest


_ALT = re.compile(r"(?:route_b_(\d+)_(?:end_)?(\d+)|cie_stage_(\d+)_(?:checkpoint_(\d+)|(end)))\Z")


@dataclass
class TerminalTrace:
    arm: str
    receipt: dict
    path: Path
    port_setup_wall_s: float
    shared_prefix_wall_s: float
    frequency: int

    @property
    def startup(self):
        # The original clock starts with the charged historical prefix and includes port setup.
        return 0.

    @property
    def wall(self):
        return min(self.receipt["end_to_end_wall_s"], self.receipt["requested_wall_s"])

    @property
    def updates(self):
        return self.receipt["updates"]

    @property
    def route(self):
        return self.receipt["coefficient_stop_policy"]

    def array_values(self):
        stamp = f"f{self.frequency}_"
        with np.load(self.path, allow_pickle=False) as arrays:
            if stamp + "candidate_materials" not in arrays:
                return {"candidate_chi": np.empty((0, self.receipt["operator_side"]**2)),
                        "candidate_training_prediction": np.empty((0,))}
            return {"candidate_chi": arrays[stamp + "candidate_materials"],
                    "candidate_training_prediction": arrays[stamp + "candidate_prediction"]}

    def select(self, wall=None, updates=None):
        candidates = []
        for row in self.receipt["audits"]:
            if wall is not None and row["elapsed_wall_s"] > wall:
                continue
            if updates is not None and (row["step"] is None or row["step"] > updates):
                continue
            candidates.append(row)
        return min(candidates, key=lambda row: (row["phi"], row["candidate_index"]), default=None)

    def selected_states(self, row, case):
        if row["candidate_index"] != self.receipt["best_index"]:
            return None, None
        stamp = f"f{self.frequency}_selected_"
        with np.load(self.path, allow_pickle=False) as arrays:
            if stamp + "auxiliary_current" in arrays:
                auxiliary = arrays[stamp + "auxiliary_current"]
                if (stamp + "physical_current" in arrays
                        or arrays[stamp + "auxiliary_index"].item() != row["candidate_index"]
                        or _ALT.fullmatch(row["native_stage"]) is None):
                    raise ValueError(f"Part 2 selected auxiliary current provenance mismatch: {self.path}")
                physical = None
            elif stamp + "physical_current" in arrays:
                auxiliary, physical = None, arrays[stamp + "physical_current"]
            else:
                raise ValueError(f"Missing current type for Part 2 terminal selection: {self.path}")
        for value in (auxiliary, physical):
            if value is not None and (value.shape != case.B.shape or not np.iscomplexobj(value)
                                      or not np.isfinite(value).all()):
                raise ValueError(f"Invalid Part 2 selected current: {self.path}")
        return auxiliary, physical


def _alternating(stage, path):
    updates = {}
    total = 0
    for event in stage.get("events", ()):
        if event["kind"] != "alternating":
            continue
        idx, count = event["stage"], event["auxiliary_updates"]
        if idx in updates or count < 0:
            raise ValueError(f"Unexpected Part 2 update accounting: {path}")
        updates[idx] = (total, count)
        total += count
        gamma = event.get("gamma_delta_abs", event.get("gamma_delta"))
        if gamma is None:
            continue
        crossings = [i for i, x in enumerate(gamma, 1)
                     if x is not None and x < event["gate_target"]]
        first = next(iter(crossings), None)
        if (len(gamma) != count or first != event.get("first_gate_step")
                or (first is not None and event["coefficient_stop_policy"] == "gate"
                    and (first != count or event["exit"] != "delta_sqrt_gate"))):
            raise ValueError(f"Part 2 coefficient gate contradicts the paid trace: {path}")
    return updates, total


def _step(tag, updates, path):
    if tag in {"air_reference", "frequency_handoff"}:
        return 0, -1
    match = _ALT.fullmatch(tag)
    if match is None:
        return None, None
    route_stage, route_count, original_stage, original_count, original_end = match.groups()
    stage = int(route_stage or original_stage)
    start, reached = updates[stage]
    count = reached if original_end else int(route_count or original_count)
    if not 0 < count <= reached:
        raise ValueError(f"Part 2 candidate could not have reached its saved step: {path}")
    return start + count, stage


def _verify_stage(raw, archived, stage, frequency, local_side, max_wall, path):
    stamp = f"f{frequency}_"
    material_key, prediction_key = (stamp + k for k in ("candidate_materials", "candidate_prediction"))
    selected_keys = (stamp + "material", stamp + "prediction")
    if stage["status"] == "budget_expired_before_band":
        if any(key in archived for key in (material_key, prediction_key, *selected_keys)):
            raise ValueError(f"Part 2 expired band has a prediction payload: {path}")
        return [], None
    Y, mask = raw[stamp + "Y"], raw[stamp + "mask"]
    if (stage["side"] != local_side or not np.array_equal(stage["tx_index"], raw[stamp + "tx_index"])
            or not np.array_equal(stage["rx_index"], raw[stamp + "rx_index"])):
        raise ValueError(f"Part 2 band grid or port identity mismatch: {path}")
    rows = [event for event in stage["events"] if event["kind"] == "audit" and "array_index" in event]
    if [r["array_index"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"Part 2 paid audit candidates are out of order: {path}")
    selected = stage["status"] == "selected"
    if selected != all(key in archived for key in selected_keys):
        raise ValueError(f"Part 2 selected band and payload disagree: {path}")
    if not rows:
        if selected or material_key in archived or prediction_key in archived:
            raise ValueError(f"Part 2 empty band contains a candidate: {path}")
        return [], None
    material, predictions = archived[material_key], archived[prediction_key]
    if (material.shape != (len(rows), local_side**2)
            or predictions.shape != (len(rows), *Y.shape)
            or not np.isfinite(material).all() or np.iscomplexobj(material)
            or np.any(material < 0.) or np.any(material > 20.)):
        raise ValueError(f"Invalid original Part 2 candidates: {path}")

    denom = np.linalg.norm(Y[mask])
    updates, update_count = _alternating(stage, path)
    last_wall = -1.
    output = []
    for row in rows:
        time = row["completed_wall"]
        calc = np.linalg.norm((predictions[row["array_index"]] - Y)[mask])/denom
        if (not row["qualified"] or not row["selected_in_time"] or time < last_wall
                or time > max_wall or not np.isfinite(calc) or not np.isfinite(row["phi"])
                or not np.isclose(calc, row["train_residual"], rtol=1e-9, atol=1e-11)):
            raise ValueError(f"Part 2 candidate does not match the original online audit: {path}")
        last_wall = time
        step, idx = _step(row["stage"], updates, path)
        output.append(dict(candidate_index=row["array_index"], elapsed_wall_s=time,
                           step=step, stage=idx, native_stage=row["stage"],
                           phi=row["phi"], train_res=row["train_residual"],
                           within_wall_budget=True, qualified=True,
                           incumbent=row.get("became_incumbent", False)))
    chosen = min(rows, key=lambda row: (row["phi"], row["array_index"]))
    index = chosen["array_index"]
    if (not selected or stage["selected_index"] != index or stage["selected_phi"] != chosen["phi"]
            or stage["selected_train_residual"] != chosen["train_residual"]
            or not np.array_equal(material[index], archived[selected_keys[0]])
            or not np.array_equal(predictions[index], archived[selected_keys[1]])):
        raise ValueError(f"Part 2 selection contradicts the original paid objective: {path}")
    # Saved intermediate physical states are checked against their own port shapes
    # here. The terminal replay also checks original full-grid state and port residuals.
    current_tag = stamp + "selected_"
    aux = current_tag + "auxiliary_current" in archived
    phy = current_tag + "physical_current" in archived
    if aux and phy:
        raise ValueError(f"Part 2 selected state has two competing current identities: {path}")
    for key in ("auxiliary_current", "physical_current"):
        if current_tag + key in archived:
            current = archived[current_tag + key]
            if current.shape != (local_side**2, Y.shape[1]) or not np.isfinite(current).all():
                raise ValueError(f"Part 2 selected current has the wrong shape: {path}")
    if aux and (archived[current_tag + "auxiliary_index"].item() != index
                or _ALT.fullmatch(chosen["stage"]) is None):
        raise ValueError(f"Part 2 auxiliary state does not describe the selected audit: {path}")
    return output, update_count if updates else None


def load_trace(view, arm, path, case):
    record = _read_json(path)
    row, = [item for item in _training_manifest("part2")["rows"] if item["case_id"] == case.id]
    schedule = tuple(row["schedules"][view.schedule])
    terminal = row["terminal_electrical_side"]
    options = record["settings"]
    frozen = _read_json(PART2 / "FROZEN_INVERSE.json")
    if (record["observation"] != case.id or record["side"] != case.side or record["schedule"] != view.schedule
            or record["method"] != arm or tuple(record["frequencies"]) != schedule
            or tuple(stage["frequency"] for stage in record["stages"]) != schedule
            or record["scale"] != terminal or record["device"] != "cuda"
            or record.get("route_b_revision") != "response_affine_v1"
            or options.get("backend") != "cudss" or record.get("aux_dtype") != "complex128"
            or record.get("coefficient_stop_policy") != "gate"
            or record.get("rank_stages") != [48, 96, 144]
            or record.get("protected_stages") != [24, 48, 96] or record.get("seed") != "low"
            or record["budget_seconds"] != frozen["seconds_by_view"][f"{terminal}:{case.side}"]
            or any(options.get(key) != value for key, value in frozen["settings"].items())):
        raise ValueError(f"Part 2 route disagrees with the original registered frequency contract: {path}")
    material, prefix_path, prefix, prefix_selection = _shared_prefix(case.id)
    with np.load(prefix_path.with_suffix(".npz"), allow_pickle=False) as archive:
        prediction = archive["prediction"]
    first = record["stages"][0]
    if (first["status"] != "shared_1lambda" or first["side"] != prefix["side"]
            or record["shared_prefix_wall_seconds"] != prefix["wall_seconds"]
            or first["stage_wall_seconds"] != prefix["wall_seconds"]
            or first["selected_index"] != prefix["selected_index"]
            or record["shared_prefix_selected_index"] != prefix["selected_index"]
            or first["selected_train_residual"] != prefix_selection["train_residual"]):
        raise ValueError(f"Part 2 paid prefix receipt changed: {path}")
    array_path = path.with_suffix(".npz")
    with (np.load(array_path, allow_pickle=False) as arrays,
          np.load(PART2_DATA / "online" / f"{case.id}.npz", allow_pickle=False) as public):
        if (not np.array_equal(arrays["f1_material"], material)
                or not np.array_equal(arrays["f1_prediction"], prediction)):
            raise ValueError(f"Part 2 paid prefix material or original prediction changed: {path}")
        for stage in record["stages"][1:]:
            frequency = stage["frequency"]
            local = min(case.side, ceil(options["points_per_wavelength"] * frequency))
            audits, updates = _verify_stage(public, arrays, stage, frequency, local,
                                            record["run_wall_seconds"], path)
    last = record["stages"][-1]
    if (record["status"] == "selected") != (last["status"] == "selected"):
        raise ValueError(f"Part 2 terminal route status contradicts its band: {path}")
    standardized = dict(observation_id=case.id, operator_side=case.side, arm=arm, device=record["device"],
                        updates=updates, stages=record["stages"], stop_reason=last["status"],
                        best_index=last.get("selected_index"), audits=audits,
                        end_to_end_wall_s=record["run_wall_seconds"],
                        requested_wall_s=record["budget_seconds"], CPU_s=record["run_cpu_seconds"],
                        end_to_end_CPU_s=record["run_cpu_seconds"],
                        actual_route_wall_s=record["actual_route_wall_seconds"],
                        gpu_peak_bytes=record["device_peak"]["device_global_sampled_peak_bytes"],
                        array_output_wall_s=record.get("array_output_wall_s"),
                        coefficient_stop_policy="part2_" + record["coefficient_stop_policy"],
                        counts={str(stage["frequency"]): stage.get("counts", {}) for stage in record["stages"]})
    return TerminalTrace(arm, standardized, array_path, record["port_setup_wall_seconds"],
                         record["shared_prefix_wall_seconds"], terminal)
