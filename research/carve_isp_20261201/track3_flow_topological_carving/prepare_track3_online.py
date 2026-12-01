"""Prepare Track 3 portable public directories from archived training data."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from time import perf_counter, process_time

import numpy as np

from inputs_track3 import (
    FRESNEL_IDS, HERE, LARGE_IDS, PART1, PART1_IDS, PART2, PUBLIC_METADATA, PUBLIC_ROOT, STAGE1_IDS,
    large_frequency_order, large_scale, tap,
)

PUBLIC_ROWS = ("case_id", "cohort", "suite", "operator_id", "lower", "upper", "delta", "measured",
               "shape", "tx", "rx", "channels")
PART2_METADATA = frozenset({
    "id", "scale", "coarse_sides", "fine_side", "bands", "schedules", "angular_master_count",
    "domain_size", "receiver_radius", "roi_radius", "polarization", "array",
})
PART2_BAND = frozenset({"electrical", "two_ka", "n_tx", "n_rx", "noise_sigma"})


def _publish_array(source, dest, fields):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with np.load(source, allow_pickle=False) as raw:
        if set(raw.files) != set(fields):
            raise ValueError(f"Unexpected fields in {source}")
    if not dest.exists():
        temporary = dest.with_name(f".{dest.name}.{os.getpid()}")
        try:
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copyfile(source, temporary)
            os.replace(temporary, dest)
        finally:
            temporary.unlink(missing_ok=True)
    digest = tap._blake2(source)
    if tap._blake2(dest) != digest:
        raise ValueError(f"Copied training array differs byte-wise from archive: {dest}")
    return {"blake2b": digest, "bytes": dest.stat().st_size}


def _stage_bundle(source, dest, keys):
    source = Path(source)
    manifest = json.loads((source/"manifest.json").read_text())
    observations, operators, copied, available, unavailable = {}, {}, {}, [], {}
    for key in keys:
        try:
            row = manifest["observations"][key]
            operator_id = row["operator_id"]
            op_name = f"{operator_id}.npz"
            obs_name = f"{row.get('stored_as', key)}.npz"
            if operator_id not in operators:
                operators[operator_id] = _publish_array(
                    source/"operators"/op_name, dest/"operators"/op_name, tap.ONLINE_OPERATOR_KEYS)
            if obs_name not in copied:
                copied[obs_name] = _publish_array(
                    source/"observations"/obs_name, dest/"observations"/obs_name,
                    tap.ONLINE_OBSERVATION_KEYS)
            observations[key] = {name: row[name] for name in PUBLIC_ROWS}
            if "stored_as" in row:
                observations[key]["stored_as"] = row["stored_as"]
            observations[key]["metadata"] = {
                name: value for name, value in row["metadata"].items() if name in PUBLIC_METADATA
            }
            observations[key].update(copied[obs_name])
            available.append(key)
        except (KeyError, ValueError, FileNotFoundError) as error:
            unavailable[key] = str(error)
    tap._save_json(dest/"manifest.json", {
        "schema": tap.SCHEMA, "ids": available, "observations": observations, "operators": operators,
    })
    return {"ready": available, "unavailable": unavailable, "operator_files": len(operators),
            "observations_files": len(copied)}


def _stage_large(dest):
    source = PART2/"dataset_multiband/online"
    available, unavailable = {}, {}
    for key in LARGE_IDS:
        scale = large_scale(key)
        bands = large_frequency_order(scale, "all")
        allowed = {"metadata"} | {
            f"f{band}_{field}" for band in bands for field in ("Y", "mask", "tx_index", "rx_index")
        }
        try:
            input_file = source/f"{key}.npz"
            with np.load(input_file, allow_pickle=False) as raw:
                meta = json.loads(raw["metadata"].item())
                if set(meta) != PART2_METADATA or any(set(row) != PART2_BAND for row in meta["bands"]):
                    raise ValueError(f"Unexpected Part 2 public metadata: {key}")
            available[key] = _publish_array(input_file, dest/f"{key}.npz", allowed)
        except (KeyError, ValueError, FileNotFoundError) as error:
            unavailable[key] = str(error)
    return {"ready": available, "unavailable": unavailable}


if __name__ == "__main__":
    start, cpu = perf_counter(), process_time()
    results = {
        "tap_stage1": _stage_bundle(tap.STAGE1_BUNDLE, PUBLIC_ROOT/"tap_stage1",
                                    (*tap.AUSTRIA_IDS, STAGE1_IDS[-2])),
        "tap_supplement": _stage_bundle(tap.SUPPLEMENT_BUNDLE, PUBLIC_ROOT/"tap_supplement",
                                        (*tap.PAIRED_APERTURE_IDS, *FRESNEL_IDS)),
        "part1": _stage_bundle(PART1/"inputs/primary", PUBLIC_ROOT/"part1", PART1_IDS),
        "large": _stage_large(PUBLIC_ROOT/"large"),
    }
    summary = {name: {"ready": len(group["ready"]), "unavailable": group["unavailable"]}
               for name, group in results.items()}
    tap._save_json(PUBLIC_ROOT.parent/"PUBLIC_FIXTURE_AUDIT.json",
                  {"bundles": results, "cpu_s": process_time()-cpu, "wall_s": perf_counter()-start})
    print(json.dumps(summary, indent=2))
    raise SystemExit(1 if any(r["unavailable"] for r in results.values()) else 0)
