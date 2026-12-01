"""Restore the authors' Fresnel measurements into Track 3 training and scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

from inputs_track3 import FRESNEL_IDS, HERE, PART1, tap
from offline_track3 import Holdout, OfflineReference
from portable_references import bundle_file, write_reference
from prepare_track3_online import _stage_bundle


def rebuild(raw2001, raw2005, work, online, scoring):
    sys.path.insert(0, str(PART1))
    from fresnel_restore.bundle import restore
    from fresnel_restore.offline import load_measured

    recovered, offline = work/"author_training", work/"author_offline"
    restore(raw2001, raw2005, recovered, offline)
    staged = work / "balanced_white_list"
    status = _stage_bundle(recovered, staged, FRESNEL_IDS)
    if status["unavailable"]:
        raise ValueError(f"Unrestored Fresnel IDs: {status['unavailable']}")
    manifest = json.loads((staged/"manifest.json").read_text())
    scoring.mkdir(parents=True, exist_ok=True)
    for key in FRESNEL_IDS:
        _, splits = load_measured(offline, key, ("source", "receiver"))
        holdouts = tuple(Holdout(name, view.B, view.S, view.Y, view.mask,
                                 view.source_ids, view.receiver_ids)
                         for name, view in splits.items())
        object_id = key.rsplit("__", 1)[0].rsplit("_", 1)[0]
        write_reference(bundle_file(scoring, key), OfflineReference(object_id, None, holdouts))

    online.mkdir(parents=True, exist_ok=True)
    for folder in ("operators", "observations"):
        (online / folder).mkdir(exist_ok=True)
        for file in (staged / folder).glob("*.npz"):
            destination = online / folder / file.name
            if not destination.exists():
                shutil.copy2(file, destination)
            elif tap._blake2(destination) != tap._blake2(file):
                raise ValueError(f"A conflicting training archive already exists: {destination}")
    target = online/"manifest.json"
    combined = json.loads(target.read_text()) if target.exists() else dict(
        schema=tap.SCHEMA, ids=[], observations={}, operators={})
    combined["observations"].update(manifest["observations"])
    combined["operators"].update(manifest["operators"])
    combined["ids"] = list(dict.fromkeys(combined["ids"] + list(FRESNEL_IDS)))
    tap._save_json(target, combined)
    print(f"Restored {len(FRESNEL_IDS)} exact masks, independent sources and independent receivers.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-2001", type=Path, required=True)
    p.add_argument("--raw-2005", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--online", type=Path, default=HERE/"inputs/public/tap_supplement")
    p.add_argument("--scoring", type=Path, default=HERE/"inputs/reference_bundle")
    o = p.parse_args()
    rebuild(o.raw_2001, o.raw_2005, o.work, o.online, o.scoring)
