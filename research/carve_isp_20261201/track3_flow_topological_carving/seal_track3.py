"""Seal numerical online evidence before any independent reference opens."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory):
    root = directory / "RUN.json"
    seal = directory / "ONLINE_SEAL.json"
    record = json.loads(seal.read_text())
    if file_digest(root) != record["manifest_sha256"]:
        raise ValueError(f"online manifest changed after sealing: {root}")
    for relative, digest in record["artifact_sha256"].items():
        if file_digest(directory / relative) != digest:
            raise ValueError(f"online artifact changed after sealing: {relative}")
    return record


def seal_online(directory):
    target = directory / "ONLINE_SEAL.json"
    if target.is_file():
        return verify(directory)
    root = directory / "RUN.json"
    manifest = json.loads(root.read_text())
    if not manifest.get("finished"):
        raise ValueError("the complete online manifest must be finished")
    hashes, missing = {}, []
    for key in manifest["object_ids"]:
        for method in manifest["methods"]:
            stem = directory / f"{key}__{method}"
            receipt = stem.with_suffix(".json")
            if not receipt.is_file():
                missing.append(stem.name)
                continue
            hashes[receipt.name] = file_digest(receipt)
            summary = json.loads(receipt.read_text())
            if summary["selected_index"] is not None:
                state = stem.with_suffix(".npz")
                hashes[state.name] = file_digest(state)
    record = dict(schema="track3_online_seal_v1", manifest_sha256=file_digest(root),
                  artifact_sha256=hashes, missing_arm_records=missing,
                  result_keys=len(manifest.get("result", {})), finished=manifest["finished"])
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    temporary.replace(target)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    response = verify(args.run) if args.verify else seal_online(args.run)
    print(f"locked {len(response['artifact_sha256'])} files, "
          f"missing arm records {len(response['missing_arm_records'])}")
