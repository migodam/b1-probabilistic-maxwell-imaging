"""Build local, portable Track 3 archives with synthetic data only."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from inputs_track3 import (
    FRESH_IDS, FRESNEL_IDS, HERE, LARGE_IDS, PART1_IDS, PUBLIC_METADATA, PUBLIC_ROOT,
    STAGE1_IDS, tap,
)
from portable_references import bundle_file, write_reference
from seal_track3 import verify


SYNTHETIC_TAP_STAGE1 = (*tap.AUSTRIA_IDS, STAGE1_IDS[-2])
SYNTHETIC_IDS = (*SYNTHETIC_TAP_STAGE1, *tap.PAIRED_APERTURE_IDS, *PART1_IDS, *LARGE_IDS)
BUNDLES = {
    "tap_stage1": SYNTHETIC_TAP_STAGE1,
    "tap_supplement": tap.PAIRED_APERTURE_IDS,
    "part1": PART1_IDS,
}
PANEL_IDS = {
    "history": tap.PAIRED_APERTURE_IDS, "austria": tap.AUSTRIA_IDS,
    "large": LARGE_IDS, "fresnel": FRESNEL_IDS, "fresh": FRESH_IDS,
}
SOURCE_PINS = (
    ("4c644e1bcd9ac57dfb858413c1cb9a07eb773556", "hc_cie_tap_campaign_20261130",
     ("campaign_inputs.py", "gpu_solver.py", "physics_avl_cie.py", "repair_physics.py", "cuda_loop.py")),
    ("90ac55b073a2f76c9bef0ad70d63a0ddc6712da5", "hc_cie_large_scale_20261130/track_A",
     ("large_data.py", "large_helmholtz.py")),
    ("907444047e126b5c2dec790c9f522753d36fee0e", "va_cie_tap_20261201/part1_current_space",
     ("part1_io.py", "engine/__init__.py", "engine/shared.py", "engine/va_cie.py",
      "baselines/classical.py", "fine_fallback.py", "fresnel_restore/__init__.py",
      "fresnel_restore/__main__.py", "fresnel_restore/bundle.py", "fresnel_restore/offline.py",
      "fresnel_restore/r8_acquisition.py", "fresnel_restore/track4_masks.py")),
)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _name(value):
    if not isinstance(value, str) or not value or Path(value).name != value or value in (".", "..") or "\\" in value:
        raise ValueError(f"Invalid portable filename {value!r}")
    return value


def _npz(directory, stem):
    path = directory / (_name(stem) + ".npz")
    if not path.is_file():
        raise FileNotFoundError(f"Missing required portable array: {path}")
    return path


def _online_bundle(root, prefix, planned, *, allow_missing=False):
    manifest = _read_json(root / "manifest.json")
    rows = manifest["observations"]
    ids = manifest["ids"]
    if manifest["schema"] != tap.SCHEMA or len(set(ids)) != len(ids) or set(ids) != set(rows):
        raise ValueError(f"Invalid observation manifest in {root}")
    # Follow only live, synthetic array references. Orphan arrays and operators
    # reachable exclusively from measured rows never enter the ZIP.
    selected = [
        key for key in ids if key not in FRESNEL_IDS and rows[key]["measured"] is False
    ]
    if set(selected) - set(planned) or (not allow_missing and set(planned) != set(selected)):
        raise ValueError(f"Synthetic roster differs in {root}")
    used_operators, files = set(), {}
    for key in selected:
        row = rows[key]
        if row["metadata"].keys() - PUBLIC_METADATA:
            raise ValueError(f"Unexpected metadata in {root} for {key}")
        operator, archived = _name(row["operator_id"]), _name(row.get("stored_as", key))
        if any("fresnel" in name.casefold() for name in (operator, archived)):
            raise ValueError(f"Measured data alias on synthetic row {key}")
        used_operators.add(operator)
        for dirname, stem in (("operators", operator), ("observations", archived)):
            path = _npz(root / dirname, stem)
            files[prefix/dirname/path.name] = path
    sealed = {"schema": tap.SCHEMA, "ids": selected,
              "observations": {key: rows[key] for key in selected}}
    if "operators" in manifest:
        sealed["operators"] = {op: manifest["operators"][op] for op in sorted(used_operators)}
    files[prefix/"manifest.json"] = _json_bytes(sealed)
    return files, selected


def _official_seals(results):
    config = _read_json(HERE / "STAGE2_CONFIG.json")
    methods = tuple(config["methods"])
    for panel, ids in PANEL_IDS.items():
        directory = results / f"confirm_{panel}"
        path = directory / "ONLINE_SEAL.json"
        if not path.is_file():
            raise ValueError(f"The formal {panel} panel requires an existing ONLINE_SEAL.json")
        manifest = _read_json(directory / "RUN.json")
        seal = _read_json(path)
        if (manifest["phase"] != "main" or manifest["panel"] != panel
                or tuple(manifest["object_ids"]) != ids or tuple(manifest["methods"]) != methods
                or manifest["mode"] != config["mode"] or manifest["budgets"] != config["budgets"]
                or not manifest.get("finished") or seal["finished"] != manifest["finished"]
                or seal["schema"] != "track3_online_seal_v1"):
            raise ValueError(f"{panel}: seal does not identify the frozen formal run")
        claimed = set(seal["artifact_sha256"])
        recorded_missing = set(seal["missing_arm_records"])
        expected_archive, expected_missing = set(), set()
        for key, method in product(ids, methods):
            name = f"{key}__{method}"
            receipt = directory / f"{name}.json"
            if not receipt.is_file():
                expected_missing.add(name)
                continue
            record = _read_json(receipt)
            if record["id"] != key or record["method"] != method:
                raise ValueError(f"{panel}: receipt does not identify {name}")
            expected_archive.add(receipt.name)
            if record["selected_index"] is not None:
                expected_archive.add(f"{name}.npz")
        if expected_archive != claimed or expected_missing != recorded_missing:
            raise ValueError(f"{panel}: sealed artifact inventory does not cover the formal roster")
        verify(directory)


def _historical_inputs():
    files = {}
    public = PurePosixPath("inputs/public")
    for name, planned in BUNDLES.items():
        members, _ = _online_bundle(PUBLIC_ROOT/name, public/name, planned)
        files.update(members)
    for key in LARGE_IDS:
        path = _npz(PUBLIC_ROOT/"large", key)
        files[public/"large"/path.name] = path
    return files


def _historical_references():
    root = HERE / "inputs/reference_bundle"
    prefix = PurePosixPath("inputs/reference_bundle")
    names = (*SYNTHETIC_IDS, f"{LARGE_IDS[0]}__side64", f"{LARGE_IDS[0]}__side96")
    return {prefix/f"{name}.npz": _npz(root, name) for name in names}


def _prepare_fresh(temporary, inputs, references):
    from offline_track3 import ScoringContext, load_offline

    root = HERE / "inputs/fresh20"
    training, ids = _online_bundle(root/"online", PurePosixPath("inputs/fresh20/online"),
                                   FRESH_IDS, allow_missing=True)
    inputs.update(training)
    scoring = ScoringContext(reference_bundle=temporary)
    for key in ids:
        # Export the score contract only, so seed and training-clean arrays from
        # the original acquisition remain local.
        reference = load_offline(key, scoring)
        exported = bundle_file(temporary, key)
        write_reference(exported, reference)
        references[PurePosixPath("inputs/reference_bundle")/exported.name] = exported
    return ids


def _pinned_sources(repository):
    files = {}
    provenance = []
    for commit, relative, names in SOURCE_PINS:
        upstream = PurePosixPath("research") / relative
        bundled = PurePosixPath(".artifacts") / relative
        for name in names:
            result = subprocess.run(["git", "-C", str(repository), "show", f"{commit}:{upstream/name}"],
                                    capture_output=True, check=False)
            if result.returncode:
                detail = result.stderr.decode("utf-8", errors="replace").strip()
                raise ValueError(f"Missing pinned source {commit}:{upstream/name}: {detail}")
            files[bundled/name] = result.stdout
        provenance.append({"commit": commit, "upstream": str(upstream),
                           "bundle_root": str(bundled), "files": names})
    files[PurePosixPath("TRACK3_SOURCE_PINS.json")] = _json_bytes(provenance)
    return files


def _write_zip(path, members):
    with ZipFile(path, mode="x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name, member in sorted(members.items()):
            if isinstance(member, bytes):
                archive.writestr(str(name), member)
            else:
                archive.write(member, str(name), compress_type=ZIP_STORED)


def build(out, results=None, source_repo=None):
    if results is not None:
        # This executes before opening any fresh array or reference.
        _official_seals(results)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".package-track3-", dir=out) as scratch:
        temporary = Path(scratch)
        online = _historical_inputs()
        offline = _historical_references()
        ids = _prepare_fresh(temporary, online, offline) if results is not None else []
        root = PurePosixPath("inputs/reference_bundle")
        offline[root/"manifest.json"] = _json_bytes({
            "schema": "track3_synthetic_reference_bundle_v1",
            "assets": sorted(path.name for path in offline),
            "fresh_planned_ids": list(FRESH_IDS) if results is not None else [],
            "fresh_included_ids": ids,
        })
        archives = {"carve-track3-synthetic-inputs.zip": online,
                    "carve-track3-synthetic-references.zip": offline}
        if source_repo is not None:
            archives["carve-track3-source-dependencies.zip"] = _pinned_sources(source_repo)
        for name, members in archives.items():
            _write_zip(temporary/name, members)
        for name in archives:
            (temporary/name).replace(out/name)
        return {"directory": str(out), "archives": {name: len(members) for name, members in archives.items()},
                "formal_fresh_objects": len(ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"publication")
    parser.add_argument("--include-fresh-after-seal", metavar="RESULTS_ROOT", type=Path)
    parser.add_argument("--source-git", metavar="PINNED_GIT_CHECKOUT", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(HERE):
        parser.error("Use an output directory within this experiment")
    try:
        result = build(out, args.include_fresh_after_seal, args.source_git)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
