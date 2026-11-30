"""Paired 24-to-36 inverse-grid test using unchanged archived R13/R14 observations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.special import hankel1

from eval_inputs import SUPPLEMENT_BUNDLE, describe_public, dump_json, load_public
from campaign_inputs import ROOT as PROJECT_ROOT, _disk_receive, _kernel, _make_case, _r13_r14_dir


HERE = Path(__file__).resolve().parent
DEFAULT_DIRECTORY = HERE / "grid_transfer_public"
DEFAULT_PRIMARY = HERE / "PUBLIC_MANIFEST.json"
PUBLIC_SCHEMA = "hc_cie_track_c_public_v2"
PAIR_SCHEMA = "hc_cie_track_c_paired_inverse_grid_v1"
SEAL_SCHEMA = "hc_cie_track_c_paired_grid_prediction_seal_v1"
FROZEN_NATIVE = (24, 36)
SUFFIX = "__paired_inverse36"
PARENTS = tuple(f"r13_fresh_{i:04d}" for i in (6, 9, 10, 14, 17, 20, 28, 34, 35, 36, 41, 47))
PARENTS += tuple(f"r14_new_{i:04d}" for i in (0, 1, 4, 5))
GRID_IDS = tuple(parent+SUFFIX for parent in PARENTS)
GRID_PARENT = dict(zip(GRID_IDS, PARENTS, strict=True))
ARCHIVE_FIELDS = frozenset({
    "G", "E0", "S", "coords", "centers", "sources", "receivers", "grid_shape", "k", "radius",
    "cell_radius", "Y", "sigma", "delta", "m_init", "components", "lower", "upper", "inverse_side",
    "forward_side", "noise_relative_rms",
})
PACKET_FIELDS = frozenset({
    "B", "S", "Y", "mask", "centers", "kernel0", "k0", "disk_radius", "source_ids", "receiver_ids",
    "source_xy", "receiver_xy", "m_init", "meta_json",
})


def _archive_locations(native_id):
    if native_id not in PARENTS:
        raise KeyError(f"Not a frozen cross-grid observation: {native_id}")
    root, family = _r13_r14_dir(native_id)
    return root, family


def _public_path(native_id):
    root, family = _archive_locations(native_id)
    return root / "data_public" / family / (native_id + ".npz")


def _registered(root, family):
    path = root / "data_public" / family / "MANIFEST.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entries = [row for row in manifest["case_files"] if row["forward_side"] != row["inverse_side"]]
    if any(row["material_truth_in_public"] or (row["inverse_side"], row["forward_side"]) != FROZEN_NATIVE
           for row in entries):
        raise ValueError(f"Public cross-grid registrations changed: {path}")
    return [row["case_id"] for row in entries]


def _operators(side, source_xy, receiver_xy, k0):
    # Historical ROI and cell disk, verified at side 24 against the archive.
    h = .96 / side
    axis = (np.arange(side) + .5)*h - .48
    y, x = np.meshgrid(axis, axis, indexing="ij")
    centers = np.column_stack((x.ravel(), y.ravel()))
    radius = .45*h
    B = .25j*hankel1(0, k0*np.linalg.norm(centers[:, None] - source_xy, axis=-1))
    S = _disk_receive(centers, receiver_xy, k0, radius)
    shape = (side, side)
    kernel = _kernel(centers, shape, radius, k0)
    return centers, radius, B, S, kernel


def _dense_green(kernel, side):
    row, col = np.divmod(np.arange(side**2), side)
    dy = (row[:, None] - row[None, :]) % kernel.shape[0]
    dx = (col[:, None] - col[None, :]) % kernel.shape[1]
    return kernel[dy, dx]


def _operator_difference(new, archived):
    error = new - archived
    return {
        "max_abs": float(np.max(np.abs(error))),
        "relative_l2": float(np.linalg.norm(error.ravel()) / np.linalg.norm(archived.ravel())),
    }


def _check_native(c, raw):
    k0 = raw["k"].item()
    source_xy, receiver_xy = raw["sources"], raw["receivers"]
    centers, rad, B, S, kernel = _operators(FROZEN_NATIVE[0], source_xy, receiver_xy, k0)
    if not np.array_equal(centers, raw["coords"]) or not np.array_equal(centers, raw["centers"]):
        raise ValueError(f"Native grid centers fail exact coordinate replay: {c.id}")
    if (
        c.shape != (24, 24) or tuple(raw["grid_shape"]) != c.shape or c.measured
        or (raw["inverse_side"].item(), raw["forward_side"].item()) != FROZEN_NATIVE
        or c.k0 != k0 or c.radius != rad or raw["cell_radius"].item() != rad
        or raw["components"].item() != 1
        or (c.lower, c.upper, c.delta) != (raw["lower"].item(), raw["upper"].item(), raw["delta"].item())
        or not np.array_equal(c.Y, raw["Y"])
        or not np.array_equal(c.B, raw["E0"]) or not np.array_equal(c.S, raw["S"])
        or not np.array_equal(c.m_init, raw["m_init"]) or not np.all(c.m_init == .1)
        or not c.mask.all()
    ):
        raise ValueError(f"Primary native public packet differs from the noisy archive: {c.id}")
    old_side = c.shape[0]
    checks = {
        "B": _operator_difference(B, raw["E0"]),
        "S": _operator_difference(S, raw["S"]),
        "G": _operator_difference(_dense_green(kernel, old_side), raw["G"]),
        "G_embedding": _operator_difference(kernel, c._kernel0),
    }
    if any(v["relative_l2"] > 1e-12 or v["max_abs"] > 1e-12 for v in checks.values()):
        raise ValueError(f"Physical operators fail native-grid replay: {c.id}, {checks}")
    return checks


def _build_one(native_id, native_bundle, directory, main_descriptor):
    c = load_public(native_id, native_bundle)
    if describe_public(native_id, c) != main_descriptor:
        raise ValueError(f"Native public descriptor differs from primary freeze: {native_id}")
    path = _public_path(native_id)
    with np.load(path, allow_pickle=False) as raw:
        if set(raw.files) != ARCHIVE_FIELDS:
            raise ValueError(f"Unexpected keys in whitelisted public archive: {path}")
        checks = _check_native(c, raw)
        source_xy, receiver_xy = raw["sources"], raw["receivers"]
    new_id = native_id+SUFFIX
    side = FROZEN_NATIVE[1]
    centers, rad, B, S, kernel = _operators(side, source_xy, receiver_xy, c.k0)
    meta = {
        "obs_key": new_id, "native_id": native_id, "native_inverse_side": 24, "forward_side": 36,
        "inverse_side": side, "cohort": c.cohort, "suite": c.suite, "lower": c.lower, "upper": c.upper,
        "delta": c.delta, "public_timing_metadata": c.metadata,
    }
    packet = directory / (new_id + ".npz")
    temp = packet.with_suffix(".tmp.npz")
    np.savez_compressed(temp, B=B, S=S, centers=centers, kernel0=kernel, Y=c.Y, mask=c.mask,
                        k0=c.k0, disk_radius=rad, source_ids=c.source_ids, receiver_ids=c.receiver_ids,
                        source_xy=source_xy, receiver_xy=receiver_xy, m_init=np.full(side**2, .1),
                        meta_json=np.array(json.dumps(meta, allow_nan=False)))
    temp.replace(packet)
    case = load_grid_public(new_id, directory)
    native_fields = ("Y", "mask", "source_ids", "receiver_ids")
    unchanged = all(np.array_equal(getattr(case, key), getattr(c, key)) for key in native_fields)
    if not unchanged or (case.delta, case.lower, case.upper, case.k0) != (c.delta, c.lower, c.upper, c.k0):
        raise ValueError(f"Frozen grid variant changes paired observations or material box: {new_id}")
    if not np.isclose(case.roi_L, c.roi_L, rtol=0., atol=4e-15):
        raise ValueError(f"Frozen grid variant changes ROI: {new_id}")
    return describe_public(new_id, case), {
        "native_id": native_id, "side36_id": new_id, "native_shape": [24, 24],
        "side36_shape": [36, 36], "generation_side": 36,
        "native_public_file": str(path.relative_to(PROJECT_ROOT)),
        "packet_file": packet.name, "original_side24_operator_check": checks,
        "same_archived_noisy_Y_mask_and_port_ids": unchanged,
        "same_noise_ball_bounds_k0_roi": True,
    }


def load_grid_public(key, directory=None):
    """Load a frozen side-36 online packet. No archive or label lookup is needed."""
    native_id = GRID_PARENT[key]
    directory = DEFAULT_DIRECTORY if directory is None else Path(directory)
    path = directory / (key + ".npz")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != PACKET_FIELDS:
            raise ValueError(f"Unexpected fields in grid-transfer public packet: {path}")
        meta = json.loads(z["meta_json"].item())
        if (meta["obs_key"], meta["native_id"], meta["inverse_side"], meta["forward_side"]) != (key, native_id, 36, 36):
            raise ValueError(f"Wrong grid-transfer observation lineage: {path}")
        B, S, Y, mask, centers, kernel = (z[name] for name in ("B", "S", "Y", "mask", "centers", "kernel0"))
        tx, rx, initial = z["source_ids"], z["receiver_ids"], z["m_init"]
        k0, radius = z["k0"].item(), z["disk_radius"].item()
        if z["source_xy"].shape != (len(tx), 2) or z["receiver_xy"].shape != (len(rx), 2):
            raise ValueError(f"Invalid grid-transfer geometry: {path}")
    side = meta["inverse_side"]
    if (
        Y.shape != (len(rx), len(tx)) or mask.shape != Y.shape or mask.dtype != np.bool_
        or B.shape != (side**2, len(tx)) or S.shape != (len(rx), side**2)
        or centers.shape != (side**2, 2) or initial.shape != (side**2,)
        or any(size < 2*side-1 for size in kernel.shape)
        or not np.isfinite(Y).all() or np.any(Y[~mask] != 0.)
    ):
        raise ValueError(f"Invalid grid-transfer array layout: {path}")
    return _make_case(
        key, native_id, meta["suite"], meta["cohort"], B, S, Y, centers, (side, side), radius, k0,
        mask=mask, source_ids=tx, receiver_ids=rx, initial=initial, kernel=kernel,
        lower=meta["lower"], upper=meta["upper"], delta=meta["delta"], metadata=meta["public_timing_metadata"],
    )


def freeze_public(directory=DEFAULT_DIRECTORY, primary=DEFAULT_PRIMARY, native_bundle=SUPPLEMENT_BUNDLE):
    directory = Path(directory)
    manifest_path = directory / "MANIFEST.json"
    if manifest_path.exists():
        raise FileExistsError(f"Grid archive is already frozen: {manifest_path}")
    directory.mkdir(parents=True, exist_ok=True)
    archived_cohort = tuple(_registered(*_archive_locations(PARENTS[0])) +
                            _registered(*_archive_locations(PARENTS[-1])))
    if archived_cohort != PARENTS:
        raise ValueError(f"Complete cross-grid population differs from frozen roster: {archived_cohort}")
    native_rows = _manifest_entries(primary)
    observations, pairs = [], []
    for native_id in PARENTS:
        descriptor, pair = _build_one(native_id, native_bundle, directory, native_rows[native_id])
        observations.append(descriptor)
        pairs.append(pair)
    dump_json(manifest_path, {
        "schema": PUBLIC_SCHEMA, "paired_schema": PAIR_SCHEMA, "suite": "r13_r14_paired_inverse36",
        "observations": observations, "pairs": pairs, "independent_materials": len(pairs),
        "original_archives": "R13 data_public/fresh48 and R14 data_public/independent24",
        "generation_source": "Original 36^2 archived noisy data; same complex measurement arrays",
        "access": "Public NPZ member allowlist only. Ground truth loading lives in separate score action.",
        "native_archive_member_allowlist": sorted(ARCHIVE_FIELDS),
        "derived_packet_member_allowlist": sorted(PACKET_FIELDS),
    })
    return manifest_path


def _manifest_entries(path, paired=False):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["schema"] != PUBLIC_SCHEMA or (paired and data.get("paired_schema") != PAIR_SCHEMA):
        raise ValueError(f"Invalid public manifest: {path}")
    entries = {row["obs_key"]: row for row in data["observations"]}
    if len(entries) != len(data["observations"]) or (paired and tuple(entries) != GRID_IDS):
        raise ValueError(f"Invalid public observation roster: {path}")
    return entries


def _validate_all(args):
    from baseline_eval import ARMS, _check_pair, _file_record

    primary, grid = Path(args.primary), Path(args.directory) / "MANIFEST.json"
    by24, by36 = _manifest_entries(primary), _manifest_entries(grid, paired=True)
    unique_arms = set(args.arms)
    required_arms = set(ARMS) | {"iclm_vl", "vl_som_net"}
    if not required_arms <= unique_arms or len(args.arms) != len(unique_arms):
        raise ValueError("Both paired grids require all three historical arms and both learned arms")
    files = []
    for native in PARENTS:
        variants = (
            (24, native, args.predictions24, by24[native]),
            (36, native+SUFFIX, args.predictions36, by36[native+SUFFIX]),
        )
        for side, key, output, desc in variants:
            if desc["shape"] != [side, side] or desc["material_unit"] != native:
                raise ValueError(f"Wrong material pairing or grid shape: {key}")
            for arm in args.arms:
                _, proof = _check_pair(output, key, arm, args.backend, desc)
                files.append(dict(side=side, material_unit=native, **proof))
    return {
        "schema": SEAL_SCHEMA, "backend": args.backend, "arms": list(args.arms),
        "primary_manifest": _file_record(primary), "grid_manifest": _file_record(grid), "files": files,
    }


def seal_predictions(args):
    if args.seal.exists():
        raise FileExistsError(f"Prediction seal already exists: {args.seal}")
    combined = _validate_all(args)
    dump_json(args.seal, dict(combined, sealed_utc=datetime.now(timezone.utc).isoformat()))


def _common12(material, side):
    """Conservative block means on the shared 12x12 physical cell partition."""
    step = side // 12
    return material.reshape(12, step, 12, step).mean(axis=(1, 3)).ravel()


def _offline_materials(native_id):
    root, family = _archive_locations(native_id)
    path = root / "sealed_truth" / family / (native_id + ".npz")
    with np.load(path, allow_pickle=False) as z:
        coarse = np.asarray(z["material_coarse"], dtype=np.float64).ravel()
        fine = np.asarray(z["material_forward"], dtype=np.float64).ravel()
    for side, m in ((24, coarse), (36, fine)):
        if m.shape != (side**2,) or not np.isfinite(m).all():
            raise ValueError(f"Invalid side-{side} archived truth array: {path}")
    return {24: coarse, 36: fine, 12: _common12(fine, 36)}


def score_predictions(args):
    seal = json.loads(args.seal.read_text(encoding="utf-8"))
    current = _validate_all(args)
    if set(seal) != set(current) | {"sealed_utc"} or any(seal[k] != v for k, v in current.items()):
        raise ValueError("Paired grid forecasts changed after the combined prediction seal")

    # The first access to archived material arrays is below the complete seal check.
    from cpu_reference import score_material
    from eval_all_benchmarks import write_csv

    rows, previous, truth = [], None, None
    for entry in current["files"]:
        native, side, key = entry["material_unit"], entry["side"], entry["obs_key"]
        if previous != native:
            truth = _offline_materials(native)
            previous = native
        directory = args.predictions24 if side == 24 else args.predictions36
        rec = json.loads((directory / entry["receipt"]["name"]).read_text(encoding="utf-8"))
        with np.load(directory / entry["prediction"]["name"], allow_pickle=False) as p:
            material = np.asarray(p["material"], dtype=np.float64).ravel()
        local = score_material(material, truth[side], host=.1)
        common = score_material(_common12(material, side), truth[12], host=.1)
        row = {
            "material_unit": native, "obs_key": key, "inverse_side": side, "forward_side": 36,
            "arm": entry["arm"], "backend": args.backend, "native_material_GT": "material_coarse" if side == 24 else "material_forward",
            "high_quality": local["rel_l2"] <= .5 and local["iou"] >= .7,
            "uncontrolled": local["rel_l2"] > 1.5, "prediction_file": entry["prediction"]["name"],
            **local, **{f"common12_{name}": value for name, value in common.items()},
        }
        for metric in ("train_res", "phi", "wall_s", "CPU_s", "core_wall_s", "core_CPU_s", "input_wall_s", "updates"):
            row[metric] = rec.get(metric)
        rows.append(row)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.scores, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "seal", "score"))
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--primary", type=Path, default=DEFAULT_PRIMARY)
    parser.add_argument("--native-bundle", type=Path, default=SUPPLEMENT_BUNDLE)
    parser.add_argument("--predictions24", type=Path)
    parser.add_argument("--predictions36", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--arms", type=lambda names: tuple(names.split(",")))
    parser.add_argument("--backend", choices=("torch_cpu", "cuda_graph"))
    args = parser.parse_args()
    if args.action == "prepare":
        print(freeze_public(args.directory, args.primary, args.native_bundle))
        return
    if not all((args.predictions24, args.predictions36, args.seal, args.arms, args.backend)):
        parser.error("seal and score need both prediction directories, --seal, --arms, and --backend")
    if args.action == "seal":
        seal_predictions(args)
    elif args.scores is None:
        parser.error("score needs --scores")
    else:
        score_predictions(args)


if __name__ == "__main__":
    main()
