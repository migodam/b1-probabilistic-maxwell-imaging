"""Stage a data-only reproduction bundle, or restore local run inputs from it."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np
from threadpoolctl import threadpool_limits

from data import DATA, HERE, PUBLIC_FIELDS, load_online, path_safe_id, verify_online


SCHEMA = "dir3_portable_inputs_1"
OPERATOR_FIELDS = ("S", "centers", "shape", "k0", "radius", "kernel0")
OFFLINE_TEMPLATE_FIELDS = ("B", "train_mask", "source_only", "receiver_only", "double", "joint_physical",
                           "source_ids", "receiver_ids", "tx_geometry", "rx_geometry")
VIEW_FIELDS = ("online_source_ids", "online_receiver_ids", "lower", "upper", "loss", "m_init", "tx_kind", "measured")
FOLDS = ("train_mask", "source_only", "receiver_only", "double")
BUNDLE = HERE / "reproduction"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_arrays(path, required=None):
    with np.load(path, allow_pickle=False) as arrays:
        if required is not None and set(arrays.files) != set(required):
            raise ValueError(f"Unexpected array fields in {path}")
        return {name: arrays[name] for name in arrays.files}


def write_arrays(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def array_path(base, branch, oid):
    return base / branch / f"{path_safe_id(oid)}.npz"


def compare_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)))


def assert_same_arrays(oid, branch, rebuilt, reference):
    if set(rebuilt) != set(reference):
        raise ValueError(f"{oid}/{branch} fields changed: {set(rebuilt) ^ set(reference)}")
    for name, value in rebuilt.items():
        if not compare_bits(value, reference[name]):
            raise ValueError(f"{oid}/{branch}/{name} did not reconstruct bitwise")


def required_raw(directory, views):
    files = {}
    for name in sorted({view["raw_basename"] for view in views.values()}):
        if name != Path(name).name or not name.endswith(".exp"):
            raise ValueError(f"Invalid expected .exp file basename {name!r}")
        matches = [path for path in directory.rglob(name) if path.is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} under {directory}, found {len(matches)}")
        files[name] = matches[0]
    return files


def parse_scatter(raw, frequency_ghz, nt, nr):
    if raw.ndim != 2 or raw.shape[1] != 7 or not np.isfinite(raw).all():
        raise ValueError("Official Fresnel .exp format has seven finite columns")
    rows = raw[raw[:, 2] == frequency_ghz]
    ids = rows[:, :2].astype(np.int64)
    if not len(rows) or not np.array_equal(rows[:, :2], ids):
        raise ValueError(f"Missing frequency {frequency_ghz:g} GHz or noninteger angle IDs")
    source, receiver = ids.T - 1
    if (not np.all((0 <= source) & (source < nt)) or not np.all((0 <= receiver) & (receiver < nr))
            or len(np.unique(receiver * nt + source)) != len(rows)):
        raise ValueError("Physical channel IDs are duplicated or outside the frozen acquisition")
    y = np.full((nr, nt), np.nan + 1j * np.nan)
    y[receiver, source] = np.conj((rows[:, 3] + 1j * rows[:, 4]) - (rows[:, 5] + 1j * rows[:, 6]))
    return y


def reconstruct(view, operator, template, raw_y):
    full = {name: template[name] for name in OFFLINE_TEMPLATE_FIELDS}
    train = full["train_mask"]
    rx, tx = template["online_receiver_ids"], template["online_source_ids"]
    active_rx, active_tx = np.flatnonzero(train.any(axis=1)), np.flatnonzero(train.any(axis=0))
    if not np.array_equal(rx, active_rx) or not np.array_equal(tx, active_tx):
        raise ValueError("The frozen train mask and physical axis IDs disagree")
    kept = np.logical_or.reduce([full[fold] for fold in FOLDS])
    if raw_y.shape != kept.shape or not np.isfinite(raw_y[kept]).all():
        raise ValueError("Official .exp file is missing a frozen train or scoring port")
    selected = np.ix_(rx, tx)
    local_mask = train[selected]
    fit_y = np.where(local_mask, raw_y[selected], 0.)
    ratio = view["working_radius_relative"]
    radius = np.nan if ratio is None else ratio * float(np.linalg.norm(fit_y))
    online = {name: operator[name] for name in OPERATOR_FIELDS if name != "S"}
    online.update({name: template[name] for name in VIEW_FIELDS if not name.startswith("online_")})
    online.update(B=full["B"][:, tx], S=operator["S"][rx], Y=fit_y, mask=local_mask, delta=np.asarray(radius),
                  source_ids=tx, receiver_ids=rx, tx_geometry=full["tx_geometry"][tx], rx_geometry=full["rx_geometry"][rx])
    offline = full | {"S": operator["S"], "Y": np.where(kept, raw_y, 0.)}
    verify_online(online)
    return online, offline


def separate_destination(source, destination):
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Keep the portable bundle and local run data in separate directories")


def stage(root, bundle, raw_directory=None):
    separate_destination(root, bundle)
    index = read_json(root / "manifest.json")
    operators = defaultdict(list)
    views = {}
    synthetic = 0
    records = []
    partitions = ("online", "offline")
    for row in index["observations"]:
        oid = path_safe_id(row["id"])
        if not row["measured"]:
            for part in partitions:
                target = array_path(bundle / "data", part, oid)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(array_path(root, part, oid), target)
            synthetic += 1
            records.append(row)
            continue
        online = load_online(oid, root)
        offline = read_arrays(array_path(root, "offline", oid), (*OFFLINE_TEMPLATE_FIELDS, "S", "Y"))
        frequency = float(row["frequency_hz"] / 1e9)
        operator = {name: online[name] for name in OPERATOR_FIELDS if name != "S"} | {"S": offline["S"]}
        for slot, candidate in enumerate(operators[frequency]):
            if all(compare_bits(operator[name], candidate[name]) for name in OPERATOR_FIELDS):
                break
        else:
            slot = len(operators[frequency])
            operators[frequency].append(operator)
            write_arrays(bundle / "fresnel_templates/operators" / f"{frequency:g}GHz_{slot}.npz", operator)
        view = {name: offline[name] for name in OFFLINE_TEMPLATE_FIELDS}
        view.update({name: online[name] for name in VIEW_FIELDS if not name.startswith("online_")})
        view.update(online_source_ids=online["source_ids"], online_receiver_ids=online["receiver_ids"])
        write_arrays(array_path(bundle / "fresnel_templates", "views", oid), view)
        views[oid] = dict(raw_basename=Path(row["raw_source"]).name, frequency_ghz=frequency,
                          operator=f"{frequency:g}GHz_{slot}",
                          working_radius_relative=.15 if row["delta"] is not None else None)
        records.append(row | {"delta": None})
    write_json(bundle / "manifest.json", index | {"observations": records})
    config = dict(schema=SCHEMA, synthetic_records=synthetic, measured=views,
                  shared_measured_operator_templates=sum(map(len, operators.values())))
    write_json(bundle / "portable_config.json", config)
    if raw_directory is not None:
        verified = restore(bundle, raw_directory, reference=root)
        write_json(bundle / "PORTABLE_AUDIT.json", verified)
    return footprint(bundle, config)


def restore(bundle, raw_directory, *, output=None, reference=None):
    if output is None and reference is None:
        raise ValueError("Choose a local output directory or a reference to verify")
    config = read_json(bundle / "portable_config.json")
    if config["schema"] != SCHEMA:
        raise ValueError("Unsupported portable input bundle implementation")
    index = read_json(bundle / "manifest.json")
    views = config["measured"]
    primary_files = required_raw(raw_directory, views)
    file_data = {name: np.loadtxt(path, comments="#") for name, path in primary_files.items()}
    operators = {}
    fields = {}
    records = []
    verified_views = []
    for row in index["observations"]:
        oid = path_safe_id(row["id"])
        if not row["measured"]:
            for part in ("online", "offline"):
                packaged = array_path(bundle / "data", part, oid)
                if output is not None:
                    target = array_path(output, part, oid)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(packaged, target)
            records.append(row)
            continue
        view = views[oid]
        name = path_safe_id(view["operator"])
        if name not in operators:
            path = array_path(bundle / "fresnel_templates", "operators", name)
            operators[name] = read_arrays(path, OPERATOR_FIELDS)
        template = read_arrays(array_path(bundle / "fresnel_templates", "views", oid),
                               (*OFFLINE_TEMPLATE_FIELDS, *VIEW_FIELDS))
        key = view["raw_basename"], view["frequency_ghz"]
        nr, nt = template["train_mask"].shape
        if key not in fields:
            fields[key] = parse_scatter(file_data[key[0]], key[1], nt, nr)
        online, offline = reconstruct(view, operators[name], template, fields[key])
        if reference is not None:
            assert_same_arrays(oid, "online", online, read_arrays(array_path(reference, "online", oid), PUBLIC_FIELDS))
            assert_same_arrays(oid, "offline", offline, read_arrays(array_path(reference, "offline", oid)))
            verified_views.append(oid)
        if output is not None:
            write_arrays(array_path(output, "online", oid), online)
            write_arrays(array_path(output, "offline", oid), offline)
        delta = online["delta"].item()
        records.append(row | {"delta": delta if np.isfinite(delta) else None})
    if output is not None:
        write_json(output / "manifest.json", index | {"observations": records})
    return dict(measured_records=len(views), measured_all_fields_bitwise_verified=len(verified_views),
                frozen_observations=len(records), raw_file_basenames=sorted(primary_files),
                raw_file_frequency_pairs=len(fields), verified_ids=verified_views)


def footprint(bundle, config):
    def byte_count(path):
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())

    return dict(bytes_total=byte_count(bundle), bytes_synthetic=byte_count(bundle / "data"),
                bytes_measured_templates=byte_count(bundle / "fresnel_templates"),
                synthetic_observations=config["synthetic_records"], measured_observations=len(config["measured"]),
                shared_measured_operator_templates=config["shared_measured_operator_templates"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("stage", help="Export synthetic inputs and geometry-only Fresnel templates")
    pack.add_argument("--data", type=Path, default=DATA)
    pack.add_argument("--bundle", type=Path, default=BUNDLE)
    pack.add_argument("--verify-raw-dir", type=Path, help="Verify all reconstructed Fresnel arrays against local data")
    unpack = commands.add_parser("restore", help="Combine the bundle and original .exp files into local arrays")
    unpack.add_argument("--bundle", type=Path, default=BUNDLE)
    unpack.add_argument("--raw-dir", type=Path, required=True)
    unpack.add_argument("--output", type=Path, default=HERE / "data_reproduced")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        if args.command == "stage":
            receipt = stage(args.data, args.bundle, args.verify_raw_dir)
        else:
            separate_destination(args.bundle, args.output)
            receipt = restore(args.bundle, args.raw_dir, output=args.output)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
