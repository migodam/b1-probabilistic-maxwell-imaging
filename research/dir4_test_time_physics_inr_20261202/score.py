"""Offline continuum material, physical-port and clustered paired scoring after sealing."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data_scoring import ScoringBatch
from em import Wave, PhysicsError, centers
from fields import Field, ParameterMap, Sampling
from fit import DESIGNS


PLOT_N = 192


def picture(m, high):
    n = m.shape[0]
    idx = ((np.arange(high)+.5)*n/high).astype(int)
    return m[np.ix_(idx, idx)]


def continuous_image(record, mats, latents, row, high=PLOT_N):
    index = row["array_index"]
    name = record["method"]
    if name not in DESIGNS or DESIGNS[name].field == "pixel":
        return picture(mats[index], high)
    design = DESIGNS[name]
    field = Field(design.field, record["box"][1], record["seed"], record["initial"], n=record["n"])
    mapping = ParameterMap(field, Sampling.build(record["n"], design.q), fixed_trunk=design.fixed_trunk)
    with torch.no_grad():
        return mapping.render(torch.from_numpy(latents[index]), tuple(row["phase"]), high)


def truth_image(info, record, high=PLOT_N):
    if record["metadata"]["lane"] == "base":
        from research.base_polarization_20261202.materials import contrast
        xy = centers(high, info["side"])
        return contrast(record["metadata"]["unit"], xy[:, 0], xy[:, 1]).reshape(high, high)
    if info["truth_fine"] is not None:
        return picture(info["truth_fine"], high)
    if info["truth_native"] is not None:
        return picture(info["truth_native"], high)
    return None


def material_metrics(image, truth, native, record, info):
    active = image >= .15
    data = {"maximum": float(image.max()), "p99": float(np.quantile(image, .99)),
            "above_0p15": float(active.mean()), "mean": float(image.mean())}
    if truth is None:
        return data
    delta = image - truth
    inside = truth >= .15
    data.update({"material": float(np.linalg.norm(delta)/np.linalg.norm(truth)),
                 "inside": float(np.linalg.norm(delta[inside])/np.linalg.norm(truth[inside])),
                 "background": float(np.sqrt(np.mean(image[~inside]**2))),
                 "inside_bias": float(image[inside].mean()/truth[inside].mean() - 1.),
                 "patch_area_iou": float(np.sum(inside & active)/np.sum(inside | active)),
                 "native": float(np.linalg.norm(native-info["truth_native"])/np.linalg.norm(info["truth_native"]))})
    if "truth_square" in info:
        mean_sq = info["truth_square"].mean()
        projection_sq = np.square(info["truth_native"]).mean()
        data["pixel_floor"] = float(np.sqrt(max(0., 1.-projection_sq/mean_sq)))
    return data


def candidates(record, prefixes):
    eligible = [row for row in record["rows"] if row.get("array_index") is not None]
    for budget in prefixes:
        legal = [row for row in eligible if row["wall"] <= budget]
        yield budget, min(legal, key=lambda row: row["loss"]) if legal else None


def held_metrics(material, info, *, backend="auto"):
    splits = info["holdouts"]
    if not splits:
        return {}
    problems = list(splits.values())
    incident = np.concatenate([p["b"] for p in problems], axis=1)
    ref = problems[0]
    placeholder = np.ones((incident.shape[1], ref["s"].shape[-2]), np.complex128)
    # The receiver assembly does not enter the state equation. Use one factor for
    # all admissible splitting geometries and form the exact ports below.
    base_receiver = ref["s"] if ref["s"].ndim == 2 else ref["s"][0]
    wave = Wave(dict(ref, b=incident, s=base_receiver, y_train=placeholder,
                     train_mask=np.ones(placeholder.shape, dtype=bool)), backend=backend)
    values = {f"{name}_count": int(data["train_mask"].sum()) for name,data in splits.items()}
    try:
        state = wave.solve(np.asarray(material))
    except PhysicsError as error:
        values.update({f"{name}_error": str(error) for name in splits})
        return values
    first = 0
    for name, data in splits.items():
        end = first+data["b"].shape[1]
        current = state.j[:, first:end]
        receiver = data["s"]
        if receiver.ndim == 2:
            pred = (receiver @ current).T
        else:
            pred = np.einsum("trp,pt->tr", receiver, current, optimize=False)
        mask, measured = data["train_mask"], data["y_train"]
        values[name] = float(np.linalg.norm((pred-measured)[mask]) / np.linalg.norm(measured[mask]))
        first = end
    return values


def score(args):
    batch = ScoringBatch(args.run, args.online)
    args.out.mkdir(exist_ok=True, parents=True)
    output = []
    images = {}
    pair_list = sorted(batch.pairs)
    previous, info, truth = None, None, None
    for number, (ident, method) in enumerate(pair_list, start=1):
        path = args.run/"lanes"/ident/method
        record = json.loads(path.with_suffix(".json").read_text())
        if ident != previous:
            info = batch.load(ident, method)
            truth = truth_image(info, record)
            previous = ident
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as result:
            mats, latents = result["mats"], result["latent"]
        cutoffs = sorted(set([x for x in args.prefixes if x < record["budget"]]+[record["budget"]]))
        cache, port_cache = {}, {}
        for prefix, row in candidates(record, cutoffs):
            item = dict(id=ident, unit=record["metadata"]["unit"], lane=record["metadata"]["lane"],
                        n=record["n"], condition=record["metadata"].get("condition", ident),
                        nominal_noise=record["metadata"].get("metadata", {}).get("noise_relative"),
                        method=method, prefix=prefix, arm_wall=record["wall"],
                        arm_cpu=record["cpu"], availability=info["availability"], audits=record["qualified"])
            if row is not None:
                idx = row["array_index"]
                item.update(loss=row["loss"], train=(2*row["loss"])**.5, paid=row["wall"],
                            step=row["step"], row=idx, max_linear_residual=row["residual"])
                if idx not in cache:
                    img = continuous_image(record, mats, latents, row)
                    details = material_metrics(img, truth, mats[idx], record, info)
                    cache[idx] = details, img
                details, img = cache[idx]
                item.update(details)
                if (prefix == cutoffs[-1] or args.all_port_prefixes) and not args.skip_ports:
                    if idx not in port_cache:
                        port_cache[idx] = held_metrics(mats[idx], info)
                    item.update(port_cache[idx])
                if args.images and prefix == cutoffs[-1]:
                    images[f"{ident}::{method}"] = img.astype(np.float32)
                    if truth is not None:
                        images[f"{ident}::true"] = truth.astype(np.float32)
            output.append(item)
        if number % 25 == 0 or number == len(pair_list):
            print(f"Scored {number}/{len(pair_list)} sealed pairs", flush=True)
    csv_write(args.out/"scores.csv", output)
    json_write(args.out/"paired.json", paired(output))
    if args.images:
        np.savez_compressed(args.out/"images.npz", **images)


def paired(rows, anchor="rff"):
    index = {(r["lane"], r["n"], r["prefix"], r["id"], r["method"]): r for r in rows}
    results = []
    for (lane, n, prefix, ident, method), compare in index.items():
        if method == anchor:
            continue
        base = index.get((lane, n, prefix, ident, anchor))
        if base is None:
            continue
        for metric in ("material", "inside", "background", "train", "source", "receiver", "joint", "independent"):
            if metric not in compare or metric not in base:
                continue
            results.append((lane, n, prefix, method, metric, base["unit"], base[metric]-compare[metric]))
    conditions = defaultdict(lambda: defaultdict(list))
    for lane, n, prefix, method, metric, unit, delta in results:
        conditions[lane, n, prefix, method, metric][unit].append(delta)
    out = []
    generator = np.random.default_rng(1120261202)
    for (lane, n, prefix, method, metric), groups in sorted(conditions.items()):
        per_unit = np.array([np.mean(v) for v in groups.values()])
        counts = np.concatenate([np.asarray(v) for v in groups.values()])
        size = len(per_unit)
        interval = None if size < 2 else np.quantile(
            generator.choice(per_unit, size=(10000, size), replace=True).mean(axis=1), [.025, .975]).tolist()
        out.append(dict(lane=lane, n=n, prefix=prefix, anchor=anchor, comparison=method, metric=metric,
                        units=size, pairs=len(counts), mean=float(per_unit.mean()), ci95=interval,
                        wins=int((counts < 0).sum()), ties=int((counts == 0).sum()),
                        losses=int((counts > 0).sum())))
    return out


def csv_write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--online", type=Path, default=Path(__file__).resolve().parent/"data/online")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefixes", type=float, nargs="+", default=(3., 8., 15., 30.))
    p.add_argument("--all-port-prefixes", action="store_true")
    p.add_argument("--skip-ports", action="store_true")
    p.add_argument("--images", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    score(args)


if __name__ == "__main__":
    main()
