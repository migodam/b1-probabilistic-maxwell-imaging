"""Replay fixed sealed Base reconstructions with independent finite-volume Maxwell."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.func import functional_call

from data_online import BASE, DEFAULT_OUT, ROOT, base_operators, fit_fields, read_json, read_npz
from data_online import square_grid, write_json, write_npz
from data_scoring import ScoringBatch, area_project
from em import Wave
from fields import Field, ParameterMap, Sampling
from fit import DESIGNS


AREA_GRID = 192
PITCHES = (73, 109)
GRID_VIEWS = ((32, 1), (32, 3), (48, 3))


class FixedField:
    def __init__(self, record, row, result):
        method, index = record["method"], row["array_index"]
        self.pixel = np.asarray(result["mats"][index])
        self.field = None
        self.max_difference = None
        if method not in DESIGNS or DESIGNS[method].field == "pixel":
            return
        design = DESIGNS[method]
        self.phase = tuple(row["phase"])
        self.field = Field(design.field, record["box"][1], record["seed"],
                           record["initial"], n=record["n"])
        vector = torch.from_numpy(result["latent"][index])
        named = list(self.field.named_parameters())
        chunks = vector.split([p.numel() for _, p in named])
        self.named = {name: vals.reshape(p.shape) for (name, p), vals in zip(named, chunks, strict=True)}
        mapping = ParameterMap(self.field, Sampling.build(record["n"], design.q))
        with torch.no_grad():
            recreated = mapping.material(vector, self.phase).numpy().reshape(self.pixel.shape)
        self.max_difference = float(np.max(np.abs(recreated - self.pixel)))
        if self.max_difference > 2e-12:
            raise ValueError("Archived material does not match its fixed latent checkpoint")

    @torch.no_grad()
    def view(self, n, q):
        if self.field is None:
            return area_project(self.pixel, n)
        sampling = Sampling.build(n, q)
        band, sharpness, cutoff = self.phase
        values = [functional_call(self.field, self.named, (xy, band, sharpness))
                  for xy in sampling.coordinates.split(8192)]
        return sampling.integrate(torch.cat(values), cutoff).numpy().reshape(n, n)


def relative(values, reference):
    return float(np.linalg.norm(values - reference) / max(np.linalg.norm(reference), 1e-300))


def port_errors(values, comparable, masks):
    return {branch: relative(values[mask], comparable[mask]) for branch, mask in masks.items()}


def geometry_masks(nr, ns, tx_train, rx_train):
    tx_out = np.setdiff1d(np.arange(ns), tx_train)
    rx_out = np.setdiff1d(np.arange(nr), rx_train)
    return {"full": np.ix_(np.arange(nr), np.arange(ns)),
            "clean_fit": np.ix_(rx_train, tx_train),
            "source": np.ix_(rx_train, tx_out), "receiver": np.ix_(rx_out, tx_train),
            "joint": np.ix_(rx_out, tx_out)}


def vie_prediction(fit, n, material, theta, rx_xy, rx_pol, clean):
    b, s, kernel = base_operators(n, float(fit["side"]), float(fit["k"]), "TM",
                                  theta, rx_xy, rx_pol)
    fields = fit_fields(clean, np.ones_like(clean, dtype=bool),
                        np.arange(len(theta)), np.arange(len(rx_xy)))
    wave = Wave(dict(fit, **fields, n=n, b=b, s=s, kernel=kernel), backend="auto")
    start = perf_counter()
    state = wave.solve(material)
    return state.y.T, dict(wall_s=perf_counter() - start, residual=state.residual, calls=dict(wave.counts))


def fvm_prediction(pitch, material, theta, rx_xy, rx_pol):
    base_src = ROOT / "research/base_polarization_20261202"
    if str(base_src) not in sys.path:
        sys.path.insert(0, str(base_src))
    from fine import Fine

    start = perf_counter()
    fvm = Fine(pitch)
    _, scattered, cost = fvm.solve_case("TM", theta, cell_m=material.T.copy())
    prediction = fvm.ports("TM", scattered, rx_xy, rx_pol)
    cost.update(complete_wall_s=perf_counter() - start)
    if cost["residual"] > 1e-8:
        raise ValueError(f"Independent {pitch} points/λ solve has residual {cost['residual']:.3g}")
    return prediction, cost


def material_scores(image, unit, side):
    from research.base_polarization_20261202.materials import contrast, moments

    points = square_grid(AREA_GRID, side)
    reference = contrast(unit, points[:, 0], points[:, 1]).reshape(AREA_GRID, AREA_GRID)
    selected = reference >= .15
    out = dict(full=relative(image, reference), inside=relative(image[selected], reference[selected]),
               background_rms=float(np.sqrt(np.mean(image[~selected]**2))))
    for n in (32, 48):
        stats = moments(unit, n, sub=32)
        energy = stats["square"].mean()
        floor = (energy - np.square(stats["mean"]).mean()) / energy
        out[f"pixel_floor_{n}"] = float(np.sqrt(max(0., floor)))
    return out


def replay(job):
    run, online, output, ident, method, pitches = job
    torch.set_num_threads(1)
    batch = ScoringBatch(run, online)
    if (ident, method) not in batch.pairs:
        raise PermissionError(f"Missing required seal entry {(ident, method)}")
    name = f"{ident}__{method}"
    path = output / f"{name}.json"
    arrays_path = output / f"{name}.npz"
    if path.is_file() and arrays_path.is_file():
        old = read_json(path)
        if old["pitches"] == list(pitches) and old["run"] == str(run.resolve()):
            return old
    row = batch.entries[ident]
    online_fit = read_npz(online / f"{ident}.npz")
    file = batch.run_root / "lanes" / ident / method
    record = read_json(file.with_suffix(".json"))
    legal = [r for r in record["rows"] if r.get("array_index") is not None and r["wall"] <= record["budget"]]
    if not legal:
        return dict(id=ident, method=method, unit=row["unit"], status="no paid qualified candidate")
    chosen = min(legal, key=lambda r: r["loss"])
    model = FixedField(record, chosen, read_npz(file.with_suffix(".npz")))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from research.base_polarization_20261202.materials import acquisition

    theta, rx_xy, rx_pol, tx_train, rx_train = acquisition()
    with np.load(BASE / "offline" / f"{row['parent_id']}.npz", allow_pickle=False) as raw:
        clean = raw["clean"]
    masks = geometry_masks(len(rx_xy), len(theta), tx_train, rx_train)
    start = perf_counter()
    image = model.view(AREA_GRID, 3)
    score = material_scores(image, row["unit"], float(online_fit["side"]))
    output_arrays = dict(material_area192=image)
    fvm = {}
    for ppw in pitches:
        key = str(ppw)
        pred, cost = fvm_prediction(ppw, image, theta, rx_xy, rx_pol)
        fvm[key] = dict(original_material_ports=port_errors(pred, clean, masks), cost=cost)
        output_arrays[f"fvm{ppw}"] = pred
    reference = output_arrays[f"fvm{pitches[-1]}"]
    if len(pitches) > 1:
        fvm[str(pitches[0])]["vs_fine_candidate"] = port_errors(output_arrays[f"fvm{pitches[0]}"], reference, masks)
    vie = {}
    for n, q in GRID_VIEWS:
        key = f"vie{n}_q{q}"
        material = model.view(n, q)
        pred, cost = vie_prediction(online_fit, n, material, theta, rx_xy, rx_pol, clean)
        output_arrays[key] = pred
        output_arrays[f"material{n}_q{q}"] = material
        vie[key] = dict(original_material_ports=port_errors(pred, clean, masks),
                        vs_fine_candidate=port_errors(pred, reference, masks), cost=cost,
                        material=relative(area_project(material, AREA_GRID), image))
    write_npz(arrays_path, **output_arrays)
    result = dict(id=ident, unit=row["unit"], method=method, pitches=list(pitches),
                  run=str(run.resolve()), training_grid=record["n"], replay_area_grid=AREA_GRID,
                  status="qualified", checkpoint_index=chosen["array_index"],
                  checkpoint_paid_s=chosen["wall"], checkpoint_train_error=float(np.sqrt(2 * chosen["loss"])),
                  checkpoint_max_render_difference=model.max_difference,
                  material=score, fvm=fvm, vie=vie, postscore_wall_s=perf_counter() - start)
    write_json(path, result)
    return result


def summarize(out, records):
    columns = ("unit", "method", "training_grid", "status", "material", "inside", "background_rms",
               "pixel_floor_32", "pixel_floor_48", "q1_32_to_fvm_joint", "q3_32_to_fvm_joint",
               "q3_48_to_fvm_joint", "fvm_joint", "fvm_mesh_difference_joint")
    table = out / "subpixel.csv"
    temporary = table.with_suffix(".partial.csv")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in records:
            entry = {key: row.get(key) for key in columns[:4]}
            if row["status"] == "qualified":
                detail = row["material"]
                check, fine = str(row["pitches"][0]), str(row["pitches"][-1])
                fvm = row["fvm"]
                entry.update(material=detail["full"], inside=detail["inside"],
                             background_rms=detail["background_rms"], pixel_floor_32=detail["pixel_floor_32"],
                             pixel_floor_48=detail["pixel_floor_48"],
                             q1_32_to_fvm_joint=row["vie"]["vie32_q1"]["vs_fine_candidate"]["joint"],
                             q3_32_to_fvm_joint=row["vie"]["vie32_q3"]["vs_fine_candidate"]["joint"],
                             q3_48_to_fvm_joint=row["vie"]["vie48_q3"]["vs_fine_candidate"]["joint"],
                             fvm_joint=fvm[fine]["original_material_ports"]["joint"],
                             fvm_mesh_difference_joint=fvm[check].get("vs_fine_candidate", {}).get("joint"))
            writer.writerow(entry)
    temporary.replace(table)
    write_json(out / "summary.json", dict(records=records))


def plot(out, records, filename="subpixel.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in records if r["status"] == "qualified"]
    if not rows:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, max(4., len(rows)*.35)), layout="constrained")
    y = np.arange(len(rows))
    names = [f"{r['unit']}  {r['method']}" for r in rows]
    for index, (n, q) in enumerate(GRID_VIEWS):
        vals = [r["vie"][f"vie{n}_q{q}"]["vs_fine_candidate"]["joint"] for r in rows]
        left.scatter(100*np.asarray(vals), y, label=f"{n}², {q}×{q} quadrature", marker=("o", "s", "^")[index])
    left.set(xlabel="VIE vs independent candidate FVM\njoint-held field relative error (%)",
             yticks=y, yticklabels=names)
    left.legend(fontsize=8)
    right.scatter([100*r["material"]["full"] for r in rows], y, label="reconstruction", marker="o")
    right.scatter([100*r["material"]["pixel_floor_32"] for r in rows], y,
                  label="32² pixel floor", marker="|")
    right.set(xlabel="Material relative error (%)", yticks=y, yticklabels=[])
    right.legend(fontsize=8)
    for axis in (left, right):
        axis.grid(axis="x", alpha=.25)
        axis.invert_yaxis()
    fig.savefig(out / filename, dpi=160)
    plt.close(fig)


def plot_materials(out, records):
    """Use the same physical axes and dielectric-contrast scale on every specimen."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from research.base_polarization_20261202.materials import contrast

    indexed = {(r["unit"], r["method"]): r for r in records if r["status"] == "qualified"}
    views = ("rff_q3", "dbim_tv")
    units = ("shell", "corner_gap", "sparse", "gaussian", "ellipse")
    units = [unit for unit in units if all((unit, method) in indexed for method in views)]
    if not units:
        return
    fig, axes = plt.subplots(len(units), 3, figsize=(7.5, 2.2*len(units)), layout="constrained",
                             squeeze=False)
    geometry = square_grid(AREA_GRID, 2.)
    for j, unit in enumerate(units):
        exact = contrast(unit, geometry[:, 0], geometry[:, 1]).reshape(AREA_GRID, AREA_GRID)
        images = [exact]
        for method in views:
            row = indexed[unit, method]
            arrays = out / f"{row['id']}__{method}.npz"
            with np.load(arrays, allow_pickle=False) as file:
                images.append(file["material_area192"])
        for i, image in enumerate(images):
            axis = axes[j, i]
            rendered = axis.imshow(image.T, origin="lower", extent=(-1., 1., -1., 1.),
                                   vmin=0., vmax=6.5, cmap="magma", interpolation="nearest")
            axis.set_xticks((-1, 0, 1), labels=("-1", "0", "1") if j == len(units)-1 else [])
            axis.set_yticks((-1, 0, 1), labels=("-1", "0", "1") if i == 0 else [])
            if i == 0:
                axis.set_ylabel(unit.replace("_", " "))
    for axis, title in zip(axes[0], ("Analytic material", "RFF 3×3", "DBIM + TV"), strict=True):
        axis.set_title(title)
    fig.colorbar(rendered, ax=axes, shrink=.65, label="Dielectric contrast εᵣ − 1")
    fig.savefig(out / "subpixel_materials.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--online", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+",
                        default=("rff", "rff_q3", "dbim_tv", "soft_cie", "hard_cie", "nie", "som"))
    parser.add_argument("--pitches", type=int, nargs="+", default=PITCHES)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if list(args.pitches) != sorted(set(args.pitches)):
        raise ValueError("List increasing, distinct finite-volume meshes")
    args.out.mkdir(parents=True, exist_ok=True)
    batch = ScoringBatch(args.run, args.online)
    eligible = [(ident, method) for ident, method in batch.pairs if method in args.methods
                and batch.entries[ident]["lane"] == "base" and batch.entries[ident]["pol"] == "TM"]
    units = ("shell", "corner_gap", "sparse", "gaussian", "ellipse")

    def priority(pair):
        ident, method = pair
        order = args.methods.index(method)
        return order // 2, units.index(batch.entries[ident]["unit"]), order

    eligible.sort(key=priority)
    jobs = [(args.run, args.online, args.out, ident, method, tuple(args.pitches)) for ident, method in eligible]
    if not jobs:
        raise ValueError("The selected seal has no matching Base TM candidates")
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(replay, job): job for job in jobs}
        for future in as_completed(futures):
            _, _, _, ident, method, _ = futures[future]
            try:
                row = future.result()
            except (RuntimeError, ValueError, OSError) as error:
                row = dict(id=ident, method=method, unit=batch.entries[ident]["unit"],
                           status="postscore replay error", error=str(error))
            records.append(row)
            print(f"{row['unit']} {row['method']}: {row['status']}", flush=True)
            summarize(args.out, sorted(records, key=lambda item: (item["unit"], item["method"])))
    records.sort(key=lambda item: (item["unit"], item["method"]))
    summarize(args.out, records)
    plot(args.out, records)
    plot_materials(args.out, records)


if __name__ == "__main__":
    main()
