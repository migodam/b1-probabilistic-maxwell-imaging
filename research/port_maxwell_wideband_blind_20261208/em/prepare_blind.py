"""Generate independent spectral references and the legally visible 3D wave packets."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from acquisition import independent_noise, make_fixture, qualify_pair, records_at
from blind_models import SIGMA, OBS_BLOCKS, frequency_for, make_array, select_array, upper_indices
from mac_memory_slot import reserve_mac_memory_slot
from phantoms import contrast, make_object


HERE = Path(__file__).resolve().parent


def preview(args):
    material = make_object(0, "dev")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for gap in args.gap:
        for scheme in args.scheme:
            for n in args.n:
                array = make_array(gap, args.loss, args.reference)
                for block in args.blocks:
                    fixture = make_fixture(n, array, block, scheme, args.workers, fixed_tuner=args.fixed_tuner)
                    record = records_at(fixture, block, contrast(fixture.points, material, fixture.frequency))
                    mask = upper_indices(fixture.array, block, group="cross")
                    spread = (record["waves"]-record["drop_feedback"])[:, mask[0], mask[1]]
                    rms = np.sqrt(np.mean(abs(spread)**2))
                    values = {name: value for name, value in record.items() if np.ndim(value) == 0}
                    row = dict(gap=gap, scheme=scheme, n=n, block=block, cross_feedback_sigma=float(rms/SIGMA),
                               dz_norm=float(np.linalg.norm(record["dz"], 2)),
                               loop_norm=float(np.linalg.norm(np.linalg.solve(record["z"], record["dz"]), 2)),
                               **values)
                    records.append(row)
                    np.savez_compressed(out / f"{scheme}_n{n}_gap{gap:.3f}_{block}.npz", **record)
                    (out / "dev_preview.json").write_text(json.dumps(records, indent=2) + "\n")
                    print(json.dumps(row), flush=True)


def collect_arrays(args, block, phantoms, base, directory):
    per_grid = []
    instrument = select_array(base, block)
    for scheme in args.scheme:
        lattice = args.pulse_n if scheme.startswith("pulse") and args.pulse_n else args.n
        for n in lattice:
            file_id = f"{block}_{scheme}_{n}"
            fixture = None
            observations = {}
            for sample, phantom in phantoms.items():
                save_to = directory / f"{sample}__{file_id}.npz"
                record = None
                if save_to.exists():
                    try:
                        with np.load(save_to) as archive:
                            record = {k: archive[k] for k in archive.files}
                    except (OSError, EOFError, BadZipFile):
                        save_to.rename(save_to.with_suffix(".interrupted.npz"))
                    if record is not None and "centers" in record:
                        same = (np.array_equal(record["centers"], instrument.centers)
                                and np.array_equal(record["widths"], instrument.widths)
                                and np.array_equal(record["axes"], instrument.axes)
                                and record["frequency"] == frequency_for(block)
                                and record["reference"] == instrument.reference)
                        if not same:
                            raise ValueError(f"Existing checkpoint has a different acquisition fixture: {save_to}")
                if record is None:
                    if fixture is None:
                        fixture = make_fixture(n, base, block, scheme, args.workers, fixed_tuner=args.fixed_tuner)
                    chi = contrast(fixture.points, phantom, fixture.frequency)
                    record = records_at(fixture, block, chi)
                    temporary = save_to.with_suffix(".partial.npz")
                    np.savez_compressed(temporary, **record)
                    temporary.replace(save_to)
                observations[sample] = record
                print(f"{sample} {file_id}  {float(record['wall_seconds']):.2f}s, original state "
                      f"{float(record['residual']):.2e}", flush=True)
            per_grid.append((scheme, n, observations))
    return per_grid


def qualify(per_grid, sample, array, block, schemes):
    reference_scheme, reference_n, finest = per_grid[-1]
    comparisons = []
    for method in schemes:
        grid = [(n, arrays) for s, n, arrays in per_grid if method == s]
        for (low, coarse), (high, fine) in zip(grid[:-1], grid[1:]):
            pair = qualify_pair(coarse[sample], fine[sample], array, block)
            comparisons.append({"method": method, "coarse": low, "fine": high, "groups": pair,
                                "final": high == grid[-1][0]})
    if len(schemes) > 1:
        low_method, low, coarse = [(m, n, arrays) for m, n, arrays in per_grid if m != reference_scheme][-1]
        cmp = qualify_pair(coarse[sample], finest[sample], array, block)
        comparisons.append({"method": f"{low_method}_vs_{reference_scheme}", "coarse": low,
                            "fine": reference_n, "groups": cmp, "final": True})
    conditions = [item["grid_sigma"] for row in comparisons if row["final"] for item in row["groups"]]
    return dict(qualified=bool(len(schemes) > 1 and conditions and max(conditions) <= .25),
                max_grid_sigma=max(conditions) if conditions else None, comparisons=comparisons,
                strictly_passive=bool(float(finest[sample]["minimum_hermitian_impedance"]) > 0 and
                                      float(finest[sample]["maximum_raw_scattering_sv"]) < 1))


def acquire(args):
    out = args.out
    files = {kind: out / kind for kind in ("reference", "legal", "co_only", "sealed")}
    for directory in files.values():
        directory.mkdir(parents=True, exist_ok=True)
    phantoms = {f"pmwb3d_{args.cohort}_{index:02d}": make_object(index, args.cohort) for index in args.indices}
    base = make_array(args.gap[0], args.loss, args.reference)
    quals = {key: {"gap_to_reconstruction_window_lambda0": args.gap[0], "blocks": {}, "valid": None} for key in phantoms}
    original = {key: {"truth_" + prop: arr for prop, arr in material.items()} for key, material in phantoms.items()}
    legal = {key: {} for key in phantoms}
    co_data = {key: {} for key in phantoms}
    for band, block in enumerate(args.blocks):
        per_grid = collect_arrays(args, block, phantoms, base, files["reference"])
        reference_scheme, reference_n, finest = per_grid[-1]
        chosen_array = select_array(base, block)
        for sample in phantoms:
            index = int(sample.rsplit("_", 1)[-1])
            quals[sample]["blocks"][block] = qualify(per_grid, sample, chosen_array, block, args.scheme)
            exact = finest[sample]["waves"]
            seed = (6030 if args.cohort == "dev" else 9078) + index * 100 + band
            measured = exact + independent_noise(exact, seed)
            i, j = upper_indices(chosen_array, block)
            original[sample].update({f"{block}_fine_waves": exact[:, i, j], f"{block}_observed": measured[:, i, j],
                                     f"{block}_dz": finest[sample]["dz"], f"{block}_zb": finest[sample]["z"]})
            if block.startswith("T"):
                legal[sample][block] = measured[:, i, j]
                i, j = upper_indices(chosen_array, block, arm="co_only")
                co_data[sample][block] = measured[:, i, j]
        (out / "qualification.json").write_text(json.dumps(quals, indent=2) + "\n")

    for identifier in phantoms:
        qual = quals[identifier]
        qual["valid"] = all(block["qualified"] and block["strictly_passive"] for block in qual["blocks"].values())
        metadata = {"observation_id": identifier, "sigma": SIGMA, "gap": args.gap[0],
                    "loss": args.loss, "reference": args.reference, "fixed_tuner": args.fixed_tuner,
                    "field_reference": reference_scheme, "field_reference_n": reference_n,
                    "qualified": qual["valid"]}
        np.savez_compressed(files["sealed"] / f"{identifier}.npz", **original[identifier])
        np.savez_compressed(files["legal"] / f"{identifier}.npz", **metadata, **legal[identifier])
        np.savez_compressed(files["co_only"] / f"{identifier}.npz", **metadata, **co_data[identifier])
    (out / "qualification.json").write_text(json.dumps(quals, indent=2) + "\n")


def references(args):
    out = args.out / "reference"
    out.mkdir(parents=True, exist_ok=True)
    phantoms = {f"pmwb3d_{args.cohort}_{index:02d}": make_object(index, args.cohort) for index in args.indices}
    base = make_array(args.gap[0], args.loss, args.reference)
    for block in args.blocks:
        collect_arrays(args, block, phantoms, base, out)


if __name__ == "__main__":
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument("stage", choices=["preview", "acquire", "references"])
    par.add_argument("--cohort", choices=["dev", "blind"], default="dev")
    par.add_argument("--indices", nargs="+", type=int, default=[0])
    par.add_argument("--n", nargs="+", type=int, default=[12])
    par.add_argument("--pulse-n", nargs="+", type=int)
    par.add_argument("--gap", nargs="+", type=float, default=[.04])
    par.add_argument("--scheme", nargs="+", choices=["pulse", "spectral", "pulse_surface", "spectral_surface"], default=["spectral"])
    par.add_argument("--blocks", nargs="+", choices=OBS_BLOCKS, default=list(OBS_BLOCKS))
    par.add_argument("--fixed-tuner", action="store_true")
    par.add_argument("--loss", type=float, default=.25)
    par.add_argument("--reference", type=float, default=1.)
    par.add_argument("--out", type=Path, default=HERE / "dev")
    par.add_argument("--workers", type=int, default=1)
    cfg = par.parse_args()
    if max(cfg.n + (cfg.pulse_n or [])) >= 36:
        reserve_mac_memory_slot("三维细网并矢 FFT")
    {"preview": preview, "acquire": acquire, "references": references}[cfg.stage](cfg)
