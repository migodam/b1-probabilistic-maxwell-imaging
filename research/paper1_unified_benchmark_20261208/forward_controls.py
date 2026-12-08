"""Same-material wave controls at the frozen TE and single-PEC ports."""

import argparse
import csv
import os
from pathlib import Path
import sys
from time import perf_counter

for thread_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_env] = "1"

import numpy as np

from point_fields import replace_3d_aperture, replace_te_aperture, te_aperture_gain
from reference_inventory import (OUT, ROOT, SIGMA, TE_CASES, TE_DIR, TE_FREQS, TE_PARITY,
                                 VECTOR_BLOCKS, VECTOR_CASES, VECTOR_DIR, archive_dict,
                                 qualification, rms, te_reference, vector_reference)

sys.path.extend([str(VECTOR_DIR), str(TE_DIR)])
from acquisition import make_fixture
from blind_models import EPS_BACKGROUND, apply_load, make_array, upper_indices
from mac_memory_slot import reserve_mac_memory_slot
from pec_vie import green_at
from phantoms import contrast
import rig
from vie import Electric


def score_rows(kind, case, block, freq, variant, actual, reference, empty, masks,
               *, paired_full=None, grid_gap=None, passivity=None, source, wall_seconds=0.):
    rows = []
    for group, mask in masks:
        index = (slice(None), *mask)
        a, r, b = actual[index], reference[index], empty[index]
        for load in range(a.shape[0]):
            diff = a[load] - r[load]
            denom = rms(r[load] - b[load])
            same = rms(a[load] - paired_full[index][load]) / SIGMA if paired_full is not None else None
            step = rms(grid_gap[index][load]) / SIGMA if grid_gap is not None else None
            rows.append(dict(physics=kind, mother=case, block=block, frequency_ratio=freq, model=variant,
                             group=group, load=load, rms_sigma=rms(diff)/SIGMA,
                             over_target_signal=rms(diff)/denom if denom else None,
                             paired_model_delta_sigma=same, refinement_sigma=step,
                             max_raw_wave_sv=passivity, source=source, wall_seconds=wall_seconds))
    return rows


def wave_te(zb, dz, f, branch, *, drop_feedback=False):
    active, hidden = (rig.HOLD, rig.FIT) if branch == "H1" else (rig.FIT, rig.HOLD)
    l = rig.loading(f == TE_FREQS[-1])
    terminated = zb.copy()
    terminated[np.ix_(hidden, hidden)] += np.linalg.inv(l[np.ix_(hidden, hidden)])
    identity = np.eye(len(active))
    if drop_feedback:
        f0 = np.linalg.solve(terminated, np.eye(len(zb))[:, active])
        u = f0[active] - f0.T @ dz @ f0
    else:
        u = np.linalg.solve(terminated + dz, np.eye(len(zb))[:, active])[active]
    return (2*np.linalg.solve(identity + u + l[np.ix_(active, active)], identity) - identity)[None]


def groups_te(n):
    i, j = np.triu_indices(n)
    cross = (i - j) % 2 != 0
    return [("same", (i[~cross], j[~cross])), ("cross", (i[cross], j[cross]))]


def store_csv(path, rows):
    with path.open("w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def te_fixed(out):
    rows, waves, gain_rows = [], {}, []
    for f in TE_FREQS:
        g = te_aperture_gain(.064, f, rig.BACKGROUND)
        e = Electric(100, f, "te")
        finite_field = e.b.copy()
        replace_te_aperture(e)
        point_error = np.linalg.norm(finite_field - g * e.b) / np.linalg.norm(finite_field)
        gain_rows.append(dict(frequency_ratio=f, gain_real=g.real, gain_imag=g.imag,
                              sampled_field_relative_gap=point_error, sampled_side=100))
        for case in TE_CASES:
            start = perf_counter()
            zb, dz, refs = te_reference(case, f)
            p180 = TE_PARITY / f"te_v180_fv320_f{f:.2f}_{case}.npz"
            p240 = TE_PARITY / f"te_v240_fv320_f{f:.2f}_{case}.npz"
            z180 = archive_dict(p180)
            z240 = archive_dict(p240)
            if not np.array_equal(z240["z_ref"], archive_dict(refs[-1])["te"]):
                raise ArithmeticError("Longitudinal ablation uses a different physical reference")
            for branch in (["H2"] if f == TE_FREQS[-1] else ["T", "H1"]):
                exact = wave_te(zb, dz, f, branch)
                old = rig.scattering(zb+dz, f, branch.lower())[None]
                if not np.allclose(exact, old, atol=2e-13, rtol=0):
                    raise ArithmeticError("Exact active-port Schur failed to reproduce native TE waves")
                empty = wave_te(zb, np.zeros_like(dz), f, branch)
                z_b_paired = z240["z_b"]
                full_grid = wave_te(z_b_paired, z240["z_full"]-z_b_paired, f, branch)
                no_long_low = wave_te(z_b_paired, z180["z_drop"]-z_b_paired, f, branch)
                no_long_high = wave_te(z_b_paired, z240["z_drop"]-z_b_paired, f, branch)
                choices = [
                    ("Full", exact, exact, None, refs[-1]),
                    ("Point dipoles", wave_te(zb, dz/g**2, f, branch), exact, None, refs[-1]),
                    ("No port feedback", wave_te(zb, dz, f, branch, drop_feedback=True), exact, None, refs[-1]),
                    ("No direct longitudinal term", no_long_high, full_grid, no_long_high - no_long_low, p240),
                ]
                block = f"{branch}{f:.2f}"
                for variant, generated, paired, change, source in choices:
                    radians = groups_te(len(exact[0]))
                    key = f"{case}__{block}__{variant}"
                    waves[key] = generated
                    rows.extend(score_rows("TE", case, block, f, variant, generated, exact, empty, radians,
                                           paired_full=paired, grid_gap=change,
                                           passivity=float(np.linalg.svd(generated, compute_uv=False).max()),
                                           source=str(source.relative_to(ROOT)), wall_seconds=perf_counter()-start))
    np.savez_compressed(out/"te_fixed_complex.npz", **waves)
    store_csv(out/"te_fixed.csv", rows)
    store_csv(out/"te_aperture_factor.csv", gain_rows)
    print(f"TE {len(rows)} control rows", flush=True)


def vector_groups(array, block):
    groups = ["cross"] if block.startswith("H") else ["co", "cross"]
    return [(g, upper_indices(array, block, group=g)) for g in groups]


def vector_fixed(out, q):
    rows, waves = [], {}
    for case in VECTOR_CASES:
        meta = archive_dict(VECTOR_DIR / "qualified/legal" / f"{case}.npz")
        base = make_array(float(meta["gap"]), float(meta["loss"]), float(meta["reference"]))
        from blind_models import select_array

        for block in VECTOR_BLOCKS:
            a = select_array(base, block)
            rec, src = vector_reference(case, block, q)
            zb, dz = rec["z"], rec["dz"]
            reference = rec["waves"]
            empty, _ = apply_load(zb, np.zeros_like(dz), a, block)
            for variant, key in (("Full", "waves"), ("No port feedback", "drop_feedback"),
                                 ("No cross-polarized increment", "drop_cross")):
                pred = rec[key]
                waves[f"{case}__{block}__{variant}"] = pred
                rows.extend(score_rows("3D", case, block, float(rec["frequency"]), variant,
                                       pred, reference, empty, vector_groups(a, block), paired_full=reference,
                                       passivity=float(np.linalg.svd(pred, compute_uv=False).max()),
                                       source=str(src.relative_to(ROOT))))
    np.savez_compressed(out/"vector_fixed_complex.npz", **waves)
    store_csv(out/"vector_fixed.csv", rows)
    print(f"3D {len(rows)} control rows", flush=True)


def point_record(path, fixture, case, block, rec, *, keep_full=False):
    if path.is_file():
        return archive_dict(path)
    start = perf_counter()
    private = archive_dict(VECTOR_DIR / "qualified/sealed" / f"{case}.npz")
    data = {name[6:]: value for name, value in private.items() if name.startswith("truth_")}
    x = contrast(fixture.points, data, fixture.frequency)
    dz, _, err_pt, it_pt = fixture.state(x, tolerance=2e-9)
    point, _ = apply_load(rec["z"], dz, fixture.array, block)
    elapsed = perf_counter()-start
    field_name = "full" if keep_full else "point"
    result = {field_name:point, "delta_z":dz, "state_residual":err_pt, "steps":it_pt, "seconds":elapsed}
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **result)
    temporary.replace(path)
    return result


def vector_point(out, grids, q, blocks, paired):
    """The 3D point model is solved independently on two inverse volume grids."""
    reserve_mac_memory_slot("Paper 1 单 PEC 点偶极复算")
    cache = out / "point_checkpoints"
    cache.mkdir(exist_ok=True)
    rows, waves = [], {}
    meta = archive_dict(VECTOR_DIR / "qualified/legal" / f"{VECTOR_CASES[0]}.npz")
    base = make_array(float(meta["gap"]), float(meta["loss"]), float(meta["reference"]))
    for block in blocks:
        per_case = {name: [] for name in VECTOR_CASES}
        for n in grids:
            start = perf_counter()
            fixture = make_fixture(n, base, block, "spectral", workers=1,
                                   fixed_tuner=bool(meta["fixed_tuner"]))
            aperture = fixture.drive, fixture.rx
            point_fixture = replace_3d_aperture(fixture, green_at(fixture.frequency, EPS_BACKGROUND))
            point_pair = point_fixture.drive, point_fixture.rx
            print(f"3D dipoles {block} n={n} assembled in {perf_counter()-start:.2f} s", flush=True)
            for case in VECTOR_CASES:
                rec, src = vector_reference(case, block, q)
                fixture.drive, fixture.rx = point_pair
                path = cache/f"{case}__{block}__{n}.npz"
                one = point_record(path, fixture, case, block, rec)
                entry = {"point": one}
                if paired:
                    fixture.drive, fixture.rx = aperture
                    pair_name = cache/f"{case}__{block}__{n}__finite.npz"
                    entry["full"] = point_record(pair_name, fixture, case, block, rec, keep_full=True)
                per_case[case].append(entry)
                print(f"{case} {block} n={n}: {float(one['seconds']):.3f} s", flush=True)
            array = fixture.array
            del fixture
        for case, (low, high) in per_case.items():
            rec, src = vector_reference(case, block, q)
            empty, _ = apply_load(rec["z"], np.zeros_like(rec["dz"]), array, block)
            if paired:
                # Transfer the point-vs-aperture discrepancy onto the independent
                # finite reference. This is an offline bias measurement only.
                predictions = []
                for pair in (low, high):
                    finite_increment = pair["full"]["delta_z"]
                    point_increment = pair["point"]["delta_z"]
                    dz = rec["dz"] + point_increment - finite_increment
                    value, _ = apply_load(rec["z"], dz, array, block)
                    predictions.append(value)
                low_wave, high_wave = predictions
                variant = "Point dipoles, paired discrepancy"
                seconds = float(high["point"]["seconds"] + high["full"]["seconds"])
            else:
                low_wave, high_wave = low["point"]["point"], high["point"]["point"]
                variant, seconds = "Point dipoles", float(high["point"]["seconds"])
            waves[f"{case}__{block}__{variant}"] = high_wave
            rows.extend(score_rows("3D", case, block, float(rec["frequency"]), variant,
                                   high_wave, rec["waves"], empty, vector_groups(array, block),
                                   grid_gap=high_wave - low_wave,
                                   passivity=float(np.linalg.svd(high_wave, compute_uv=False).max()),
                                   wall_seconds=seconds, source=str(src.relative_to(ROOT))))
    tag = "vector_point_paired" if paired else "vector_point"
    np.savez_compressed(out/f"{tag}_complex.npz", **waves)
    store_csv(out/f"{tag}.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("fixed", "point", "all"), default="all")
    p.add_argument("--point-grids", type=int, nargs=2, default=(18, 24))
    p.add_argument("--blocks", nargs="+", choices=VECTOR_BLOCKS, default=VECTOR_BLOCKS)
    p.add_argument("--out", type=Path, default=OUT/"forward")
    p.add_argument("--paired", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    _, vector_rows = qualification()
    if a.phase in ("fixed", "all"):
        te_fixed(a.out)
        vector_fixed(a.out, vector_rows)
    if a.phase in ("point", "all"):
        vector_point(a.out, a.point_grids, vector_rows, a.blocks, a.paired)


if __name__ == "__main__":
    main()
