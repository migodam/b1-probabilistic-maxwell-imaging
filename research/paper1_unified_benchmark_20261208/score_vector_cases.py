"""Independently score sealed TE and single-PEC material candidates."""

import argparse
from copy import copy
import json
import os
from functools import lru_cache, partial
from pathlib import Path
import sys
from time import perf_counter, process_time

for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
from scipy.stats import chi2

from reference_inventory import OUT, ROOT, SIGMA, TE_DIR, VECTOR_DIR, archive_dict, rms
from point_fields import replace_3d_aperture, te_aperture_gain

sys.path.extend([str(TE_DIR), str(VECTOR_DIR)])
from acquisition import make_fixture
from acquire import FiniteVolume
from blind_models import CENTER, EPS_BACKGROUND, WIDTH, Chart, apply_load, make_array, upper_indices
from geometry import material as te_truth, specimens
from mac_memory_slot import reserve_mac_memory_slot
from pec_vie import green_at
from phantoms import profile
from rig import BACKGROUND, FIT, HOLD, ROI, loading, scattering, split_wave
from score import mapper
from vie import Electric


def enable_metal_scoring():
    path = ROOT/".artifacts/port_maxwell_wideband_blind_20261208/metal_deps"
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))
    os.environ["PM_MAXWELL_METAL"] = "1"
    import mlx.core


def scoring_engine():
    check = OUT/"metal_scoring_qualification.json"
    if not check.is_file() or not json.loads(check.read_text()).get("matched_cpu_waves", False):
        return "CPU, complex128"
    try:
        enable_metal_scoring()
    except (ImportError, OSError):
        os.environ.pop("PM_MAXWELL_METAL", None)
        return "CPU, complex128"
    return "Metal correction, complex128 residual"


def dump_record(path, item):
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def dump_array(path, item):
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **item)
    temporary.replace(path)


def spatial_stats(recovered, truth, *, tensor=False):
    if tensor:
        iso = np.trace(truth, axis1=-1, axis2=-2)/3
        iso_rec = np.trace(recovered, axis1=-1, axis2=-2)/3
    else:
        iso, iso_rec = truth, recovered
    support, segmented = iso > .5, iso_rec > .5
    difference = recovered - truth
    return dict(rel_l2=float(np.linalg.norm(difference)/np.linalg.norm(truth)),
                inside_rel_l2=float(np.linalg.norm(difference[support])/np.linalg.norm(truth[support])),
                inside_rms=float(np.linalg.norm(difference[support])/np.sqrt(support.sum())),
                outside_rms=float(np.linalg.norm(difference[~support])/np.sqrt((~support).sum())),
                iou=float(np.count_nonzero(support & segmented)/np.count_nonzero(support | segmented)))


def wave_stats(pred, observed, clean, empty, step):
    absolute_rms = rms(pred-observed)
    deterministic = rms(pred-clean)
    signal = rms(clean-empty)
    n = pred.size
    boundary = float(np.sqrt(chi2.ppf(.975, 2*n)/(2*n)))
    return dict(rms=absolute_rms, sigma=absolute_rms/SIGMA, bias_sigma=deterministic/SIGMA,
                bias_over_signal=deterministic/signal if signal else None, count=n,
                threshold_sigma=boundary, refinement_sigma=rms(pred-step)/SIGMA,
                passes=absolute_rms/SIGMA <= boundary)


@lru_cache(maxsize=1)
def te_solver(n, f):
    return FiniteVolume(n, f)


@lru_cache(maxsize=1)
def te_longitudinal_ablation(n, f):
    return Electric(n, f, "te", drop=True)


@lru_cache(maxsize=4)
def vector_solver(n, block, gap, loss, reference, fixed_tuner):
    rig = make_array(gap, loss, reference)
    return make_fixture(n, rig, block, "spectral", workers=1, fixed_tuner=fixed_tuner)


def te_grid(axis_n):
    return (np.arange(axis_n) + .5 - axis_n/2) * (2*ROI/axis_n)


def te_exact_cross(z, f, branch):
    wave = scattering(z, f, branch)
    return split_wave(wave, branch)[f"{branch}_cross"]


def te_omitted_cross(model, z, zb, m, n, f, branch):
    if model == "point":
        a = te_aperture_gain(.064, f, BACKGROUND)
        return te_exact_cross(zb + (z-zb)/a**2, f, branch)
    if model == "drop_feedback":
        active, hidden = (HOLD, FIT) if branch == "h1" else (FIT, HOLD)
        l = loading(f == 1.18)
        background = zb.copy()
        background[np.ix_(hidden, hidden)] += np.linalg.inv(l[np.ix_(hidden, hidden)])
        f0 = np.linalg.solve(background, np.eye(len(zb))[:, active])
        u = f0[active] - f0.T @ (z-zb) @ f0
        eye = np.eye(len(active))
        wave = 2*np.linalg.inv(eye + u + l[np.ix_(active, active)]) - eye
        return split_wave(wave, branch)[f"{branch}_cross"]
    if model == "drop_long":
        electric = te_longitudinal_ablation(3*n//4, f)
        axes = electric.x[electric.roi]
        chi = mapper(m, axes[None, :], axes[:, None])
        dz, _, _, _ = electric.total(chi, rtol=1e-9)
        return te_exact_cross(zb + dz, f, branch)
    raise ValueError(f"Unknown TE forward model {model}")


def te_score(case, m, grids, model):
    m = m.reshape(33, 33)
    account = archive_dict(TE_DIR / "scoring" / f"{case}_te.npz")
    known = archive_dict(TE_DIR / "legal/te_reference.npz")
    axis = te_grid(397)
    truth = te_truth(specimens()[case], axis[None, :], axis[:, None])
    recovered = mapper(m, axis[None, :], axis[:, None])
    details = spatial_stats(recovered, truth)
    arrays = {"axis": axis, "material": recovered, "truth": truth}
    for block, f in (("H1", 1.), ("H2", 1.18)):
        branch = block.lower()
        at = np.flatnonzero(known["frequencies"] == f).item()
        empty = split_wave(scattering(known["empty"][at], f, branch), branch)[f"{branch}_cross"]
        predictions, native = [], []
        for n in grids:
            replay = te_solver(n, f).solve(partial(mapper, m), samples=3, polarizations=("te",))
            common = te_exact_cross(replay["te"], f, branch)
            predictions.append(common)
            arrays[f"{block}_predicted_n{n}"] = common
            if model != "full":
                bfile = TE_DIR/"reference"/f"n{n}_f{f:.2f}_empty.npz"
                z0 = archive_dict(bfile)["te"]
                own = te_omitted_cross(model, replay["te"], z0, m, n, f, branch)
                native.append(own)
                arrays[f"{block}_native_n{n}"] = own
        tag = f"f{f:.2f}_{branch}_cross"
        obs, clean = account[tag], account[f"clean_{tag}"]
        details[block] = wave_stats(predictions[-1], obs, clean, empty, predictions[-2])
        if native:
            details[f"{block}_native"] = wave_stats(native[-1], obs, clean, empty, native[-2])
        arrays.update({f"{block}_observed":obs, f"{block}_clean":clean, f"{block}_empty":empty})
    return details, arrays


def vector_chart_values(points, m, chart):
    parts = []
    for i in range(0, len(points), 5000):
        parts.append(Chart(points[i:i+5000], chart).evaluate(m).real)
    return np.concatenate(parts)


def vector_score(case, m, chart, grids, volume, model, previous=None):
    of = archive_dict(VECTOR_DIR/"qualified/sealed"/f"{case}.npz")
    legal = archive_dict(VECTOR_DIR/"qualified/legal"/f"{case}.npz")
    params = (float(legal["gap"]), float(legal["loss"]), float(legal["reference"]), bool(legal["fixed_tuner"]))
    material = {k[6:]: v for k, v in of.items() if k.startswith("truth_")}
    axis = (np.arange(volume) + .5 - volume/2) * WIDTH/volume
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3) + CENTER
    truth = profile(points, material)
    recovered = vector_chart_values(points, m, chart)
    details = spatial_stats(recovered, truth, tensor=True)
    arrays = {"relative_axis":axis, "center": CENTER,
              "material": (np.trace(recovered, axis1=-1, axis2=-2)/3).reshape((volume,)*3),
              "truth": (np.trace(truth, axis1=-1, axis2=-2)/3).reshape((volume,)*3)}
    previous = previous or {}
    for block in ("H1", "H2"):
        predictions, native = [], []
        empty = previous.get(f"{block}_empty")
        for n in grids:
            prediction_key = f"{block}_predicted_n{n}"
            if prediction_key in previous:
                for field in ("predicted", "state_residual", "native", "native_state_residual"):
                    key = f"{block}_{field}_n{n}"
                    if key in previous:
                        arrays[key] = previous[key]
                predictions.append(arrays[prediction_key])
                if f"{block}_native_n{n}" in arrays:
                    native.append(arrays[f"{block}_native_n{n}"])
                continue
            fixture = vector_solver(n, block, *params)
            x = Chart(fixture.points, chart).evaluate(m, fixture.frequency)
            dz, _, err, _ = fixture.state(x, tolerance=2e-9)
            z_b = of[f"{block}_zb"]
            wave, _ = apply_load(z_b, dz, fixture.array, block)
            blank, _ = apply_load(z_b, np.zeros_like(dz), fixture.array, block)
            i, j = upper_indices(fixture.array, block)
            prediction = wave[:, i, j]
            empty = blank[:, i, j]
            predictions.append(prediction)
            arrays.update({prediction_key:prediction, f"{block}_state_residual_n{n}":err})
            if model in ("drop_feedback", "drop_cross"):
                simplified, _ = apply_load(z_b, dz, fixture.array, block, model)
            elif model == "point":
                point = replace_3d_aperture(copy(fixture), green_at(fixture.frequency, EPS_BACKGROUND))
                dz_point, _, err_point, _ = point.state(x, tolerance=2e-9)
                simplified, _ = apply_load(z_b, dz_point, fixture.array, block)
                arrays[f"{block}_native_state_residual_n{n}"] = err_point
            else:
                simplified = None
            if simplified is not None:
                native.append(simplified[:, i, j])
                arrays[f"{block}_native_n{n}"] = native[-1]
        obs, clean = of[f"{block}_observed"], of[f"{block}_fine_waves"]
        details[block] = wave_stats(predictions[-1], obs, clean, empty, predictions[-2])
        if native:
            details[f"{block}_native"] = wave_stats(native[-1], obs, clean, empty, native[-2])
        arrays.update({f"{block}_observed":obs, f"{block}_clean":clean, f"{block}_empty":empty})
    return details, arrays


def score(record_path, out, te_grids, vector_grids, volume, refine):
    record = json.loads(record_path.read_text())
    source = record_path.with_suffix(".npz")
    summary = out / record_path.name
    detail = out / source.name
    if summary.is_file() and detail.is_file():
        return json.loads(summary.read_text())
    public = {k: v for k, v in record.items() if k != "history"}
    public["candidate"] = str(source.relative_to(ROOT))
    if not source.is_file():
        public["scoring_status"] = "no candidate"
        dump_record(summary, public)
        return public
    candidate = archive_dict(source)["material"]
    clock, cpu = perf_counter(), process_time()
    te = record["mother"].startswith("TEWB")
    model = record["model"]
    grid = tuple(te_grids if te else vector_grids)
    if te:
        stats, arrays = te_score(record["mother"], candidate, grid, model)
    else:
        stats, arrays = vector_score(record["mother"], candidate, record["chart"], grid, volume, model)
    # Rescue an underresolved re-evaluation by a shared deterministic grid rule.
    if refine and max(stats[b]["refinement_sigma"] for b in ("H1", "H2")) > .25:
        saved = arrays
        coarse_stats = stats
        grid = (grid[-1], grid[-1]+(80 if te else 8))
        if te:
            stats, arrays = te_score(record["mother"], candidate, grid, model)
        else:
            stats, arrays = vector_score(record["mother"], candidate, record["chart"], grid, volume, model, saved)
        first = {k:v for k,v in saved.items() if k.startswith(("H1_", "H2_"))}
        arrays = {**first, **arrays}
        public["previous_refinement_sigma"] = {b:coarse_stats[b]["refinement_sigma"] for b in ("H1", "H2")}
    mesh_qualified = max(stats[b]["refinement_sigma"] for b in ("H1", "H2")) <= .25
    port_pass = stats["H1"]["passes"] and stats["H2"]["passes"]
    public.update(physics="TE" if te else "3D", scoring_status="scored", scoring_grids=grid,
                  refined_reference=mesh_qualified, passes_both_wave_tests=port_pass and mesh_qualified,
                  scoring_engine="Metal correction, complex128 residual" if (not te and os.environ.get("PM_MAXWELL_METAL") == "1")
                                 else "CPU, complex128",
                  metrics=stats, scoring_wall_s=perf_counter()-clock, scoring_cpu_s=process_time()-cpu)
    dump_array(detail, arrays)
    dump_record(summary, public)
    return public


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, default=OUT/"scores")
    p.add_argument("--te-grids", nargs=2, type=int, default=(180, 240))
    p.add_argument("--vector-grids", nargs=2, type=int, default=(24, 32))
    p.add_argument("--volume", type=int, default=51)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--skip-refinement", action="store_true")
    a = p.parse_args()
    a.predictions = a.predictions.resolve()
    a.out = a.out.resolve()
    records = [f for f in sorted(a.predictions.glob("*__*__*__*__*.json"))
               if not a.cases or f.stem.split("__")[0] in a.cases]
    if not records:
        p.error("No sealed candidate metadata matched the request")
    a.out.mkdir(parents=True, exist_ok=True)
    reserve_mac_memory_slot("Paper 1 独立端口与频率重解")
    scoring_engine()
    for record in records:
        result = score(record, a.out, a.te_grids, a.vector_grids, a.volume, not a.skip_refinement)
        m = result.get("metrics")
        if m is None:
            print(record.stem, result["scoring_status"], flush=True)
        else:
            print(record.stem, f"L2 {m['rel_l2']:.3f}; H1 {m['H1']['sigma']:.2f}; H2 {m['H2']['sigma']:.2f}",
                  f"grids {result['scoring_grids']}; {result['scoring_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
