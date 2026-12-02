"""Run the independent VIE / full-wave PDE Gate 0 at frozen material rasters."""
import argparse
import json
import platform
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.special import hankel1
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FROZEN = ROOT / ".artifacts/operator_fixedpoint_isp_20261202/gate1"
sys.path[:0] = [str(FROZEN), str(HERE.parent), str(ROOT)]
from exact import Ports
from pde_open import OpenHelmholtz

CASES = {
    "shell25": "tm01__d2p5__a360__n10__dir3_lossless--2p5",
    "shell25_lossy": "tm01__d2p5__a360__n10--2p5",
    "host_shell": "closed_shell__full--single",
    "austria7": "austria_eps7_400MHz__full_fold--400MHz",
    "fresnel01": "fresnel_2001_dielTM_dec8f_2GHz__interleaved--2",
    "fresnel01_twin": "fresnel_2001_twodielTM_8f_2GHz__interleaved--2",
    "fresnel05": "fresnel_2005_FoamTwinDielTM_8GHz__interleaved--8",
    "fresnel05_int": "fresnel_2005_FoamDielIntTM_8GHz__interleaved--8",
    "fresnel05_low": "fresnel_2005_FoamTwinDielTM__joint_2_4GHz_r01--2",
    "fresnel05_twin_4": "fresnel_2005_FoamTwinDielTM__joint_2_4GHz_r01--4",
    "fresnel05_int_2": "fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01--2",
    "fresnel05_int_4": "fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01--4",
    "fresnel05_int_6": "fresnel_2005_FoamDielIntTM_6GHz__interleaved--6",
    "fresnel05_ext_8": "fresnel_2005_FoamDielExtTM_8GHz__interleaved--8",
    "part2_4lambda": "part2_main_0020__8l--4",
    "part2_8lambda": "part2_main_0020__8l--8",
}
FOLDS = ("train_mask", "source_only", "receiver_only", "double", "joint_physical")


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def prescribed_raster(case, centers, shape):
    """Historically declared nominal placements. Fresnel pixel truth is absent."""
    def inside(x, center, radius):
        return np.linalg.norm(x - center, axis=1) < radius

    if case in ("fresnel01", "fresnel01_twin"):
        cs = [(0., .030)] if case == "fresnel01" else [(0., -.045), (0., .045)]
        define = lambda x: 2 * np.logical_or.reduce([inside(x, c, .015) for c in cs])
        source = "R8 FRESNEL_REPORT.md pose diagnostic, nominal circle(s), antenna-model uncertainty"
    else:
        include_ext = not case.startswith("fresnel05_int")
        include_int = not case.startswith("fresnel05_ext")
        def define(x):
            plastic = np.zeros(len(x), bool)
            if include_int:
                plastic |= inside(x, (-.005, 0.), .0155)
            if include_ext:
                plastic |= inside(x, (-.060, 0.), .0155)
            return np.where(plastic, 2., .45 * inside(x, (0., 0.), .040))
        source = ("R8 experiments/fresnel_foam_validate.py nominal cross section"
                  " with only the named inclusion(s) present")
    h = (centers[-1, 0] - centers[0, 0]) / (shape[0] - 1)
    offsets = (np.arange(12) + .5) / 12 - .5
    m = np.mean([define(centers + h * np.array([dx, dy])) for dx in offsets for dy in offsets], axis=0)
    return m, source


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def unit_elapsed(start):
    return {"wall_s": perf_counter() - start[0], "cpu_s": process_time() - start[1]}


def reference(case, *, train_only=False):
    filename = CASES[case] + ".npz"
    public = load(FROZEN / "data" / "online" / filename)
    off = load(FROZEN / "data" / "offline" / filename)
    data = public.copy()
    folds = {"train_mask": public["mask"]}
    if not train_only:
        # Parent splits stored field matrices and folds, but selected historical
        # sets left raw full-array geometry in their owning acquisition archives.
        if not {"tx_geometry", "rx_geometry"} <= off.keys():
            if case == "austria7":
                from prepare import inherited
                geom, _ = inherited("austria_eps7_400MHz")
                off.update({key: geom[key] for key in ("tx_geometry", "rx_geometry")})
            elif case == "host_shell":
                from prepare import HOST
                host = load(HOST / "private" / "closed_shell.npz")
                tx = host["source_angles"]
                off.update(tx_geometry=np.c_[np.cos(tx), np.sin(tx)], rx_geometry=host["receivers_xy"])
            elif case.startswith("part2"):
                from prepare import PART2
                sys.path.insert(0, str(PART2))
                band = filename.split("--")[-1].removesuffix(".npz")
                # The original part2 writer stores full B and S but the view
                # returned for training stores only its subset geometry.
                from multiband_data import load_offline, load_online
                dataset_path = PART2 / "dataset_multiband"
                scan = load_online(dataset_path, "part2_main_0020__8l", 128, frequencies=(int(band),))
                truth = load_offline(dataset_path, "part2_main_0020__8l", 128)
                saved = scan.bands[0]
                score = next(row for row in truth.bands if row.electrical == int(band))
                tx = np.r_[saved.tx_angles, score.heldout_angles]
                off.update(tx_geometry=np.c_[np.cos(tx), np.sin(tx)], rx_geometry=saved.rx_xy)
        data.update({key: off[key] for key in ("S", "B", "Y", "tx_geometry", "rx_geometry")})
        if "train_mask" not in off:
            train = np.ones(data["Y"].shape, bool)
            for key in ("source_only", "receiver_only", "double"):
                train &= ~off[key]
            off["train_mask"] = train
        folds = {key: off[key] for key in FOLDS if key in off and np.any(off[key])}
        rows = np.flatnonzero(folds["train_mask"].any(axis=1))
        cols = np.flatnonzero(folds["train_mask"].any(axis=0))
        for key, pos in (("tx_geometry", cols), ("rx_geometry", rows)):
            np.testing.assert_allclose(public[key], data[key][pos], rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(public["B"], data["B"][:,cols])
        np.testing.assert_array_equal(public["S"], data["S"][rows])
        np.testing.assert_array_equal(public["mask"], folds["train_mask"][np.ix_(rows, cols)])
        # Save exactly the online noise on training ports. The remainder is the
        # untouched original offline measurement or archived held-port field.
        view = data["Y"].copy()
        view[np.ix_(rows, cols)] = public["Y"]
        data["Y"] = view
    data["mask"] = np.logical_or.reduce(list(folds.values()))
    if "material" in off:
        m = off["material"].ravel()
        provenance = "Frozen known synthetic experiment material represented on the native inverse raster"
    else:
        m, provenance = prescribed_raster(case, data["centers"], data["shape"])
    start = perf_counter(), process_time()
    op = Ports(data)
    current, total, _, error = op.forward(m)
    vie = data["S"] @ current
    timing = unit_elapsed(start)
    return data, m, provenance, folds, vie, total, error, timing


def material_probe(model, full_state, native):
    refin = int(model.refinement)
    values = model.sample.T @ full_state / (refin * refin)
    return values + native


def point_huygens(model, center=np.array([0., 0.])):
    xx, yy = np.meshgrid(model.x, model.x)
    r = np.hypot(xx - center[0], yy - center[1])
    r[r == 0] = model.h
    return model.P @ (.25j * hankel1(0, model.k * r.ravel()))


def run(args, case):
    data, m, provenance, folds, vie, total, residual, ref_times = reference(case, train_only=args.train_only)
    center = np.array([0., 0.])
    point_exact = .25j * hankel1(0, float(data["k0"]) * np.linalg.norm(data["rx_geometry"] - center, axis=1))
    folder = HERE / "raw"
    folder.mkdir(exist_ok=True)
    rows = []
    for mode in args.modes:
        for ref in args.refinements:
            label = f"{case}__{mode}__r{ref}__pml{args.pml}__{args.rule}__order{args.order}"
            if args.pivot != 1.:
                label += f"__pivot{args.pivot}"
            if args.air:
                label += "__selected_air"
            if args.dispersion_fit:
                label += "__dispersion_fit"
            if args.train_only:
                label += "__train"
            if args.full_fold_suffix:
                label += "__fullfold"
            path = folder / (label + ".json")
            if path.exists() and not args.overwrite:
                row = json.loads(path.read_text())
                print(case, mode, ref, row.get("relative_all"), row["status"], "CACHED", flush=True)
                rows.append(row)
                continue
            started = perf_counter(), process_time()
            row = dict(case=case, observation_id=CASES[case], mode=mode, material_provenance=provenance,
                       native_shape=data["shape"].tolist(), contrast_max=float(m.max()),
                       num_nonzero=int(np.count_nonzero(m)), loss=float(data["loss"]),
                       ref=ref, pml_lambda=args.pml, stencil_order=args.order, material_rule=args.rule,
                       source_calibration=args.air, dispersion_fit=args.dispersion_fit,
                       synthetic_truth_available=not bool(data["measured"]),
                       size_x_material_lambda=float(np.ptp(data["centers"][:, 0]) * float(data["k0"]) / (2 * np.pi)),
                       reference_vie_residual=residual, reference_same_mac=ref_times,
                       window=platform.platform(), num_threads=1, pivot_threshold=args.pivot, status="ERROR")
            try:
                pde = OpenHelmholtz(data, mode=mode, refinement=ref, pml_wavelengths=args.pml,
                                    order=args.order, max_nodes=args.max_nodes, material_rule=args.rule,
                                    source_calibration="frozen_air" if args.air else None,
                                    dispersion_fit=args.dispersion_fit)
                prediction, state, cost = pde.forward(m, pivot_threshold=args.pivot)
                start_port_check = perf_counter(), process_time()
                point_approx = point_huygens(pde, center)
                if mode == "direct":
                    hy, _ = pde.huygens_operator()
                    prediction_same_state = hy @ state
                    row["same_enlarged_state_huygens_vs_direct"] = relative(
                        prediction_same_state[data["mask"]], prediction[data["mask"]])
                row["port_diagnostic_time"] = unit_elapsed(start_port_check)
                row.update(status="COMPLETE", relative_all=relative(prediction[data["mask"]], vie[data["mask"]]),
                           initial_exact_pde_state_vs_original_vie=relative(prediction[data["mask"]], vie[data["mask"]]),
                           phase_avg_deg=float(np.angle(np.vdot(vie[data["mask"]], prediction[data["mask"]]), deg=True)),
                           relative_support_total=relative(material_probe(pde, state, data["B"])[m != 0], total[m != 0]),
                           relative_all_to_saved=relative(prediction[data["mask"]], data["Y"][data["mask"]]),
                           vie_relative_all_to_saved=relative(vie[data["mask"]], data["Y"][data["mask"]]),
                           folds={key: dict(count=int(mask.sum()), relative=relative(prediction[mask], vie[mask]),
                                            pde_to_saved=relative(prediction[mask], data["Y"][mask]),
                                            vie_to_saved=relative(vie[mask], data["Y"][mask])) for key, mask in folds.items()},
                           sourcewise_relative=[relative(p[k], q[k]) for p, q, k in
                                                zip(prediction.T, vie.T, data["mask"].T, strict=True) if np.any(k)],
                           radiating_points_per_wavelength=2*np.pi/pde.k_h, pde_shape=pde.shape,
                           incident_fit_relative=pde.incident_fit, setup=pde.setup,
                           air_calibration=pde.calibration, **cost,
                           manufactured_point_readout_relative=relative(point_approx, point_exact))
                saved_fields = {} if bool(data["measured"]) else {"y_saved": data["Y"]}
                np.savez_compressed(folder / (label + ".npz"), material_native=m.reshape(data["shape"]),
                                    y_pde=prediction, y_vie=vie, y_difference=prediction-vie, total_vie=total,
                                    y_mask=data["mask"], source_geometry=data["tx_geometry"],
                                    receiver_geometry=data["rx_geometry"], **folds, **saved_fields)
            except (MemoryError, ValueError, RuntimeError) as error:
                row.update(error_type=type(error).__name__, error=str(error))
            row["total_time"] = unit_elapsed(started)
            path.write_text(json.dumps(row, indent=2) + "\n")
            rows.append(row)
            print(case, mode, ref, row.get("relative_all"), row.get("solver_residual"), row["total_time"],
                  row["status"], row.get("error", ""), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    parser.add_argument("--modes", nargs="+", default=("huygens", "direct"), choices=("huygens", "direct"))
    parser.add_argument("--refinements", nargs="+", type=int, default=(1, 2, 3))
    parser.add_argument("--pml", type=float, default=.8)
    parser.add_argument("--rule", choices=("square", "disk_area"), default="square")
    parser.add_argument("--order", type=int, default=9, choices=(5, 9))
    parser.add_argument("--max-nodes", type=int, default=180_000)
    parser.add_argument("--pivot", type=float, default=1.)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--air", action="store_true")
    parser.add_argument("--dispersion-fit", action="store_true")
    parser.add_argument("--full-fold-suffix", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for case in args.cases:
            run(args, case)


if __name__ == "__main__":
    main()
