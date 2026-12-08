"""Replay the nine frozen TM materials with a common, disjoint raw-port holdout.

The nominal instrument and all background standards are legal. The material
fit sees only the target-wave entries in the 12-by-12 training block.
The independent raw VNA channel and new-frequency scores run from sealed fits.
"""

from argparse import ArgumentParser
from contextlib import contextmanager
import csv
from dataclasses import dataclass, replace
from importlib import import_module
from itertools import product
import json
import os
from pathlib import Path
import sys
from time import perf_counter, time_ns

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs
from threadpoolctl import threadpool_limits

from backend_models import source_modules


ROOT = Path(__file__).resolve().parents[2]
PW = ROOT / ".artifacts/port_maxwell_20261203"
V3 = PW / "report_v3"
W2 = PW / "w2_classical_graft"
NONLINEAR = PW / "report_revision/nonlinear"
TM_DATA = {"classic": W2 / "data_v2", "strong": NONLINEAR / "data"}
LAST = 6
METHODS = ("dbim", "tsom", "fft_tsom", "shifted")
FRONTS = {"native_five": "F2_fixed_gls", "oracle": "Oracle"}
FIT = np.arange(4, 16)
HOLD = np.arange(4)


@dataclass(frozen=True)
class CalibratedRig:
    block: object
    link: object
    shift: np.ndarray
    anchor_z: np.ndarray
    nominal_z: np.ndarray


@contextmanager
def legacy_sources():
    paths = [str(p) for p in (ROOT / "research/port_maxwell_inversion_bench_20261206",
                              PW / "report_revision/background", V3 / "ws1_gls_confounding_passivity", W2)]
    sys.path[:0] = paths
    try:
        yield tuple(import_module(p) for p in ("ws1_common", "active_state", "engine", "port_maxwell_block"))
    finally:
        for path in paths:
            sys.path.remove(path)


class ReferencePlaneGreen:
    """Exact rank-n closure obtained by absorbing the fitted RF map."""

    def __init__(self, block, denominator):
        self.block = block
        self.left = block.B @ np.linalg.inv(denominator)
        self.right = block.S_rx
        self.shape = (len(block.B),) * 2

    def apply(self, value):
        return self.block.apply_G(value) - self.left @ (self.right @ value)

    def adjoint(self, value):
        return self.block.apply_G_adjoint(value) - self.right.conj().T @ (self.left.conj().T @ value)

    def dense(self):
        return self.block.dense_G() - self.left @ self.right


def masked_front(front, port_block, shift, block_class):
    """Absorb W=A+T(D+ΔU)^-1Tᵀ and retain only raw transmit/receive set FIT."""
    denominator = front.D + shift
    green = ReferencePlaneGreen(port_block, denominator)
    manifest = replace(port_block.manifest, reference_plane="raw VNA waves",
                       port_ids=tuple(FIT), port_mode_ids=tuple(FIT), port_phase_rad=(0.,) * len(FIT),
                       port_normalization="normalized complex power waves")
    left = front.T[FIT] @ np.linalg.inv(denominator)
    drive = port_block.B @ left.T
    receive = -left @ green.right
    background = front.predict(shift)[np.ix_(FIT, FIT)]
    return block_class.from_driven(manifest, drive, green, receive, background,
                                   mode="raw VNA masked closure", data_kind="delta power waves",
                                   dense_state=True)


def use_tangent(block, meter_module):
    return meter_module.reciprocal_tangent(block)


def load_data(module, family):
    base = TM_DATA[family]
    train = module.read_npz(base / "fit_observations.npz")
    module.w2.validate_observations(train, 0)
    return base, train


def prepare_legal(mod, family, output):
    """Create a training packet with no target samples outside FIT × FIT."""
    location = output / "legal"
    location.mkdir(parents=True, exist_ok=True)
    legal = location / f"{family}.npz"
    oracle = location / f"{family}_oracle.npz"
    if not legal.exists():
        root, source = load_data(mod, family)
        keys = ("scenario_ids", "material_ids", "observation_ids", "frequency_hz", "loads", "raw_sigma",
                "covariance_state", "covariance_rx", "covariance_tx", "material_box_real_upper",
                "material_box_imag_upper")
        projected = {k: source[k] for k in keys}
        projected["raw_background"] = source["raw_obs"][:, :5].copy()
        projected["raw_target_fit"] = source["raw_obs"][:, LAST][:, FIT[:, None], FIT].copy()
        mod.atomic_npz(legal, projected)
    if not oracle.exists():
        with np.load(TM_DATA[family] / "oracle_frontend.npz", allow_pickle=False) as f:
            known = {key: f[key][0] for key in ("Z_b", "link_A", "link_T", "link_D")}
            known["drift"] = f["drift"][:, 0]
        mod.atomic_npz(oracle, known)
    return legal, oracle


def prepared_front(mod, train, index, frontkey, oracle):
    clock = perf_counter()
    common_calibration = mod.Budget(90., 120)
    frequency = float(train["frequency_hz"])
    model = mod.make_coarse(frequency)
    if frontkey == "oracle":
        anchor = oracle["Z_b"]
        link = mod.CompositeLink(*(oracle[key] for key in ("link_A", "link_T", "link_D")))
        shift = oracle["drift"][index]
    else:
        initial, _ = mod.fit_initial(train["loads"], train["raw_background"][index])
        background_only = {**train, "raw_obs": train["raw_background"]}
        link, _ = mod.refit_five_backgrounds(background_only, index, initial, common_calibration)
        anchor = model.Z_b
        shift = np.zeros_like(anchor)
    block = mod.w2.make_block(model, frequency, anchor)
    return CalibratedRig(block, link, shift, anchor, model.Z_b), perf_counter() - clock


def stem(train, index, arm, method):
    return f"{train['scenario_ids'][index]}__{arm}__{method}"


def completed_fit(sidecar, seconds, iterations):
    if not sidecar.exists():
        return None
    saved = json.loads(sidecar.read_text())
    if (saved["budget_s"], saved["iteration_limit"]) != (seconds, iterations):
        raise ValueError(f"Saved fit has a different runtime or iteration limit: {sidecar}")
    if saved.get("status") == "fit" and sidecar.with_suffix(".npz").exists():
        return saved
    return None


def fit_one(modules, train, adapter, calibration, index, frontkey, method, seconds, iterations, directory):
    mod, active, meter, physical = modules
    name = stem(train, index, frontkey, method)
    path = directory / (name + ".npz")
    sidecar = directory / (name + ".json")
    saved = completed_fit(sidecar, seconds, iterations)
    if saved is not None:
        return saved

    directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    link = adapter.link
    shift = adapter.shift
    base = adapter.block
    measured = train["raw_target_fit"][index]
    if measured.shape != (len(FIT), len(FIT)):
        raise ValueError("Expected exactly the 12-by-12 target training block")
    block = active.active_state(masked_front(link, base, shift, physical.PortMaxwellObservationBlock))
    # Measure the physical rig preparation separately, since all solvers may
    # reuse the same receiver and Green operator in the common observation.
    tangent_audit = use_tangent(block, meter)
    setup = perf_counter() - started
    budget = mod.Budget(seconds, iterations)
    # RawTerm evaluates its load array as its predicted background when there
    # is no link. The measured background needs the identical empty layout.
    empty_background = np.empty((0,) + measured.shape, dtype=complex)
    term = mod.RawTerm(empty_background, measured, float(train["raw_sigma"])**2,
                      empty_background, offset=block.absolute_background)
    latent = measured - block.absolute_background
    material = np.zeros(mod.COARSE_SIDE**2, complex)
    bounds = (float(train["material_box_real_upper"][index]), float(train["material_box_imag_upper"][index]))
    prior = mod.TVPrior((mod.COARSE_SIDE, mod.COARSE_SIDE), mod.w2.TV_WEIGHT, mod.w2.TV_EPSILON)
    history = mod.History(block, term, budget, bounds, prior)
    error = None
    try:
        if method == "dbim":
            stop = mod.dbim_gn(history, material, None, update_nuisance_every=0)
        else:
            stop = mod.subspace_inverse(history, material, None, latent, mod.SOLVERS[METHODS.index(method)])
    except mod.Deadline:
        stop = "wall limit"
    except mod.ContractError:
        raise
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        stop, error = "numerical failure", f"{type(exc).__name__}: {exc}"
    elapsed = budget.elapsed()
    result = {"mother": str(train["material_ids"][index]), "scenario_index": index, "fit_id": name,
              "source_observation": str(train["observation_ids"][index]),
              "calibration": frontkey, "method": method, "status": "fit" if history.best else "no candidate",
              "model": "full", "stop": stop, "error": error, "budget_s": seconds, "iteration_limit": iterations,
              "wall_s": elapsed, "setup_wall_s": setup, "fixed_calibration_wall_s": calibration,
              "cpu_s": budget.cpu_elapsed(), "fit_ports": FIT.tolist(), "held_ports": HOLD.tolist(),
              "state_calls": block.counts["state_calls"], "history": history.points,
              "reciprocal_tangent": tangent_audit}
    if history.best is not None:
        best = history.best
        draw = best.chi.reshape(mod.COARSE_SIDE, mod.COARSE_SIDE)
        dz = base.forward(best.chi)
        port_check = np.linalg.norm((link.predict(dz + shift)[np.ix_(FIT, FIT)]
                                     - block.absolute_background) - best.point.delta)
        port_scale = max(np.linalg.norm(best.point.delta), 1e-13)
        result["masked_wave_closure_relative"] = float(port_check / port_scale)
        result["paid_candidate_s"] = best.wall
        result["selected_iteration"] = best.iteration
        result["front_end"] = mod.w2.FRONTS[3 if frontkey == "oracle" else 2]
        if port_check / port_scale > 2e-10:
            raise ArithmeticError("Raw reduced Maxwell state failed closure against the source operator")
        mod.atomic_npz(path, dict(chi=draw, fit_Z_b=adapter.anchor_z, fit_nominal_Z_b=adapter.nominal_z,
                                  fit_link_a=link.A, fit_link_t=link.T, fit_link_d=link.D,
                                  fit_predicted_latent_delta=dz))
    if sidecar.exists():
        previous = directory / "previous_attempts"
        previous.mkdir(exist_ok=True)
        (previous / f"{name}__{time_ns()}.json").write_bytes(sidecar.read_bytes())
    temporary = sidecar.with_suffix(".partial.json")
    mod.dump_json(temporary, result)
    temporary.replace(sidecar)
    print(name, stop, f"{elapsed:.2f}s", flush=True)
    return result


def material_mechanisms(base, chi, shifted=(.8, .4, .2)):
    """Evaluate the archived coarse projection of the actual scattering object."""
    dof = len(chi)
    shapes = (dof, dof)
    green = base.dense_G()
    initial = np.linspace(1., 2., dof).astype(complex)

    def leading(beta):
        factor = chi / (1 + beta * chi)
        op = LinearOperator(shapes, matvec=lambda v: factor * (green @ v + beta * v), dtype=complex)
        values = eigs(op, k=2, v0=initial, return_eigenvectors=False, tol=1e-8, maxiter=180)
        return float(np.max(abs(values)))

    return {"rho_x_g": leading(0.), "rho_shifted": [leading(beta) for beta in shifted],
            "betas": list(shifted)}


def named_metrics(exact, measured, predicted, baseline, scale):
    n = exact.size
    low = 1e-30
    clean_error = float(np.linalg.norm(predicted - exact))
    rms_error = float(np.linalg.norm(predicted - measured) / np.sqrt(n))
    return {"rms": rms_error, "sigma": rms_error / scale,
            "deterministic_sigma": clean_error / (np.sqrt(n)*scale),
            "rel_target_increment": clean_error / max(np.linalg.norm(exact-baseline), low)}


def score_family(modules, family, args):
    mod, _, _, _ = modules
    base, train = load_data(mod, family)
    held = mod.read_npz(base / "frequency_holdout.npz")
    sealed = mod.read_npz(base / "offline_truth_and_circuit.npz")
    hold_models = {False: mod.make_coarse(float(held["frequency_hz"]))}
    target = args.out / "scores" / family
    target.mkdir(parents=True, exist_ok=True)
    truth_block = mod.w2.make_block(mod.make_coarse(float(train["frequency_hz"])),
                                    float(train["frequency_hz"]), sealed["Z_b"][0])
    true_link = mod.w2.true_link(sealed, 0)
    directory = args.out / "online" / family
    results = []
    for index in range(min(4 if family == "classic" else 5, len(train["scenario_ids"]))):
        ids = {stem(train, index, a, m) for a, m in product(args.fronts, args.methods)}
        if not all((directory / f"{name}.json").exists() for name in ids):
            continue
        if args.mechanisms:
            tests = material_mechanisms(truth_block, sealed["chi_coarse"][index].ravel())
        for name in sorted(ids):
            row = json.loads((directory / f"{name}.json").read_text())
            path = directory / f"{name}.npz"
            if path.exists():
                arrays = mod.read_npz(path)
                mod.score_arm(row, arrays, train, held, sealed, hold_models)
                unmask = np.ix_(HOLD, HOLD)
                sigma = float(train["raw_sigma"])
                raw_train_clean = sealed["raw_clean"][index, 0]
                common_fit = true_link.predict(truth_block.forward(arrays["chi"].ravel()) + sealed["drift"][index, 0])
                h1 = named_metrics(raw_train_clean[LAST][unmask], train["raw_obs"][index, LAST][unmask],
                                   common_fit[unmask], raw_train_clean[0][unmask], sigma)
                h1_native = named_metrics(raw_train_clean[LAST][unmask], train["raw_obs"][index, LAST][unmask],
                                          arrays["fit_predicted_raw_target"][unmask], raw_train_clean[0][unmask], sigma)
                h2 = named_metrics(sealed["raw_clean"][index, 1, LAST], held["raw_obs"][index, LAST],
                                   arrays["holdout_common_physics_raw_target"], sealed["raw_clean"][index, 1, 0],
                                   float(held["raw_sigma"]))
                h2_native = named_metrics(sealed["raw_clean"][index, 1, LAST], held["raw_obs"][index, LAST],
                                   arrays["holdout_predicted_raw_target"], sealed["raw_clean"][index, 1, 0],
                                   float(held["raw_sigma"]))
                # Integrate the piecewise-constant reconstruction on the independent fine material samples.
                fine = arrays["truth_fine"]
                scale = fine.shape[0] // mod.COARSE_SIDE
                lifted = arrays["chi"].repeat(scale, axis=0).repeat(scale, axis=1)
                if lifted.shape != fine.shape:
                    raise ValueError("The native reconstruction must tile the fine material grid")
                finem = mod.w2.material_metrics(lifted, fine)
                row.update(h1_rms=h1["rms"], h2_rms=h2["rms"],
                           h1_sigma=h1["sigma"], h1_clean_sigma=h1["deterministic_sigma"],
                           h1_rel=h1["rel_target_increment"], h2_sigma=h2["sigma"],
                           h2_clean_sigma=h2["deterministic_sigma"], h2_rel=h2["rel_target_increment"],
                           h1_native_sigma=h1_native["sigma"], h2_native_sigma=h2_native["sigma"],
                           material_rel_l2=finem["material_l2_relative"],
                           material_inside_rel_l2=finem["target_interior_l2_relative"],
                           material_background_rms=finem["background_ghost_rms"], iou=finem["support_iou"],
                           candidate=str(path.relative_to(ROOT)),
                           score_arrays=str((target / f"{name}.npz").relative_to(ROOT)))
                arrays["fit_common_physics_raw_target"] = common_fit
                arrays["h1_observed"] = train["raw_obs"][index, LAST][unmask]
                arrays["h1_receivers"] = HOLD
                arrays["h1_noise_rms"] = np.asarray(sigma)
                arrays["h2_observed"] = held["raw_obs"][index, LAST]
                arrays["h2_noise_rms"] = np.asarray(held["raw_sigma"])
                if args.mechanisms:
                    row.update(tests)
                mod.atomic_npz(target / f"{name}.npz", arrays)
            results.append(row)
    mod.dump_json(target / "metrics.json", results)
    if results:
        fields = ["mother", "source_observation", "calibration", "method", "status", "stop", "wall_s",
                  "setup_wall_s", "fixed_calibration_wall_s", "cpu_s", "paid_candidate_s", "budget_s", "material_rel_l2",
                  "material_inside_rel_l2", "material_background_rms", "iou", "h1_rms", "h1_sigma", "h1_clean_sigma", "h1_rel",
                  "h2_rms", "h2_sigma", "h2_clean_sigma", "h2_rel", "h1_native_sigma", "h2_native_sigma",
                  "holdout_raw_increment_relative_clean", "rho_x_g",
                  "rho_shifted", "score_arrays"]
        with (target / "metrics.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit", "score"))
    parser.add_argument("--family", nargs="+", choices=TM_DATA, default=tuple(TM_DATA))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--fronts", nargs="+", choices=FRONTS, default=tuple(FRONTS))
    parser.add_argument("--seconds", type=float, default=30.)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mechanisms", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.seconds <= 0 or args.iterations <= 0:
        parser.error("Positive wall budget and iteration limit are required")
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot

    reserve_mac_memory_slot("Paper 1 scalar TM replay")
    with threadpool_limits(limits=1), legacy_sources() as modules:
        legacy = modules[0]
        for family in args.family:
            if args.phase == "score":
                score_family(modules, family, args)
                continue
            legal, oracle = prepare_legal(legacy, family, args.out)
            if args.phase == "prepare":
                print(legal, flush=True)
                continue
            train = legacy.read_npz(legal)
            oracle_data = legacy.read_npz(oracle) if "oracle" in args.fronts else None
            for index in range(min(4 if family == "classic" else 5, len(train["scenario_ids"]))):
                order = list(np.roll(np.asarray(args.methods), index % len(args.methods)))
                for frontkey in args.fronts:
                    directory = args.out / "online" / family
                    if all(completed_fit(directory / (stem(train, index, frontkey, m) + ".json"),
                                         args.seconds, args.iterations) is not None
                           for m in order):
                        continue
                    fit, elapsed = prepared_front(legacy, train, index, frontkey, oracle_data)
                    for method in order:
                        fit_one(modules, train, fit, elapsed, index, frontkey, method, args.seconds,
                                args.iterations, directory)


if __name__ == "__main__":
    main()
