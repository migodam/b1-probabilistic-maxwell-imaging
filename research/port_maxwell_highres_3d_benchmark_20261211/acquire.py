"""Generate new cross-discretization full-wave observations and vault the answers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from contract import (
    ACTIVE, DEFAULT_ARTIFACTS, FIT_FREQS, FREQUENCIES, PORT_COUNT, SEED, SNRS,
    TARGETS, acquisition_times, build_design, coded, held_probe_response, load_states,
    write_json, write_npz,
)
from physics import Fixture


def rotate_z(p, angle):
    cs, sn = np.cos(angle), np.sin(angle)
    return p @ np.array([[cs, -sn, 0.], [sn, cs, 0.], [0., 0., 1.]])


def box(p, center, half, angle=0.):
    return np.all(np.abs(rotate_z(p - center, angle)) < half, axis=-1)


def ball(p, center, radii):
    return np.sum(((p - center) / radii) ** 2, axis=-1)


def contrast(p, target):
    p = np.asarray(p)
    x = np.zeros(len(p))
    if target == "four_cubes":
        for center, half, value, angle in [
            ((-.281, .272, -.251), .163, 2.0, .07),
            ((.265, -.285, -.274), .175, 2.55, -.10),
            ((-.253, -.272, .259), .167, 3.0, -.08),
            ((.276, .260, .274), .173, 3.50, .09),
        ]:
            x[box(p, center, half, angle)] = value
    elif target == "eccentric_core_shell":
        outer = ball(p, [-.018, .026, -.019], [.463, .412, .452]) < 1
        core = ball(p, [.102, -.047, .061], [.244, .219, .254]) < 1
        x[outer] = 1.5
        x[core & outer] = 4.4
    elif target == "hollow_cube":
        q = rotate_z(p - [-.013, .021, -.017], .17)
        x[np.all(np.abs(q) < [.425, .408, .439], axis=-1)] = 2.25
        x[np.all(np.abs(q) < [.259, .254, .278], axis=-1)] = 0.
        opening = ((q[:, 0] - .05)**2 + (q[:, 1] + .05)**2 < .171**2) & (q[:, 2] > 0.)
        x[opening] = 0.
    elif target == "two_cubes":
        x[box(p, [-.240, -.113, .097], [.190, .192, .189], .15)] = 1.7
        x[box(p, [.267, .117, -.115], [.210, .204, .206], -.28)] = 3.35
    elif target == "crossed_bars":
        x[box(p, [.008, -.076, .162], [.465, .111, .116], .165)] = 2.25
        x[box(p, [-.076, .022, -.169], [.446, .118, .111], .165 + np.pi/2)] = 3.1
    elif target == "graded_shell":
        q = rotate_z(p - [-.024, .021, -.025], .31)
        radius = ball(q, [0., 0., 0.], [.506, .395, .443])
        outer = radius < 1
        x[outer] = 1.94 + 1.12 * q[outer, 0] + .43 * q[outer, 2] + .38 * radius[outer]
        x[ball(q, [.101, -.034, .032], [.177, .204, .155]) < 1] = .12
    else:
        raise ValueError(target)
    return x


def volume_average(points, h, name, order=4):
    samples = (np.arange(order) + .5) / order - .5
    x = np.zeros(len(points))
    for shift in np.ndindex(order, order, order):
        x += contrast(points + h * samples[list(shift)], name)
    return x / order**3


def parent_grid(x):
    n = x.shape[0] // 2
    return x.reshape(n, 2, n, 2, n, 2).mean(axis=(1, 3, 5))


def thermal(rng, shape, *, symmetric=False):
    if symmetric:
        count = shape[-1]
        i, j = np.triu_indices(count)
        draws = thermal(rng, (*shape[:-2], len(i)))
        result = np.zeros(shape, dtype=complex)
        result[..., i, j] = result[..., j, i] = draws
        return result
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def generate(name, artifacts, *, fft_workers=1, device="cpu"):
    started = perf_counter()
    model_factory = Fixture
    if device == "mps":
        from mps_physics import MPSFixture
        model_factory = MPSFixture
    with np.load(artifacts / "legal" / "design.npz") as config:
        codes = config["codes"]
        n_fine = int(config["n_truth"])
    generator = np.random.default_rng(SEED + 200 + TARGETS.index(name))
    # One fabrication draw for this independent specimen's fixture session,
    # shared by all frequencies, SNRs, coded methods and holdout.
    tolerance = generator.uniform(.995, 1.005, (PORT_COUNT-len(ACTIVE), 3, 3))
    clean = {view: [] for view in ("coded", "fixed", "ideal", "h1", "blank_h1")}
    audit = []
    fine_s = []
    for f in FREQUENCIES:
        fixture = model_factory(n_fine, f, fine=True, held=True, fft_workers=fft_workers)
        x_fine = volume_average(fixture.points, fixture.h, name).reshape(fixture.shape)
        s, _, _, residual = fixture.evaluate(x_fine.ravel())
        st = s[:PORT_COUNT, :PORT_COUNT]
        if residual > 1e-5 or not np.isfinite(residual):
            raise RuntimeError(f"{name} {f} GHz fine VIE residual {residual:.4g} exceeds 1e-5")
        gamma = load_states(codes, f, tolerance)
        coded_values = coded(st, gamma)
        if f in FIT_FREQS:
            clean["coded"].append(coded_values)
            clean["fixed"].append(st[np.ix_(ACTIVE, ACTIVE)])
            clean["ideal"].append(st)
            clean["h1"].append(held_probe_response(s, gamma))
            clean["blank_h1"].append(held_probe_response(fixture.background_S, gamma))
        else:
            clean["h2"], clean["blank_h2"] = coded_values, coded(fixture.background_S[:PORT_COUNT, :PORT_COUNT], gamma)
        fine_s.append(s)
        audit.append({"frequency": f, "max_original_residual": float(residual),
                      "max_singular_S16": float(np.linalg.svd(st, compute_uv=False)[0]),
                      **fixture.last_audit, "ledger": dict(fixture.ledger)})

    clean = {key: np.array(value) for key, value in clean.items()}
    online = {}
    private = {"x_fine": x_fine, "x_projected": parent_grid(x_fine), "tolerance": tolerance,
               "fine_s": np.array(fine_s), "h1_clean": clean["h1"], "h2_clean": clean["h2"],
               "h1_blank": clean["blank_h1"], "h2_blank": clean["blank_h2"],
               "coded_clean": clean["coded"], "fixed_clean": clean["fixed"], "ideal_clean": clean["ideal"]}
    draws = {view: thermal(generator, clean[view].shape, symmetric=view != "h1")
             for view in ("coded", "fixed", "ideal", "h1", "h2")}
    for snr in SNRS:
        schedule = acquisition_times(snr)
        for view in ("coded", "fixed", "ideal", "h1", "h2"):
            sigma = schedule[view if view in schedule else "coded"]["thermal_sigma"]
            destination = online if view in schedule else private
            destination[f"{view}_{snr}"] = clean[view] + sigma * draws[view]
            destination[f"{view}_sigma_{snr}"] = sigma
    write_npz(artifacts / "vault" / f"{name}.npz", **private)
    write_json(artifacts / "vault" / f"{name}_audit.json",
               {"target": name, "seconds": perf_counter() - started, "true_solver": audit})
    write_npz(artifacts / "legal" / f"{name}.npz", **online)
    print(f"{name} legal multi-frequency observations sealed from labels after {perf_counter()-started:.1f}s",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--design-only", action="store_true")
    parser.add_argument("--design-done", action="store_true")
    args = parser.parse_args()
    if args.n < 12:
        raise ValueError("minimum inverse grid is 12^3")
    if not args.design_done:
        build_design(args.n, 2 * args.n, args.artifacts)
    if not args.design_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            work = [pool.submit(generate, name, args.artifacts, device=args.device) for name in TARGETS]
            for future in work:
                future.result()


if __name__ == "__main__":
    main()
