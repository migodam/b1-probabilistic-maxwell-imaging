"""Run the exposed strong-feedback control before creating sealed material cases."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pec_vie import Array, Fixture, compute_waves, gate, green_at, circuit_impedance, part_hermitian


HERE = Path(__file__).resolve().parent
SIGMA = 2e-4


def pilot_geometry(gap, loss=.25, reference=1.):
    centers = np.array([[-.10, -.035, .28 + .12 + gap + .08],
                        [.10, .035, .28 + .12 + gap + .08]])
    axes = np.broadcast_to(np.eye(3)[:2], (2, 2, 3))
    return Array(centers, np.full(2, .16), axes, loss, reference)


def verify_circuit(array):
    green = green_at(1., 1.+.01j)
    output, previous = [], None
    pairs = np.triu_indices(array.nport)
    for order in (5, 8, 11, 14, 17):
        background, _ = circuit_impedance(green, array, order)
        waves = compute_waves(background, 0 * background, array.reference)
        delta = None if previous is None else gate(waves - previous, 0 * waves, pairs, SIGMA)["grid_sigma"]
        output.append({"order": order, "successive_power_wave_sigma": delta})
        previous = waves
    return output


def run(args):
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    array = pilot_geometry(args.gap, args.loss, args.reference)
    green = green_at(1., 1.+.01j)
    both = np.triu_indices(array.nport)
    pol = array.polarization
    cross_mask = pol[both[0]] != pol[both[1]]
    pairs = {"all": both, "cross": (both[0][cross_mask], both[1][cross_mask]),
             "co": (both[0][~cross_mask], both[1][~cross_mask])}
    output = {"gap": args.gap, "reference": args.reference, "loss": args.loss, "sigma_complex_rms": SIGMA,
              "port_quadrature": verify_circuit(array), "mesh": [], "comparisons": []}
    previous_wave = None
    for n in args.n:
        file = folder / f"mesh_n{n}.npz"
        if file.exists():
            with np.load(file) as saved:
                values = {name: saved[name] for name in saved.files}
        else:
            tic = perf_counter()
            fixture = Fixture(n, .24, [0, 0, .28], array, kernel_order=args.kernel_order,
                              port_order=args.port_order, circuit_order=17, workers=args.workers,
                              cell_rule="averaged" if args.exact_port or n == 8 else "helmholtz_average")
            setup = perf_counter() - tic
            contrast = np.broadcast_to(green.materials()["strong"], (len(fixture.points), 3, 3))
            tic = perf_counter()
            dz, _, residual, niter = fixture.state(contrast, tolerance=1e-9)
            values = dict(z=fixture.background, dz=dz, setup=setup, seconds=perf_counter() - tic,
                          residual=residual, bicgstab_max_iterations=niter)
            np.savez_compressed(file, **values)
        z, dz = values["z"], values["dz"]
        full = compute_waves(z, dz, array.reference)
        drop = compute_waves(z, dz, array.reference, drop_feedback=True)
        omission = full - drop
        d_grid = np.zeros_like(full) if previous_wave is None else previous_wave - full
        # Grid defect and deleted-term defect on the same side of the reference are summed.
        records = {name: gate(d_grid, drop - full, mask, SIGMA) for name, mask in pairs.items()}
        output["mesh"].append(dict(n=n, **{k: float(v) for k, v in values.items() if np.ndim(v) == 0},
                                   z_background_min_passivity=float(np.linalg.eigvalsh(part_hermitian(z))[0]),
                                   z_loaded_min_passivity=float(np.linalg.eigvalsh(part_hermitian(z+dz))[0]),
                                   full_wave_max_singular_value=float(np.linalg.norm(full, 2)),
                                   drop_wave_max_singular_value=float(np.linalg.norm(drop, 2)),
                                   loop_norm=float(np.linalg.norm(np.linalg.solve(z, dz), 2))))
        output["comparisons"].append(dict(n=n, previous_n=previous_n if previous_wave is not None else None,
                                         **records))
        if previous_wave is not None:
            # Specifically audit the cosine for the coarse grid, then re-evaluate the deletion on the fine grid.
            actual_coarse = {name: gate(d_grid, previous_drop - previous_wave, mask, SIGMA)
                             for name, mask in pairs.items()}
            output["comparisons"][-1]["coarse_ablation"] = actual_coarse
        print(json.dumps(output["mesh"][-1]), flush=True)
        print(json.dumps(output["comparisons"][-1]), flush=True)
        (folder / "result.json").write_text(json.dumps(output, indent=2) + "\n")
        previous_wave, previous_drop, previous_n = full, drop, n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", nargs="+", type=int, default=[8, 12, 18, 24, 32])
    parser.add_argument("--kernel-order", type=int, default=4)
    parser.add_argument("--port-order", type=int, default=7)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--gap", type=float, default=.12)
    parser.add_argument("--loss", type=float, default=.25)
    parser.add_argument("--reference", type=float, default=1.)
    parser.add_argument("--exact-port", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE / "pilot")
    run(parser.parse_args())
