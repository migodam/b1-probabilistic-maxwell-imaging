"""Load exposed TE mirror pairs and extend their fixed-geometry port spectra to 1–6 GHz."""
from pathlib import Path
from time import perf_counter
import argparse
import importlib.util
import json

import numpy as np


HERE = Path(__file__).resolve().parent
PRIOR = Path('research/port_maxwell_loaded_parity_20261206')


def load_module(path):
    spec = importlib.util.spec_from_file_location('archived_te_ports', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parents[2])
    parser.add_argument('--out', type=Path, default=HERE)
    args = parser.parse_args()
    source = args.root / PRIOR
    te = load_module(source / 'te_ports.py')
    geometry = ('ellipse', 'two_disks')
    grids = (208, 277)
    frequencies_ghz = np.arange(1., 7.)
    signs = (-1, 1)
    z = np.empty((len(grids), len(geometry), len(signs), len(frequencies_ghz), 2, 2), complex)
    ids = np.empty(z.shape[:4], dtype='U96')
    records = []
    start = perf_counter()
    with np.load(source / 'inputs/te_physical.npz') as archived:
        for h, grid in enumerate(grids):
            for k, freq in enumerate(frequencies_ghz):
                solver = te.HzReference(grid, freq / 3, samples=6)
                for g, shape in enumerate(geometry):
                    for s, sign in enumerate(signs):
                        if freq == 3:
                            row, = np.flatnonzero((archived['geometry'] == shape) &
                                                   (archived['branch_sign'] == sign) &
                                                   (archived['frequency_over_center'] == 1.))
                            key = 'z_target' if h == 0 else 'z_target_refined_native'
                            z[h, g, s, k] = archived[key][row]
                            ids[h, g, s, k] = f"{archived['ids'][row]}::{key}"
                            continue
                        computed = solver.solve(shape, sign)
                        z[h, g, s, k] = computed['z']
                        obs_id = f'pmw26_exposed_te_{shape}_{sign:+d}_f{int(freq)}ghz_hz{grid}'
                        ids[h, g, s, k] = obs_id
                        records.append(dict(id=obs_id, seconds=computed['seconds'],
                                            algebraic_residual=computed['residual'],
                                            support_disjoint=computed['support_disjoint']))
                print(f'Hz {grid}, {freq:g} GHz completed', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / 'te_port_spectra.npz', z=z, observations=ids, grids=grids,
                        signs=signs, geometry=geometry, frequency_ghz=frequencies_ghz,
                        center_ghz=3., cells_in_wavelength_at_center=[te.LX, te.LY])
    summary = dict(source=str(PRIOR), reused_center='inputs/te_physical.npz',
                   actual_wall_seconds=perf_counter() - start, fresh_solves=records,
                   fresh_solve_count=len(records), finite_readouts=True, grids=grids,
                   min_hermitian_port_impedance_eig=float(np.linalg.eigvalsh((z + z.conj().swapaxes(-1,-2))/2).min()),
                   max_port_reciprocity_abs=float(abs(z-z.swapaxes(-1,-2)).max()),
                   span='six discrete samples, fixed geometry, nominal 3 GHz',
                   shape_order='mesh, exposed geometry, mirror sign, frequency, receive, transmit')
    (args.out / 'te_acquisition.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
