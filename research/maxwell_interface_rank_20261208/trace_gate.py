"""Raw Port--Maxwell test of the shared trace, using archived Mie waves only as truth."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from cut_trace import cut_surface
from trace_maxwell import Transmission, trace_grid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "interface_oed_20261207"))
from sphere_forward import (CENTER, K, LFT, PORT_SCALE, POSITIONS, RADIUS, SIGMA, ZB,
                            make_measurement, mie_far, polar_modes)


def pack_rms(data):
    return float(np.linalg.norm(data) / np.sqrt(data.size))


def mapped(z, chart):
    return chart.apply(np.linalg.inv(z) - np.linalg.inv(ZB))


def run(output):
    tx, pol = polar_modes(POSITIONS)
    fit = np.triu(np.ones((8, 8), bool)) & (np.arange(8)[None] < 6)
    hold = np.triu(np.ones((8, 8), bool)) & ~fit
    output.mkdir(parents=True, exist_ok=True)
    result, arrays = [], {}
    for eps in (8.6 + .26j, 12 + .26j):
        key = str(eps.real).replace('.', 'p')
        truth = PORT_SCALE * mie_far(RADIUS, eps, CENTER, tx, pol, -tx, pol)
        truth = (truth + truth.T) / 2
        measurement = make_measurement(ZB, ZB + truth, 71880, "nominal", ideal_standards=True)
        wave_truth = measurement.raw_target_clean
        chart = LFT(measurement.truth["ideal_native_map"])
        arrays[key + '_truth'] = wave_truth
        for mother_n, degree in ((24, 5), (24, 7), (24, 9), (32, 11)):
            start = perf_counter()
            grid = trace_grid(degree)
            s, _, _, cells = cut_surface(grid, CENTER, RADIUS, np.empty(0), mother_n)
            model = Transmission([s], [eps], grid, K, CENTER, tx, pol, -tx, pol)
            z = ZB + PORT_SCALE * model.response
            raw = mapped(z, chart)
            start_diag = perf_counter()
            record = dict(epsilon=[eps.real, eps.imag], mother=mother_n, ell=degree,
                          fit_sigma=pack_rms((raw - wave_truth)[fit]) / SIGMA,
                          held_sigma=pack_rms((raw - wave_truth)[hold]) / SIGMA,
                          ntrace=len(model.system), quadrature=len(grid.weight),
                          cut_cells_sampled=len(np.unique(cells,axis=0)),
                          sphere_radius_discrepancy=float(max(abs(s.r-RADIUS))),
                          residual=float(model.residual()),
                          reciprocity_sigma=pack_rms(raw-raw.T)/SIGMA, wall_s=start_diag-start,
                          condition=float(np.linalg.cond(model.system)))
            result.append(record)
            arrays[f'{key}_n{mother_n}_l{degree}'] = raw
            print(record, flush=True)
        # Combine one genuine shape direction with translation, radius and complex material.
        grid = trace_grid(7)
        rad_derivative = .017
        dcentre = np.array([.014, -.022, .019])
        deps = .23 - .071j
        dshape = np.array([.07, -.045, .02, .016, .013, .018])
        s, dr, ds, cells = cut_surface(grid, CENTER, RADIUS, np.zeros_like(dshape))
        parameter_direction = np.r_[dcentre,rad_derivative,dshape]
        change = (dr @ parameter_direction, ds @ parameter_direction)
        base = Transmission([s], [eps], grid, K, CENTER, tx, pol, -tx, pol)
        dz = PORT_SCALE * base.tangent([change], np.array([deps]), dcentre)
        u = np.linalg.inv(ZB + PORT_SCALE * base.response)
        exact = chart.jvp(u - np.linalg.inv(ZB), -u @ dz @ u)
        record = dict(epsilon=[eps.real, eps.imag], derivative=[])
        for step in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5):
            values = []
            for sign in (1, -1):
                d = sign * step
                s, _, _, other = cut_surface(grid, CENTER+d*dcentre,
                                             RADIUS+d*rad_derivative, d*dshape)
                model = Transmission([s], [eps+d*deps], grid, K, CENTER+d*dcentre, tx, pol, -tx, pol)
                values.append((mapped(ZB + PORT_SCALE * model.response, chart), int(np.count_nonzero(np.any(other!=cells,axis=1)))))
            fd = (values[0][0]-values[1][0])/(2*step)
            record['derivative'].append([step, float(np.linalg.norm(fd-exact)/np.linalg.norm(exact)),
                                         max(item[1] for item in values)])
        result.append(record)
        print(record, flush=True)
    (output / "trace_gate.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(output / "trace_gate_waves.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
