"""Compare native solver ports to the sealed analytic disk and vacuum."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_forward import BASE, relative
from forward import WaveSolver
from interface import Interface


def analytic(output, refine, order, moments, exterior_h):
    n, quadrature = 32, 128
    radius, center, epsilon = .315, (.12, -.07), 4.65
    x = ((np.arange(n*quadrature)+.5)/(n*quadrature)-.5)*2.
    mask = (x[None, :]-center[0])**2 + (x[:, None]-center[1])**2 <= radius**2
    fraction = mask.reshape(n, quadrature, n, quadrature).mean(axis=(1, 3))
    decoder = Interface(n=n, refine=refine*moments)
    results = []
    output.mkdir(parents=True, exist_ok=True)
    for pol in ('TE', 'TM'):
        with np.load(BASE / 'acquisition' / f'CIRCLE_{pol}_109.npz') as f:
            theta, xy, rp = f['theta'], f['rx_xy'], f['rx_pol']
            exact, fine = f['exact'], f['estimate']
        wave = WaveSolver(pol, theta, xy, rp, n=n, refine=refine, order=order,
                          moments=moments, exterior_h=exterior_h)
        eps = decoder.coefficients(fraction, epsilon-1, pol)[0]
        state = wave.solve(eps)
        vacuum = wave.solve(decoder.coefficients(fraction, 0., pol)[0])
        target_incident = np.exp(1j*wave.k*(xy[:, 0, None]*np.cos(theta)+xy[:, 1, None]*np.sin(theta)))
        if pol == 'TE':
            target_incident *= rp[:, 1, None]*np.cos(theta)-rp[:, 0, None]*np.sin(theta)
        estimated_incident = wave._receiver(xy, rp, 2.48) @ wave.incident
        result = dict(pol=pol, n=n, refine=refine, order=order, moments=moments, exterior_h=exterior_h,
                      exact_port_error=relative(state.y, exact), fine_port_error=relative(state.y, fine),
                      fine_to_exact=relative(fine, exact), incident_port_error=relative(
                          estimated_incident, target_incident),
                      vacuum_max_scattered=float(abs(vacuum.y).max()), stats=state.stats,
                      setup_stats=wave.setup_stats)
        np.savez_compressed(output/f'analytic_{pol}.npz', native=state.y, exact=exact,
                            fine=fine, vacuum=vacuum.y, phi=fraction)
        results.append(result)
        print(f'{pol} analytic disk {result["exact_port_error"]:.3%}, '
              f'early receiver {result["incident_port_error"]:.3%}, '
              f'vacuum {result["vacuum_max_scattered"]:.3g}', flush=True)
    (output/'analytic_ports.json').write_text(json.dumps(results, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--refine', type=int, default=3)
    parser.add_argument('--order', type=int, default=2)
    parser.add_argument('--moments', type=int, default=1)
    parser.add_argument('--exterior-h', type=float, default=.0625)
    args = parser.parse_args()
    analytic(args.output, args.refine, args.order, args.moments, args.exterior_h)


if __name__ == '__main__':
    main()
