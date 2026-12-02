"""Independent finite-inclusion audit of the topology score's sign and port factors."""

import argparse
import json
from pathlib import Path

import numpy as np

import bie
from observation import Observation
from invert_fields import derivative_epsilon, free_fields
from shape_geometry import circle


def ring(count, radius, shift):
    t = 2 * np.pi * np.arange(count) / count + shift
    return radius * np.column_stack((np.cos(t), np.sin(t)))


def reciprocal_fields(observation, boundaries, epsilon, pol, points):
    k0 = observation.k0
    state = bie.solve_state(boundaries, epsilon, k0, observation.ports(pol), order=5)
    inc, grad_inc = state.field(points)
    receiver, radial = observation.receivers, observation.receiver_directions
    if pol == 'TM':
        port = observation.ports(pol, receiver, 'point')
        coeff = 1.0
    else:
        tangent = np.column_stack((-radial[:, 1], radial[:, 0]))
        port = bie.Ports(receiver, receiver, pol, source_kind='dipole',
                         receiver_directions=tangent, source_directions=radial)
        coeff = -1j / k0
    reciprocal = bie.solve_state(boundaries, epsilon, k0, port, order=5)
    rec, grad_rec = reciprocal.field(points)
    return state, (inc, grad_inc, coeff * rec, coeff * grad_rec)


def audit():
    k0 = 2 * np.pi
    roi = np.array([-0.8, 0.8, -0.8, 0.8])
    sources, receivers = ring(7, 1, 0.07), ring(13, 3.7, 0.17)
    radial = receivers / np.linalg.norm(receivers, axis=1, keepdims=True)
    observation = Observation(k0, roi, sources, receivers, radial, 'plane', {},
                              {}, {p: np.ones(len(sources)) for p in ('TM', 'TE')}, {})
    object_curve = circle((0.045, -0.095), 0.291, 3.6, count=36)
    host_boundary = bie.Boundary(object_curve.points, 1, 0, panels=36)
    cases = (
        ('vacuum_birth', (), np.array([1.0]), (0.29, -0.135), 0, 2.75),
        ('exterior_birth', (host_boundary,), np.array([1.0, 3.6]), (0.47, -0.18), 0, 2.75),
        ('interior_void', (host_boundary,), np.array([1.0, 3.6]), (0.11, -0.04), 1, 1.0),
        ('interior_dielectric', (host_boundary,), np.array([1.0, 3.6]), (0.11, -0.04), 1, 5.4),
    )
    results, vacuum = [], {}
    for case, common, epsilon, center, host_region, target in cases:
        points, polars = np.array([center]), {}
        for pol in ('TM', 'TE'):
            host, fields = reciprocal_fields(observation, common, epsilon, pol, points)
            if not common:
                analytic = free_fields(observation, pol, points)
                vacuum[pol] = [float(np.linalg.norm(a - b) / max(1e-15, np.linalg.norm(a)))
                               for a, b in zip(analytic, fields)]
            derivative = derivative_epsilon(observation, pol, np.array([epsilon[host_region]]),
                                            np.array([target]), fields)[0]
            scales = []
            for radius in (0.052, 0.037, 0.023, 0.014):
                disk = circle(center, radius, target, count=20)
                boundary = bie.Boundary(disk.points, len(epsilon), host_region, panels=20)
                changed = bie.value(common + (boundary,), np.r_[epsilon, target], k0,
                                    observation.ports(pol), order=5)
                secant = (changed - host.prediction) / (np.pi * radius**2)
                cosine = (np.vdot(derivative, secant).real
                          / (np.linalg.norm(derivative) * np.linalg.norm(secant)))
                scales.append(dict(radius=radius, relative=float(np.linalg.norm(derivative - secant)
                                   / np.linalg.norm(derivative)), cosine=float(cosine)))
            polars[pol] = scales
        results.append(dict(case=case, polarizations=polars))
    return dict(vacuum_green_formula_relative=vacuum, finite_disk=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(args.output)
    for group in result['finite_disk']:
        print(group['case'], {p: r[-1] for p, r in group['polarizations'].items()})


if __name__ == '__main__':
    main()
