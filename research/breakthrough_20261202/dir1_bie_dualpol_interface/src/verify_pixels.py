"""Independent circular ports and exact discrete material derivative checks."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from bie_analytic import layer_ports
from invert_pixels import make_operator, predict_selected
from research.base_polarization_20261202.coarse import _tm_regular
from research.base_polarization_20261202.te_operator import TEOperator


def relative(value, reference):
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def directions(count, shift):
    a = np.arange(count) * (2*np.pi/count) + shift
    return np.column_stack((np.cos(a), np.sin(a)))


def centers(n, side):
    x = (np.arange(n) + .5 - n/2) * side / n
    x, y = np.meshgrid(x, x, indexing='xy')
    return np.column_stack((x.ravel(), y.ravel()))


def audit():
    k = 2*np.pi
    roi = np.array([-1., 1., -1., 1.])
    direction = directions(7, .031)
    radial = directions(13, .055)
    receivers = 8 * radial
    antenna = np.column_stack((-radial[:, 1], radial[:, 0]))
    center, radius, dielectric = np.array([.14, -.08]), .38, 4.
    rng = np.random.default_rng(7300)
    n = 16
    values = .2 + .3*rng.random(n*n)
    perturbation = rng.normal(size=n*n)
    finite_difference = 2e-5
    output = {}
    for kind in ('plane', 'point'):
        sources = direction if kind == 'plane' else 7.2*direction
        gain = .72*np.exp(1j*(1+.13*np.arange(len(sources))))
        for pol in ('TM', 'TE'):
            label = f'{kind}_{pol.lower()}'
            wave = make_operator(pol, n, roi, k, sources, receivers, radial, kind, gain)
            physical = wave.solve(values)
            tangent = wave.tangent(physical)
            plus = wave.solve(values+finite_difference*perturbation)
            minus = wave.solve(values-finite_difference*perturbation)
            fd = (plus.y-minus.y)/(2*finite_difference)
            exact = tangent.matvec(perturbation)
            test_weight = rng.normal(size=exact.shape)+1j*rng.normal(size=exact.shape)
            dot_forward = np.vdot(test_weight, exact).real
            dot_adjoint = perturbation @ tangent.rmatvec(test_weight)
            row = dict(state_residual=physical.residual,
                       material_derivative_rel=relative(exact, fd),
                       adjoint_dot_rel=float(abs(dot_forward-dot_adjoint)
                                             / max(abs(dot_forward), abs(dot_adjoint))))
            target = layer_ports(pol, k, [radius], [dielectric, 1.], center, sources,
                                 receivers, receiver_vectors=antenna, source_kind=kind, gains=gain)
            row['analytic_hard_disk_rel_by_n'] = {}
            for size in (32, 48):
                pixel_material = np.where(np.linalg.norm(centers(size, 2.)-center, axis=1) < radius,
                                          dielectric, 1.).reshape(size, size)
                result = predict_selected(dict(epsilon=pixel_material, roi=roi), k0=k,
                                          source_coordinates=sources, receiver_points=receivers,
                                          receiver_directions=radial, polarization=pol,
                                          source_kind=kind, source_gains=gain)
                row['analytic_hard_disk_rel_by_n'][str(size)] = relative(result, target)
            assert row['state_residual'] < 1e-8, row
            assert row['material_derivative_rel'] < 3e-5, row
            assert row['adjoint_dot_rel'] < 2e-12, row
            assert row['analytic_hard_disk_rel_by_n']['48'] < .16, row
            output[label] = row

        # The wide box is the least favorable normalized cell size in this study.
    n, side = 40, 6.0
    xy = centers(n, side)
    wide = np.array([-1., 1., -1., 1.]) * (side / 2)
    dx, dy = (receivers[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)
    for pol in ('TM', 'TE'):
        wave = make_operator(pol, n, wide, k, direction, receivers, radial, 'plane', None)
        if pol == 'TM':
            port_reference = _tm_regular(dx, dy, side/n, k, 'square')
        else:
            port_reference = TEOperator(n=n, side=side, k=k, quadrature='square').receivers(
                receivers, antenna)
        quadrature_error = relative(wave.S, port_reference)
        assert quadrature_error < .0005, quadrature_error
        output[f'wide_quadrature_{pol.lower()}'] = dict(
            n=n, roi_width_lambda=side, square_port_2x2_vs_4x4_rel=quadrature_error)
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    options = parser.parse_args()
    result = audit()
    options.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
