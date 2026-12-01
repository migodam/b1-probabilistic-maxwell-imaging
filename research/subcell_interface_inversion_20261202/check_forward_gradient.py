"""Finite differences and transpose tests for the full scattered-wave system."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_forward import BASE, obs_id
from forward import WaveSolver
from interface import Interface


def relative(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-15))


def ports(wave, model, pol, phi, amplitude, state, tape, direction, target, steps):
    dphi, damp = direction
    dcoef = model.jvp(tape, dphi, damp)
    port_dot = wave.jvp(state, dcoef)
    weight = state.y - target
    gphi, gamp = model.vjp(tape, wave.vjp(state, weight))
    adjoint = np.vdot(gphi, dphi).real + np.vdot(gamp, damp).real
    jvp_dot = np.vdot(weight, port_dot).real
    jacobian = model.jacobian(tape)
    sparse_dot = jacobian @ np.r_[dphi.ravel(), np.ravel(damp)]

    result = dict(duality=relative(adjoint, jvp_dot),
                  sparse_dot=relative(sparse_dot, dcoef.ravel()), fd=[])
    for h in steps:
        cp = model.coefficients(phi+h*dphi, amplitude+h*damp, pol)[0]
        cm = model.coefficients(phi-h*dphi, amplitude-h*damp, pol)[0]
        plus, minus = wave.solve(cp).y, wave.solve(cm).y
        fd = (plus-minus)/(2*h)
        fp, fm = .5*np.linalg.norm(plus-target)**2, .5*np.linalg.norm(minus-target)**2
        result['fd'].append(dict(h=h, coefficients=relative((cp-cm)/(2*h), dcoef),
                                 complex_ports=relative(fd, port_dot),
                                 real_objective=relative((fp-fm)/(2*h), adjoint)))
    return result


def local_checks():
    n = 8
    x, y = np.meshgrid(np.arange(n) - (n-1)/2, np.arange(n) - (n-1)/2)
    model = Interface(n=n, refine=4)
    rng = np.random.default_rng(421)
    dphi = rng.normal(size=(n, n))
    results = []
    for name, phi in [('axis_gridline', .5+.055*(x+.5)), ('tilt', .5+.03*x+.08*y),
                      ('zero_normal', np.full_like(x, .4))]:
        amp = 4.3
        dcoef, cache = model.coefficients(phi, amp, 'TM')
        average = ((dcoef-1)/amp).reshape(n, 4, n, 4).mean(axis=(1, 3))
        predicted = model.jvp(cache, dphi, 0.)
        differences = []
        for h in (3e-5, 1e-5, 3e-6, 1e-6, 3e-7):
            plus = model.coefficients(phi+h*dphi, amp, 'TM')[0]
            minus = model.coefficients(phi-h*dphi, amp, 'TM')[0]
            differences.append(dict(h=h, error=relative(predicted, (plus-minus)/(2*h))))
        results.append(dict(name=name, max_parent_conservation=float(abs(average-phi).max()), fd=differences,
                            fd_error=min(e['error'] for e in differences)))
    return results


def boundary_checks():
    n = 8
    _, x = np.indices((n, n))
    phi = (x >= n//2).astype(float)
    model = Interface(n=n, refine=4)
    verification = []
    for column, sign in [(n//2-1, 1.), (n//2, -1.)]:
        direction = np.zeros_like(phi)
        direction[n//2, column] = sign
        for pol in ('TE', 'TM'):
            base, cache = model.coefficients(phi, 4.3, pol)
            tangent = model.jvp(cache, direction, 0.)
            errors = []
            for h in (3e-5, 3e-6, 3e-7):
                update = model.coefficients(phi+h*direction, 4.3, pol)[0]
                errors.append(dict(h=h, error=relative((update-base)/h, tangent)))
            verification.append(dict(pol=pol, base_phi=float(phi[n//2, column]), one_sided_fd=errors))
    return verification


def checks(variant, exterior_h, steps, direction_names, check_coefficient):
    refine, order, moments = variant
    n = 32
    x, y = np.meshgrid(np.linspace(-1., 1., n), np.linspace(-1., 1., n))
    # A tilted, varying dielectric gradient coupled to a nonuniform amplitude.
    phi = .17 + .65 / (1+np.exp(-6*(x+.38*y-.15*np.sin(4*y))))
    phi *= 1-.46*np.exp(-12*((x+.4)**2+(y-.32)**2))
    amplitude = 3.8+.55*np.sin(4*x-2*y)+.38*np.cos(2*x+3*y)
    direction_shape = .4*np.cos(6*x+3*y)*np.sin(3*x-y)
    direction_amp = .6*np.cos(3*x-3*y)+.3*np.sin(5*y)
    for pol in ('TE', 'TM'):
        with np.load(BASE / 'offline' / f'{obs_id("shell", pol)}.npz') as saved:
            select_tx, select_rx = [2, 5, 13], [0, 8, 17, 30]
            theta = saved['theta'][select_tx]
            xy, rp = saved['rx_xy'][select_rx], saved['rx_pol'][select_rx]
            target = saved['clean'][np.ix_(select_rx, select_tx)]
        w = WaveSolver(pol, theta, xy, rp, n=n, refine=refine, order=order, moments=moments, exterior_h=exterior_h)
        model = Interface(n=n, refine=refine*moments)
        coef, cache = model.coefficients(phi, amplitude, pol)
        state = w.solve(coef)
        jacobian = w.jacobian(state).reshape(*state.y.shape, -1)
        combo = model.jvp(cache, direction_shape, direction_amp)
        jac_contract = np.einsum('rtk,k->rt', jacobian, combo.ravel())
        compare = relative(jac_contract, w.jvp(state, combo))
        terms = {'shape': (direction_shape, np.zeros_like(direction_amp)),
                 'amplitude': (np.zeros_like(direction_shape), direction_amp),
                 'joint': (direction_shape, direction_amp)}
        result = {name: ports(w, model, pol, phi, amplitude, state, cache, direction, target, steps)
                  for name, direction in terms.items() if name in direction_names}
        dcoef = np.zeros_like(coef)
        local_direction = direction_shape.repeat(refine*moments, axis=0).repeat(refine*moments, axis=1)
        if pol == 'TE':
            dcoef[:, :, 2] = local_direction
        else:
            dcoef = local_direction
        record = dict(pol=pol, refine=refine, order=order, moments=moments, exterior_h=exterior_h,
                      solve_residual=state.residual, dense_jacobian_relative=compare, cases=result)
        if check_coefficient:
            h = 3e-5
            jvp = w.jvp(state, dcoef)
            fd = (w.solve(coef+h*dcoef).y-w.solve(coef-h*dcoef).y)/(2*h)
            record['coefficient_fd_relative'] = relative(jvp, fd)
        print(f'{pol} {variant}, residual {state.residual:.3g}, dense {compare:.3g}, '
              f'best tested FD complex {min(s["complex_ports"] for d in result.values() for s in d["fd"]):.3g}', flush=True)
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', default=['1:2:1', '1:2:4'])
    parser.add_argument('--exterior-h', type=float)
    parser.add_argument('--steps', nargs='+', type=float, default=[3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5])
    parser.add_argument('--reuse-wave-results', type=Path)
    parser.add_argument('--directions', nargs='+', default=['shape', 'amplitude', 'joint'],
                        choices=['shape', 'amplitude', 'joint'])
    parser.add_argument('--skip-standalone-coefficient', action='store_true')
    args = parser.parse_args()
    results = {'local': local_checks(), 'boundary': boundary_checks(), 'wave': []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.reuse_wave_results:
        results['wave'] = json.loads(args.reuse_wave_results.read_text())['wave']
    else:
        for variant in args.variants:
            for record in checks(tuple(map(int, variant.split(':'))), args.exterior_h, args.steps,
                                 args.directions, not args.skip_standalone_coefficient):
                results['wave'].append(record)
                args.output.write_text(json.dumps(results, indent=2)+'\n')
    args.output.write_text(json.dumps(results, indent=2)+'\n')
    for event in results['local']:
        assert event['max_parent_conservation'] < 5e-9
        assert event['fd_error'] < 1e-5
    for event in results['boundary']:
        assert min(step['error'] for step in event['one_sided_fd']) < 1e-5
    for event in results['wave']:
        assert event['solve_residual'] < 1e-9
        assert event['dense_jacobian_relative'] < 1e-8
        if 'coefficient_fd_relative' in event:
            assert event['coefficient_fd_relative'] < 1e-4
        for direction in event['cases'].values():
            assert direction['duality'] < 1e-8
            assert direction['sparse_dot'] < 1e-8
            assert min(s['complex_ports'] for s in direction['fd']) < 1e-5
            assert min(s['real_objective'] for s in direction['fd']) < 1e-5


if __name__ == '__main__':
    main()
