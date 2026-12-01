"""Authorize the adaptive blind branch only after the prospective entrance tests."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from study_data import RUN, THIS
from acquire import dump


def inspect_gradient(forward, inverse):
    polarizations = set()
    scores = []
    for event in forward['local']:
        assert event['max_parent_conservation'] < 5e-9 and event['fd_error'] < 1e-5
    for event in forward['wave']:
        variant = (event['refine'], event['order'], event['moments'], event['exterior_h'])
        if variant != (3, 2, 1, .0625):
            continue
        polarizations.add(event['pol'])
        assert event['solve_residual'] < 1e-9
        assert event['dense_jacobian_relative'] < 1e-8
        for report in event['cases'].values():
            assert len(report['fd']) >= 2 and report['duality'] < 1e-8 and report['sparse_dot'] < 1e-8
            scores.extend(min(row[key] for row in report['fd']) for key in ('complex_ports', 'real_objective'))
    assert polarizations == {'TM', 'TE'} and max(scores) < 1e-4
    return dict(max_best_forward_central_difference=max(scores), inverse=inverse)


def audit_inverse_exact(path):
    data = json.loads(path.read_text())
    search = [data]
    results = []
    while search:
        item = search.pop()
        if isinstance(item, list):
            search.extend(item)
        elif isinstance(item, dict):
            if ('port_relative_error' in item and 'objective_direction_relative_error' in item
                    and item.get('scheme') == 'frozen' and item.get('refine') == 3 and item.get('order') == 2):
                results.append(item)
            else:
                search.extend(item.values())
    verified = {(r['kind'], r['polarization'], r['direction']) for r in results}
    expected = {(kind, pol, direction) for kind, pol in
                [('subcell_aniso', 'TE'), ('subcell_aniso', 'TM'), ('subcell_iso', 'TE')]
                for direction in ['geometry', 'amplitude', 'joint']}
    assert verified == expected
    assert all(len(r['steps']) >= 3 and r['adjoint_pairing_absolute_error'] < 1e-10 for r in results)
    worst = max(min(row[k]) for row in results
                for k in ('port_relative_error', 'objective_direction_relative_error'))
    assert worst < 1e-4
    return dict(max_best_blind_backend_fd=worst, verified_directions=len(verified))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--config', type=Path, default=THIS / 'CONFIG_STAGE1B.json')
    parser.add_argument('--gradient', type=Path, required=True)
    parser.add_argument('--inverse-audit', type=Path, required=True)
    args = parser.parse_args()
    expected = {'refine': 3, 'order': 2, 'interface_options': {'ramp_width': .05},
                'wave_options': {'moments': 1, 'exterior_h': .0625}, 'amplitude_nodes_per_axis': 4}
    config = args.config.read_bytes()
    assert json.loads(config) == expected
    gate = json.loads((args.run / 'stage1a_gates.json').read_text())
    primary = [r for r in gate if r['folder'] == 'forward_oracle_moment_frozen']
    assert len(primary) == 3 and not any(r['four_ports_pass_8pct'] for r in primary)
    recovered = [r for r in gate if r['folder'] == 'forward_oracle_compact']
    assert len(recovered) == 1 and recovered[0]['four_ports_pass_8pct'] and recovered[0]['algebra_qualified']
    analytic = json.loads((args.run / 'forward_analytic_compact/analytic_ports.json').read_text())
    assert {r['pol'] for r in analytic} == {'TE', 'TM'}
    assert all(r['vacuum_max_scattered'] == 0 and r['exact_port_error'] <= .02 for r in analytic)
    limits = json.loads((args.run / 'inverse_smoke_compact.json').read_text())
    assert limits['synthetic_only'] and limits['full_width']['shape'] == [24, 12]
    assert limits['full_width']['all_lanes_audited_update']
    smoking_lanes = sorted((args.run / 'inverse_smoke_compact').glob('subcell32_*.json'))
    assert len(smoking_lanes) == 4
    for lane in smoking_lanes:
        body = json.loads(lane.read_text())
        assert body['synthetic'] and body['subcell_config'] == expected
        assert any(r['iteration'] > 0 and r['physical_qualified'] and r['wall_s'] <= 45
                   for r in body['audits'])
    gradient = inspect_gradient(json.loads(args.gradient.read_text()), audit_inverse_exact(args.inverse_audit))
    dest = args.run / 'stage1b_release.json'
    if dest.exists():
        raise FileExistsError('Blind release was already sealed.')
    dump(dest, dict(stage1b_authorized=True, stage1a_primary='failed', stage1a_adaptive='passed_8pct',
                    configuration_sha256=sha256(config).hexdigest(), release_branch='compact_adaptive',
                    qualification=gradient, machine_lanes=limits['full_width'], native=recovered[0]))
    print('Authorized the adaptive compact 32²-parameter blind comparison.', flush=True)


if __name__ == '__main__':
    main()
