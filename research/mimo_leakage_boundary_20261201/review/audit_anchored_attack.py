"""Replay the four anchored load states using only their physically scheduled sources."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from audit_attack import AMPLITUDE
from oracle import disk_model, grid_centers, simultaneous

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def check():
    data = STUDY / 'results' / 'gate1'
    ledger = json.loads((data / 'ledger.json').read_text())
    controls = STUDY / 'theory'
    index = json.loads((controls / 'verification' / 'index.json').read_text())
    names = [a['id'] for a in ledger['actions']]
    assert names == index['load_names']
    coords = grid_centers(32)
    with np.load(data / 'public_protocol.npz') as p:
        gamma, chains = p['calibrated'], p['chains']
        mask = np.zeros((len(gamma), len(chains)), bool)
        mask[p['train']], mask[p['held']] = p['active_train'], p['active_held']
    anchors = [i for i, item in enumerate(mask) if item.sum() != len(chains)]
    assert len(anchors) == 4 and all(mask[i].sum() == 2 for i in anchors)
    checks = []
    for path in sorted((controls / 'refits').glob('*.npz')):
        with np.load(path) as saved, np.load(controls / 'verification' / path.name) as expected:
            positions = saved['positions']
            n = len(positions)
            for panel in ('raw', 'reaction'):
                measured = []
                for material in (0, 1):
                    case = []
                    for j, band in enumerate((400, 460)):
                        prefix = f'{panel}_side{material}_f{band}_'
                        chi, series, hidden = (saved[prefix + k] for k in ('cells', 'series', 'hidden_z'))
                        ids = np.flatnonzero(chi)
                        k = band / 400
                        impedance = 8 + 1j * (12 * (k - 1 / k) + 2 * np.cos(np.arange(n))) + series
                        model = disk_model(chi[ids], coords[ids], 32, band, positions, np.full(n, np.sqrt(48.)), impedance)
                        full = np.zeros((n, n), complex)
                        full[8:, 8:] = np.diag((hidden - 50) / (hidden + 50))
                        for t in anchors:
                            full[:8, :8] = gamma[t]
                            ports = chains[mask[t]]
                            drive = AMPLITUDE * np.eye(n)[:, ports]
                            observed = simultaneous(model, full, drive)['b'][chains]
                            case.append(observed)
                            old = expected[panel][material, j, t][:, mask[t]]
                            checks.append({'grade': path.stem, 'panel': panel, 'frequency': band, 'material': material,
                                           'state': names[t], 'read_error_sqrt_W': float(np.max(abs(old - observed)))})
                    measured.append(case)
                if path.stem == 'shell_d110_chi4.5' and panel == 'raw':
                    strong_distance = float(np.linalg.norm(np.asarray(measured[0]) - np.asarray(measured[1])))
    return {'anchor_states': [names[i] for i in anchors], 'physical_launch_per_setting': 2, 'physical_models': len(checks),
            'max_anchor_wave_error_sqrt_W': max(k['read_error_sqrt_W'] for k in checks),
            'strong_witness_anchor_only_joint_difference_sqrt_W': strong_distance}


if __name__ == '__main__':
    with threadpool_limits(1):
        result = check()
    (HERE / 'anchored_attack_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
