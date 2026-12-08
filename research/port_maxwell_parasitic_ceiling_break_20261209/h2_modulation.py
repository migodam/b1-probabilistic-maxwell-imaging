"""Score the part of the H2 target response caused by parasitic loading."""

import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from acquire import HERE, rms
from design import H2_FREQUENCY, HOLDOUT_SIGMA
from forward import build
from network import upper, z_to_s


def compute(kind, files):
    with np.load(files/f'sealed_{kind}.npz') as ref, np.load(files/f'predictions_{kind}.npz') as fits:
        active = ref['h2_active']
        mask = np.ix_(active, active)
        raw0, _ = z_to_s(ref['z_h2_empty'])
        contrast = upper(ref['h2_clean'] - ref['h2_empty'])
        static = upper(z_to_s(ref['z_h2_clean'])[0][:, mask[0], mask[1]] - raw0[mask])
        switch_only = contrast - static[:, None, :]
        centered = contrast - contrast.mean(axis=1, keepdims=True)
        model = build(kind, frequency=H2_FREQUENCY)
        z0, _ = model.forward(np.zeros(model.shape))
        offset = ref['z_h2_empty']-z0
        methods = {'native', 'virtual', 'full_vna', 'static'}
        masks = {'p2_k30', 'p4_k30', 'full_s65', 'full_s95', 'p2_static', 'p4_static'}
        labels = fits['condition'], fits['method'], fits['object_index']
        h2_prediction = fits['h2_pred']
        x_prediction = fits['x']
        for k, (condition, method, i) in enumerate(zip(*labels)):
            if condition not in masks or method not in methods:
                continue
            zs, _ = model.forward(x_prediction[k])
            s, _ = z_to_s(zs+offset)
            incremental = upper(h2_prediction[k] - ref['h2_empty'])
            pred_switch = incremental - upper(s[mask] - raw0[mask])
            pred_centered = incremental - incremental.mean(axis=0, keepdims=True)
            c_total = rms(contrast[i])
            c_switch = rms(switch_only[i])
            c_centered = rms(centered[i])
            yield dict(kind=kind, condition=condition, method=method, object_id=str(fits['objects'][i]),
                       total_relative_error=rms(incremental-contrast[i])/c_total,
                       switch_only_relative_error=rms(pred_switch-switch_only[i])/c_switch,
                       code_centered_relative_error=rms(pred_centered-centered[i])/c_centered,
                       switch_only_over_total_rms=c_switch/c_total,
                       code_centered_over_total_rms=c_centered/c_total,
                       switch_only_complex_rms=c_switch,
                       code_centered_complex_rms=c_centered,
                       held_complex_thermal_sigma=HOLDOUT_SIGMA*np.sqrt(2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE/'evidence')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        rows = [row for kind in ('te', '3d') for row in compute(kind, args.evidence)]
    with (args.evidence/'h2_modulation.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
