"""Geometry-only focal power, covariance and upper bounds on the Track B acquisition."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, solve

HERE = Path(__file__).resolve().parent


def evaluate(electrical, side, count):
    coord = electrical * ((np.arange(side) + .5) / side - .5)
    x, y = np.meshgrid(coord, coord)
    xy = np.column_stack((x.ravel(), y.ravel()))
    angles = 2 * np.pi * np.arange(count) / count
    directions = np.array([np.cos(angles), np.sin(angles)])
    incident = np.exp(2j * np.pi * (xy @ directions))
    total = incident.conj().T @ incident
    out = []
    for loc, center in [('centre', [0., 0.]), ('quarter_diagonal', [electrical / 4.] * 2)]:
        offset = xy - np.asarray(center)
        for shape, radius in [('square_side_2', 1.), ('disk_radius_.75', .75), ('disk_radius_1.5', 1.5)]:
            inside = ((np.max(abs(offset), axis=1) <= radius) if shape.startswith('square')
                      else np.linalg.norm(offset, axis=1) <= radius)
            local = incident[inside]
            local_gram = local.conj().T @ local
            outside = (total - local_gram) / np.sum(~inside)
            ridge = .01 * np.trace(outside).real / count
            penalized = outside + ridge * np.eye(count)

            def focus(point):
                steering = np.exp(2j * np.pi * (np.array(point) @ directions))
                w = solve(penalized, steering.conj(), assume_a='pos')
                return w / (steering @ w)

            steering = np.exp(2j * np.pi * (np.array(center) @ directions))
            w = focus(center)
            w4 = np.column_stack([focus(np.array(center) + [dx, dy])
                                  for dx in (-.25, .25) for dy in (-.25, .25)])
            q, _ = qr(w4, mode='economic')
            eigen = eigh(local_gram, total, eigvals_only=True)
            norm_ratio = np.linalg.norm(w) * np.sqrt(count)
            coefficients = np.linalg.eigvalsh(w4.conj().T @ w4)
            out.append(dict(roi_lambda=electrical, grid=side, tx=count, center=loc, shape=shape,
                            area_fraction=inside.mean(), clipped=any(abs(np.array(center))+radius>electrical/2),
                            maximum_energy_fraction=float(eigen[-1]),
                            point_constrained_energy_fraction=float(np.linalg.norm(local@w)**2/np.linalg.norm(incident@w)**2),
                            unit_peak_noise_sd_in_single_source_units=float(np.linalg.norm(w)),
                            unit_peak_noise_sd_ratio_vs_matched=norm_ratio,
                            ideal_point_signal_whitened_power_single=float(1/norm_ratio**2),
                            four_point_gram_condition=float(coefficients[-1]/coefficients[0]),
                            four_whitened_trace_energy_fraction=float(np.linalg.norm(local@q)**2/np.linalg.norm(incident@q)**2),
                            four_ideal_point_whitened_power_fraction=float(np.linalg.norm(steering@q)**2/count)))
    return out


if __name__ == '__main__':
    rows = [r for job in [(4,64,40),(6,96,56),(8,128,76)] for r in evaluate(*job)]
    result = dict(contract='Coordinates in free-space wavelengths, no target or measurements. Point gain 1, minimize mean outside energy with ridge .01 trace(Gram)/n_tx. Four aims (+/-.25,+/-.25) lambda; QR whitens equal independent source noise. Relative SNR for an ideal point only.', rows=rows)
    (HERE/'ASTRA_FOCUS_GEOMETRY.json').write_text(json.dumps(result, indent=2, default=lambda z: z.item())+'\n')
    for r in rows:
        print(r['roi_lambda'],r['center'],r['shape'],*[f"{r[k]:.3f}" for k in ('maximum_energy_fraction','point_constrained_energy_fraction','unit_peak_noise_sd_ratio_vs_matched','four_ideal_point_whitened_power_fraction')])
