"""Rebuild five TM specimens from geometry and check the spectral and vacuum-tangent identities."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvals, eigvalsh, solve, svdvals
from scipy.spatial.distance import cdist
from scipy.special import hankel1, j0, j1
from threadpoolctl import threadpool_limits


CASES = ('closed_shell', 'open_cavity', 'strong_weak', 'austria_eps5', 'multibody_3p5l')


@dataclass
class Geometry:
    name: str
    contrast: np.ndarray
    active: np.ndarray
    green: np.ndarray
    green_to_grid: np.ndarray
    ports: np.ndarray
    beams: np.ndarray
    training_sources: np.ndarray
    scale: float
    weights: dict
    smallest_imaginary_eigenvalue: float


def geometry(path):
    with np.load(path, allow_pickle=False) as archive:
        n = int(archive['n'])
        h = float(archive['width']) / n
        k = float(archive['k'])
        contrast = archive['chi_true'].ravel()
        active = np.flatnonzero(contrast > 0.)
        angles = archive['source_angles']
        training_sources = archive['train_full_tx']
        receivers = archive['receivers_xy'][archive['train_full_rx']]
        scale = float(archive['incident_scale'])
        weights = {region: archive[f'{region}_fraction'].ravel() for region in ('strong', 'feature', 'cavity')}
    axis = (np.arange(n) + .5 - n / 2) * h
    xx, yy = np.meshgrid(axis, axis)
    centers = np.column_stack((xx.ravel(), yy.ravel()))
    distances = cdist(centers, centers[active])
    ka = k * h / np.sqrt(np.pi)
    disk = np.pi * ka * j1(ka) / 2
    cross = 1j * disk * hankel1(0, k * np.where(distances == 0., h, distances))
    cross[active, np.arange(len(active))] = .5j * np.pi * ka * hankel1(1, ka) - 1
    green = cross[active]
    hermitian_imaginary = (green - green.conj().T) / (2j)
    np.testing.assert_allclose(hermitian_imaginary, disk * j0(k * distances[active]), atol=1e-13)
    minimum = eigvalsh(hermitian_imaginary, subset_by_index=[0, 0], check_finite=False)[0]
    if minimum < -1e-12 * len(active):
        raise ArithmeticError(f'{path.stem}: negative radiative imaginary part {minimum:g}')
    beams = scale * np.exp(-1j * k * centers @ np.array([np.cos(angles), np.sin(angles)]))
    ports = 1j * disk * hankel1(0, k * cdist(receivers, centers[active]))
    return Geometry(path.stem, contrast[active], active, green, cross, ports, beams, training_sources,
                    scale, weights, float(minimum))


def spectra(case):
    x, G = case.contrast, case.green
    identity = np.eye(len(x))
    rho0 = max(abs(eigvals(x[:, None] * G, check_finite=False)))
    for gamma in (0., .15, .60):
        z = (1 + 1j * gamma) * x
        current = solve(identity - z[:, None] * G, z[:, None] * case.beams[case.active], check_finite=False)
        field = case.beams + case.green_to_grid @ current
        np.testing.assert_allclose(z[:, None] * field[case.active], current, rtol=2e-12, atol=1e-13)
        energy = np.mean(abs(field)**2, axis=1) / case.scale**2
        minimum_H = svdvals(np.diag(1 / z) - G, check_finite=False)[-1]
        bound = gamma / ((1 + gamma**2) * max(x))
        if minimum_H < bound - 1e-12:
            raise ArithmeticError(f'{case.name}: singular value below dissipation bound')
        for beta in (0., .5, 2., 8.):
            c = z / (1 + beta * z)
            K = c[:, None] * (G + beta * identity)
            eigenvalues = eigvals(K, check_finite=False)
            rho = max(abs(eigenvalues))
            distance = min(abs(1 - eigenvalues))
            minimum = svdvals(identity - K, check_finite=False)[-1]
            if beta == 0:
                np.testing.assert_allclose(rho / rho0, np.hypot(1, gamma), rtol=1e-10)
            np.testing.assert_allclose(identity - K, (identity - z[:, None] * G) / (1 + beta*z)[:, None],
                                       atol=1e-13)
            row = dict(case=case.name, active_dim=len(x), gamma=gamma, beta=beta, rho=rho,
                       distance_one=distance, sigma_min_I_minus_K=minimum, resolvent=1/minimum,
                       nonnormal_factor=distance/minimum, hermitian_imG_min=case.smallest_imaginary_eigenvalue,
                       sigma_min_H=minimum_H, H_bound=bound)
            for region, weight in case.weights.items():
                row[f'{region}_energy_vs_incident'] = weight @ energy / weight.sum() if weight.sum() else ''
            yield row


def phase_twin(case):
    x, G, S = case.contrast, case.green, case.ports
    drive = x[:, None] * case.beams[np.ix_(case.active, case.training_sources)]
    T = x[:, None] * G
    identity = np.eye(len(x))
    rows = []
    for gamma in (.15, .60):
        s = 1 + 1j * gamma
        for amplitude in (.0001, .0002, .002, .1, .5, 1.):
            t = amplitude
            J0 = solve(identity - t*T, t*drive, check_finite=False)
            F0 = S @ J0
            H = identity - t*s*T
            selective = S @ solve(H, t*s*drive, check_finite=False)
            twin = s * F0
            correction = s*(s-1) * S @ solve(H, t*T@J0, check_finite=False)
            residual = selective - twin
            defect = np.linalg.norm(residual - correction) / (np.linalg.norm(selective) + np.linalg.norm(twin))
            if defect > 6e-14:
                raise ArithmeticError(f'{case.name}: phase comparison identity error {defect:g}')
            size = np.linalg.norm(residual)
            rows.append(dict(gamma=gamma, t=t, absolute=size, relative_to_twin=size/np.linalg.norm(twin),
                             relative_to_original=size/np.linalg.norm(F0),
                             relative_to_selective=size/np.linalg.norm(selective), identity_relative_defect=defect))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path, help='study dataset directory with the private/ geometry inputs')
    parser.add_argument('output', type=Path, help='directory for spectra.csv and phase_twin.json')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spectral_rows, phase_rows = [], {}
    with threadpool_limits(limits=1):
        for name in CASES:
            case = geometry(args.stage / 'private' / f'{name}.npz')
            spectral_rows.extend(spectra(case))
            phase_rows[name] = phase_twin(case)
    with (args.output / 'spectra.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=spectral_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(spectral_rows)
    (args.output / 'phase_twin.json').write_text(json.dumps(phase_rows, indent=2, allow_nan=False) + '\n')
    print(f'{len(spectral_rows)} spectrum rows; {sum(map(len, phase_rows.values()))} finite-contrast checks')


if __name__ == '__main__':
    main()
