"""Independent disk-pulse and simultaneous material/circuit power-wave solve."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import hankel1, jv


REFERENCE_OHMS = 50.0


def grid_centers(side):
    axis = (2 * np.arange(side) + 1) / side - 1
    xx, yy = np.meshgrid(axis, axis)
    return np.stack((xx.ravel(), yy.ravel()), axis=1)


def point_green(wave_number, distance):
    return 0.25j * hankel1(0, wave_number * distance)


@dataclass(frozen=True)
class NativeModel:
    green: np.ndarray
    excitation: np.ndarray
    readout: np.ndarray
    empty_impedance: np.ndarray
    material: np.ndarray
    pulse: float
    ohmic: np.ndarray


def disk_model(chi, centers, side, frequency_mhz, positions, gains, series):
    """Rebuild the native analytic disk kernel at the model's active cells."""
    wave_number = 2 * np.pi * frequency_mhz / 300
    disk_kr = wave_number * 2 / (side * np.sqrt(np.pi))
    pulse = 2 * np.pi * disk_kr * jv(1, disk_kr)
    distances = cdist(centers, centers)
    np.fill_diagonal(distances, 1.)
    green = pulse * point_green(wave_number, distances)
    np.fill_diagonal(green, 0.5j * np.pi * disk_kr * hankel1(1, disk_kr) - 1)
    excitation = point_green(wave_number, cdist(centers, positions)) * gains[None, :]
    readout = pulse * excitation.T
    distances = cdist(positions, positions)
    np.fill_diagonal(distances, 1.)
    port_green = point_green(wave_number, distances)
    np.fill_diagonal(port_green, 0.25j)
    impedance = -1j * port_green * gains[:, None] * gains[None, :]
    impedance += np.diag(series)
    return NativeModel(green, excitation, readout, impedance, chi, pulse, series.real)


def simultaneous(model, gamma, incident):
    """Solve J and I together under a = incident + gamma @ b.

    gamma acts in the power-wave basis and may couple ports. incident has
    one column per drive. The reported V, a and b refer to the full interface.
    """
    resistance = REFERENCE_OHMS
    n_material, n_ports = model.excitation.shape
    eye_ports = np.eye(n_ports)
    minus = eye_ports - gamma
    plus = eye_ports + gamma
    system = np.block([
        [np.eye(n_material) - model.material[:, None] * model.green,
         -model.material[:, None] * model.excitation],
        [-1j * minus @ model.readout, minus @ model.empty_impedance + resistance * plus],
    ])
    rhs = np.vstack((np.zeros((n_material, incident.shape[1])), 2 * np.sqrt(resistance) * incident))
    solution = solve(system, rhs, assume_a='gen')
    current = solution[n_material:]
    material_current = solution[:n_material]
    voltage = model.empty_impedance @ current - 1j * model.readout @ material_current
    a = (voltage + resistance * current) / (2 * np.sqrt(resistance))
    b = (voltage - resistance * current) / (2 * np.sqrt(resistance))
    antenna_watts = (current.conj() * voltage).real.sum(axis=0)
    wave_watts = (abs(a)**2 - abs(b)**2).sum(axis=0)
    field = model.excitation @ current + model.green @ material_current
    material_absorption = model.pulse * (model.material.imag[:, None] * abs(field)**2).sum(axis=0)
    ohmic_loss = (model.ohmic[:, None] * abs(current)**2).sum(axis=0)
    port_radiation = model.empty_impedance.real - np.diag(model.ohmic)
    self_radiation = model.pulse * (material_current.conj() * (model.green.imag @ material_current)).sum(axis=0).real
    mutual_radiation = 2 * model.pulse * (material_current.conj() * (model.excitation.imag @ current)).sum(axis=0).real
    radiation = (current.conj() * (port_radiation @ current)).sum(axis=0).real + self_radiation + mutual_radiation
    scale = max(np.linalg.norm(rhs), 1e-300)
    return {
        'a': a, 'b': b, 'voltage': voltage, 'current': current, 'material': material_current,
        'antenna_watts': antenna_watts,
        'energy_max_abs_watts': np.max(abs(wave_watts - antenna_watts)),
        'energy_decomposition_max_abs_watts': np.max(abs(wave_watts - radiation - material_absorption - ohmic_loss)),
        'radiated_watts': radiation,
        'material_absorption_watts': material_absorption,
        'series_ohmic_watts': ohmic_loss,
        'feedback_max_abs': np.max(abs(a - incident - gamma @ b)),
        'joint_relative_residual': np.linalg.norm(system @ solution - rhs) / scale,
    }


def schur_voltage(model):
    """Port impedance found via current drive, without any wave transform."""
    state = solve(
        np.eye(len(model.material)) - model.material[:, None] * model.green,
        model.material[:, None] * model.excitation,
        assume_a='gen',
    )
    return model.empty_impedance - 1j * model.readout @ state


def impedance_from_waves(scattering):
    eye = np.eye(len(scattering))
    return REFERENCE_OHMS * solve((eye - scattering).T, (eye + scattering).T, assume_a='gen').T


def close_feedback(scattering, gamma, incident):
    eye = np.eye(len(scattering))
    return solve(eye - scattering @ gamma, scattering @ incident, assume_a='gen')


def offdiagonal(matrix):
    return matrix - np.diag(np.diag(matrix))


def reduced_impedance(impedance, observed, hidden, hidden_termination):
    """Eliminate passive, unobserved currents after physical termination."""
    block = impedance[np.ix_(hidden, hidden)] + hidden_termination
    left = impedance[np.ix_(observed, hidden)]
    right = impedance[np.ix_(hidden, observed)]
    self_energy = left @ solve(block, right, assume_a='gen')
    return impedance[np.ix_(observed, observed)] - self_energy, self_energy
