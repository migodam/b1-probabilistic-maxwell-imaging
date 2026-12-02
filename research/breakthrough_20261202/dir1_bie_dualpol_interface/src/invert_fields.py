"""Finite-distance Born initialization and small-disk reciprocity."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import hankel1


def green(points, origins, k0, hessian=False):
    displacement = points[:, None, :] - origins[None, :, :]
    distance = np.maximum(np.linalg.norm(displacement, axis=2), 1e-13)
    direction = displacement / distance[..., None]
    value = .25j * hankel1(0, k0 * distance)
    slope = -.25j * k0 * hankel1(1, k0 * distance)
    gradient = slope[..., None] * direction
    if not hessian:
        return value, gradient
    radial = -k0*k0 * value - slope / distance
    outer = direction[..., :, None] * direction[..., None, :]
    matrix = (slope / distance)[..., None, None] * np.eye(2)
    matrix += (radial - slope / distance)[..., None, None] * outer
    return value, gradient, matrix


def free_fields(observation, pol, points):
    k0 = observation.k0
    gain = observation.gains[pol]
    if observation.source_kind == 'plane':
        source = observation.sources
        incident = np.exp(1j * k0 * (points @ source.T))
        gradient_incident = 1j * k0 * incident[..., None] * source[None, :, :]
    else:
        incident, gradient_incident = green(points, observation.sources, k0)
    incident = incident * gain
    gradient_incident = gradient_incident * gain[None, :, None]
    if pol == 'TM':
        reciprocal, gradient_reciprocal = green(points, observation.receivers, k0)
    else:
        _, gradient, hessian = green(points, observation.receivers, k0, hessian=True)
        radial = observation.receiver_directions
        reciprocal = 1j / k0 * np.einsum('pri,ri->pr', gradient, radial)
        gradient_reciprocal = 1j / k0 * np.einsum('prij,rj->pri', hessian, radial)
    return incident, gradient_incident, reciprocal, gradient_reciprocal


def atom_block(observation, pol, fields):
    incident, gradient_incident, reciprocal, gradient_reciprocal = fields
    if pol == 'TM':
        return observation.k0**2 * incident[:, :, None] * reciprocal[:, None, :]
    return np.einsum('psi,pri->psr', gradient_incident, gradient_reciprocal)


def steering(observation, pol, points):
    return atom_block(observation, pol, free_fields(observation, pol, points))


def grid(roi, wavelength, pitch=0.065, max_count=64):
    xmin, xmax, ymin, ymax = roi
    nx = int(np.clip(np.ceil((xmax - xmin) / (pitch * wavelength)), 23, max_count))
    ny = int(np.clip(np.ceil((ymax - ymin) / (pitch * wavelength)), 23, max_count))
    x, y = np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny)
    px, py = np.meshgrid(x, y)
    return (x, y), np.column_stack((px.ravel(), py.ravel()))


def birth_maps(observation, pols, polarization_metric):
    axes, points = grid(observation.roi, observation.wavelength, max_count=54)
    x, y = axes
    cell_area = (x[1] - x[0]) * (y[1] - y[0])
    target_epsilon = 4.0
    calibration = {'TM': 1.0, 'TE': 2.0 / (target_epsilon + 1)}
    shape = (len(y), len(x))
    blocks = {p: steering(observation, p, points).transpose(1, 2, 0) * calibration[p] * cell_area
              for p in pols}
    kernel = polarization_metric(blocks)
    measured = polarization_metric(observation.measured)
    transpose = np.ascontiguousarray(kernel.conj().T)
    projection = np.real(transpose @ measured)
    norms = np.sqrt(np.sum(np.abs(kernel)**2, axis=0))
    smoothing = (max(0.65, 0.048 * observation.wavelength / (y[1] - y[0])),
                 max(0.65, 0.048 * observation.wavelength / (x[1] - x[0])))
    matched = gaussian_filter((projection / np.maximum(norms, 1e-15)).reshape(shape), smoothing)
    del blocks

    # A projected Born fit complements the broad positive matched-field lobes.
    # It remains a proposal-only linear map and passes no candidate directly.
    vector = np.ones(len(points)) / np.sqrt(len(points))
    for _ in range(6):
        vector = np.real(transpose @ (kernel @ vector))
        vector /= max(1e-15, np.linalg.norm(vector))
    largest = float(np.linalg.norm(kernel @ vector)**2)
    regularization = 0.010 * largest
    step = 0.82 / max(largest + regularization, 1e-15)
    estimate = np.zeros(len(points))
    momentum = estimate.copy()
    for iteration in range(15):
        gradient = np.real(transpose @ (kernel @ momentum - measured)) + regularization * momentum
        updated = np.clip(momentum - step * gradient, 0.0, observation.epsilon_bounds[1] - 1.0)
        momentum = updated + (iteration / (iteration + 3.0)) * (updated - estimate)
        estimate = updated
    projected = gaussian_filter(estimate.reshape(shape), smoothing)
    return axes, (matched, projected)


def derivative_epsilon(observation, pol, host, target, fields):
    coefficient = target - host
    if pol == 'TE':
        host_a, target_a = 1.0 / host, 1.0 / target
        coefficient = -2.0 * host_a * (target_a - host_a) / (target_a + host_a)
    return atom_block(observation, pol, fields) * coefficient[:, None, None]
