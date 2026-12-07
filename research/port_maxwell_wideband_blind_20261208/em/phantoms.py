"""Offline-only continuous material generation. Blind solvers do not import this file."""

import numpy as np
from scipy.spatial.transform import Rotation

from blind_models import CENTER, LOSS_TANGENT


def make_object(index, cohort):
    random = np.random.default_rng((20261208031 if cohort == "dev" else 20261208211) + index)
    angle = random.uniform(0, 2 * np.pi)
    heading = np.array([np.cos(angle), np.sin(angle), 0.])
    offset = random.uniform(-.020, .020, size=3)
    offset[2] = random.uniform(.032, .055)
    midpoint = CENTER + offset
    centers = np.array([midpoint + .074 * heading, midpoint - .070 * heading])
    centers[0, 2] += .010
    centers[1, 2] -= .012
    radii = np.array([random.uniform([.067, .075, .070], [.083, .091, .088]),
                      random.uniform([.057, .064, .067], [.073, .081, .079])])
    rotations = Rotation.from_euler("zyx", random.uniform(-33, 33, size=(2, 3)), degrees=True).as_matrix()
    base = random.uniform([5.1, 3.3], [6.7, 5.2])
    eps = base[:, None, None] * np.eye(3)
    is_anisotropic = index % 3 != 0 or cohort == "dev"
    if is_anisotropic:
        direction = Rotation.from_euler("zyx", random.uniform(12, 61, size=3), degrees=True).as_matrix()
        eps[0] = direction @ np.diag([base[0] - 1.35, base[0] - .15, min(7., base[0] + .85)]) @ direction.T
    return {"centers": centers, "radii": radii, "rotations": rotations, "contrast": eps,
            "is_anisotropic": is_anisotropic}


def profile(points, data):
    result = np.zeros((len(points), 3, 3))
    remaining = np.ones(len(points))
    for center, radii, rotation, coefficient in zip(
        data["centers"], data["radii"], data["rotations"], data["contrast"]
    ):
        normalized = (points - center) @ rotation / radii
        radius_squared = np.sum(normalized**2, axis=1)
        # Degree seven smoothstep on squared ellipsoidal radius, C^3 at each shoulder.
        u = np.clip((1 - radius_squared) / .57, 0, 1)
        density = u**4 * (35 + u * (-84 + u * (70 - 20 * u)))
        result += (remaining * density)[:, None, None] * coefficient
        remaining *= 1 - density
    return result


def contrast(points, data, frequency):
    return (1 + 1j * LOSS_TANGENT / frequency) * profile(points, data)
