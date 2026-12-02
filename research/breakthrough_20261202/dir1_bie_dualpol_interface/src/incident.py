"""Scattering port normalization and incident plane, line, and dipole fields."""
from dataclasses import dataclass

import numpy as np

from bie_kernels import dot, full_radial


@dataclass(frozen=True)
class Ports:
    """Plane directions or point coordinates, and finite or far receivers.

    TM tests the scattered scalar Ez. TE receives tangential scattered E by
    default. Explicit receiver directions are the in-plane electric antenna vectors.
    """

    incident_directions: np.ndarray
    receiver_points: np.ndarray
    pol: str
    source_kind: str = "plane"
    receiver_directions: np.ndarray | None = None
    source_gains: np.ndarray | None = None
    receiver_kind: str = "finite"
    source_directions: np.ndarray | None = None

    def __post_init__(self):
        if self.pol not in ("TM", "TE"):
            raise ValueError("Port polarization must be TM or TE")
        if self.source_kind not in ("plane", "point", "dipole"):
            raise ValueError("Source kind must be plane, point, or dipole")
        if self.receiver_kind not in ("finite", "far"):
            raise ValueError("Receiver kind must be finite or far")
        for name in ("incident_directions", "receiver_points", "receiver_directions",
                     "source_directions"):
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value, dtype=float)
                if value.ndim != 2 or value.shape[1] != 2 or not np.isfinite(value).all():
                    raise ValueError(f"{name} must be a two-coordinate array")
                object.__setattr__(self, name, value)
        if self.source_kind == "plane" and not np.allclose(
                np.linalg.norm(self.incident_directions, axis=1), 1, atol=1e-12):
            raise ValueError("Plane directions must have unit length")
        if self.source_kind == "dipole" and (
                self.source_directions is None
                or self.source_directions.shape != self.incident_directions.shape):
            raise ValueError("One direction per dipole is required")
        if self.receiver_directions is not None and (
                self.receiver_directions.shape != self.receiver_points.shape):
            raise ValueError("One antenna direction per receiver is required")
        if self.source_gains is not None:
            gains = np.asarray(self.source_gains, dtype=complex)
            if gains.shape != (len(self.incident_directions),) or not np.isfinite(gains).all():
                raise ValueError("One finite complex gain per source is required")
            object.__setattr__(self, "source_gains", gains)
        if self.receiver_kind == "far" and not np.allclose(
                np.linalg.norm(self.receiver_points, axis=1), 1, atol=1e-12):
            raise ValueError("Far receiver directions must have unit length")

    @property
    def source_count(self):
        return len(self.incident_directions)

    @property
    def receiver_count(self):
        return len(self.receiver_points)

    def electric_functional(self):
        """Direction dotted with grad(Hz), with the factor i/k applied separately."""
        if self.receiver_directions is not None:
            p = self.receiver_directions
            return np.column_stack((-p[:, 1], p[:, 0]))
        r = np.linalg.norm(self.receiver_points, axis=1)
        if (r == 0).any():
            raise ValueError("Provide the electric antenna direction at the origin")
        return -self.receiver_points / r[:, None]


def incident(ports, k, x, hessian=False):
    """Evaluate incident scalar field and Cartesian derivatives (target, source)."""
    source = ports.incident_directions
    hess = None
    if ports.source_kind == "plane":
        z = 1j * k * source
        val = np.exp(x @ z.T)
        grad = val[..., None] * z
        if hessian:
            hess = grad[..., None] * z[None, :, None, :]
    else:
        d = x[:, None, :] - source[None, :, :]
        radius = np.linalg.norm(d, axis=-1)
        if (radius == 0).any():
            raise ValueError("Incident line source coincides with evaluation point")
        radial, _ = full_radial(k, radius, hessian and ports.source_kind == "dipole")
        u0, u1, u2 = radial[:3]
        if ports.source_kind == "point":
            val = u0
            grad = u1[..., None] * d
            if hessian:
                hess = (u1[..., None, None] * np.eye(2)
                        + u2[..., None, None] * d[..., :, None] * d[..., None, :])
        else:
            p = ports.source_directions
            dp = dot(d, p)
            val = -u1 * dp
            grad = -u1[..., None] * p - (u2 * dp)[..., None] * d
            if hessian:
                u3 = radial[3]
                hess = (-u2[..., None, None] * (
                    d[..., :, None] * p[None, :, None, :]
                    + p[None, :, :, None] * d[..., None, :]
                    + dp[..., None, None] * np.eye(2))
                    - (u3 * dp)[..., None, None] * d[..., :, None] * d[..., None, :])
    if ports.source_gains is not None:
        val *= ports.source_gains
        grad *= ports.source_gains[:, None]
        if hessian:
            hess *= ports.source_gains[:, None, None]
    return val, grad, hess
