"""Homogeneous nonmagnetic cylinder in vacuum under unit plane-wave illumination.

Time convention exp(-i omega t). Distances are in vacuum-wavelength units.
The analytic solution uses the two scalar interface conditions independently
of the finite-volume and volume-integral meshes.
"""
import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp


def disk_ports(pol, k, rx_xy, theta, radius, eps_r, center=(0, 0), rx_pol=None,
               max_order=32):
    """Return scattered exterior Ez (TM) or in-plane E port projection (TE).

    Rows are physical receivers, columns are incident propagation angles.
    The incident scalar wave exp(i k d.x) is Ez for TM and impedance-normalized
    Hz for TE. A unit Hz wave has electric polarization (-sin theta, cos theta).
    rx_pol is an array of real two-component electric receive directions for TE.
    """
    pol = pol.upper()
    if pol not in ("TM", "TE"):
        raise ValueError("pol must be TM or TE")
    if k <= 0 or radius <= 0 or eps_r <= 0 or max_order < 0:
        raise ValueError("Expected positive k, radius, permittivity and nonnegative order")
    rx = np.asarray(rx_xy, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if rx.ndim != 2 or rx.shape[1] != 2 or theta.ndim != 1:
        raise ValueError("Expected receiver coordinates (n,2) and source angles (s,)")
    rel = rx - np.asarray(center, dtype=float)
    r = np.linalg.norm(rel, axis=1)
    if np.any(r <= radius):
        raise ValueError("All receivers must be in the exterior")
    radial = rel / r[:, None]
    tangent = np.column_stack((-radial[:, 1], radial[:, 0]))
    phi = np.arctan2(rel[:, 1], rel[:, 0])
    d = np.stack((np.cos(theta), np.sin(theta)))
    incident_phase_at_center = np.exp(1j * k * (np.asarray(center) @ d))
    if pol == "TE":
        if rx_pol is None:
            origin_r = np.linalg.norm(rx, axis=1)
            if np.any(origin_r == 0):
                raise ValueError("Specify receive polarization at the global origin")
            rx_pol = np.column_stack((-rx[:, 1], rx[:, 0])) / origin_r[:, None]
        rx_pol = np.asarray(rx_pol, dtype=float)
        if rx_pol.shape != rx.shape:
            raise ValueError("A vector receive direction is required at each TE port")
        radial_response = np.sum(rx_pol * radial, axis=1)
        tangent_response = np.sum(rx_pol * tangent, axis=1)
    rel_index = np.sqrt(eps_r)
    ka = k * radius
    # alpha*d_r(u_i) is continuous, with alpha=1 for Ez and 1/eps_r for Hz.
    flux_factor = rel_index if pol == "TM" else rel_index / eps_r
    out = np.zeros((len(r), len(theta)), dtype=complex)
    for m in range(-max_order, max_order + 1):
        v = jv(m, rel_index * ka)
        flux = flux_factor * jvp(m, rel_index * ka)
        numerator = flux * jv(m, ka) - v * jvp(m, ka)
        denominator = v * h1vp(m, ka) - flux * hankel1(m, ka)
        cm = numerator / denominator
        h = hankel1(m, k * r)
        response = h
        if pol == "TE":
            response = (-m * h / (k * r) * radial_response
                        - 1j * h1vp(m, k * r) * tangent_response)
        out += (cm * (1j ** m) * np.exp(1j * m * phi) * response)[:, None] * np.exp(-1j * m * theta)
    return out * incident_phase_at_center


def disk_interior(pol, k, xy, theta, radius, eps_r, center=(0, 0), max_order=32):
    """Return continuum total E and D/eps0 at points strictly inside the disk.

    Arrays have shape (point, component, source), with one z component for
    TM and x,y for TE. The derivative recurrence is regular at the origin.
    """
    pol = pol.upper()
    if pol not in ("TM", "TE") or min(k, radius, eps_r) <= 0:
        raise ValueError("Expected TM/TE and positive k, radius and permittivity")
    xy = np.asarray(xy, dtype=float)
    theta = np.asarray(theta, dtype=float)
    rel = xy - np.asarray(center, dtype=float)
    r = np.linalg.norm(rel, axis=1)
    if np.any(r >= radius):
        raise ValueError("All interior audit points must lie strictly inside the disk")
    phi = np.arctan2(rel[:, 1], rel[:, 0])
    d = np.stack((np.cos(theta), np.sin(theta)))
    incident_phase = np.exp(1j * k * (np.asarray(center) @ d))
    ni = np.sqrt(eps_r)
    ka = k * radius
    flux_factor = ni if pol == "TM" else ni / eps_r
    n_components = 1 if pol == "TM" else 2
    electric = np.zeros((len(r), n_components, len(theta)), dtype=complex)
    for m in range(-max_order, max_order + 1):
        denom = (jv(m, ni * ka) * h1vp(m, ka)
                 - flux_factor * jvp(m, ni * ka) * hankel1(m, ka))
        # The vacuum Wronskian makes this finite even at interior Bessel roots.
        b = (2j / (np.pi * ka)) / denom
        illumination = b * (1j ** m) * np.exp(-1j * m * theta) * incident_phase
        if pol == "TM":
            scalar = jv(m, k * ni * r) * np.exp(1j * m * phi)
            electric[:, 0] += scalar[:, None] * illumination
        else:
            lower = jv(m - 1, k * ni * r) * np.exp(1j * (m - 1) * phi)
            upper = jv(m + 1, k * ni * r) * np.exp(1j * (m + 1) * phi)
            electric[:, 0] += (-.5 / ni * (lower + upper))[:, None] * illumination
            electric[:, 1] += (-.5j / ni * (lower - upper))[:, None] * illumination
    return electric, eps_r * electric
