"""Independent cylindrical TE solution from H_z interface continuity."""
import numpy as np
from scipy.special import hankel1, h1vp, jv, jvp, yv, yvp


def cylinder_scattered(k, rx_xy, rx_pol, theta, radii, eps_layers, max_order=32):
    """Analytic outgoing scattered E projected at external receivers.

    H_z is impedance-normalized. Match H_z and eps_r^-1 d_r H_z,
    and obtain E=(i/k eps_r)(d_y H_z,-d_x H_z).
    """
    radii, eps_layers = np.asarray(radii), np.asarray(eps_layers)
    radius = np.linalg.norm(rx_xy, axis=1)
    if len(radii) != len(eps_layers) or np.any(radius <= radii[-1]):
        raise ValueError("Expected one permittivity per layer and exterior receivers")
    phi = np.arctan2(rx_xy[:, 1], rx_xy[:, 0])
    radial = np.stack((np.cos(phi), np.sin(phi)), axis=1)
    tangent = np.stack((-np.sin(phi), np.cos(phi)), axis=1)
    radial_projection = np.einsum("mp,mp->m", rx_pol, radial)
    tangent_projection = np.einsum("mp,mp->m", rx_pol, tangent)
    radial_wave_numbers = k * np.sqrt(eps_layers)
    output = np.zeros((len(rx_xy), len(theta)), dtype=np.complex128)
    for m in range(-max_order, max_order + 1):
        size = 2 * len(radii)
        matrix = np.zeros((size, size), dtype=np.complex128)
        rhs = np.zeros(size, dtype=np.complex128)
        for layer, r in enumerate(radii):
            km = radial_wave_numbers[layer]
            eps = eps_layers[layer]
            if layer == 0:
                matrix[:2, 0] = (jv(m, km * r), km / eps * jvp(m, km * r))
            else:
                matrix[2 * layer:2 * layer + 2, 2 * layer - 1:2 * layer + 1] = [
                    [jv(m, km * r), yv(m, km * r)],
                    [km / eps * jvp(m, km * r), km / eps * yvp(m, km * r)],
                ]
            if layer < len(radii) - 1:
                next_k = radial_wave_numbers[layer + 1]
                next_eps = eps_layers[layer + 1]
                matrix[2 * layer:2 * layer + 2, 2 * layer + 1:2 * layer + 3] = [
                    [-jv(m, next_k * r), -yv(m, next_k * r)],
                    [-next_k / next_eps * jvp(m, next_k * r), -next_k / next_eps * yvp(m, next_k * r)],
                ]
            else:
                matrix[-2:, -1] = (-hankel1(m, k * r), -k * h1vp(m, k * r))
                rhs[-2:] = (jv(m, k * r), k * jvp(m, k * r))
        scatter_coefficient = np.linalg.solve(matrix, rhs)[-1]
        receiver = (
            -m / (k * radius) * radial_projection * hankel1(m, k * radius)
            - 1j * tangent_projection * h1vp(m, k * radius)
        ) * np.exp(1j * m * phi)
        output += scatter_coefficient * (1j**m) * receiver[:, None] * np.exp(-1j * m * theta)
    return output
