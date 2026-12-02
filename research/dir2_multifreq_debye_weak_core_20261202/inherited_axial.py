"""Complex-dielectric extension of the inherited order-4 axial stencil.

Adapted from `.artifacts/va_cie_tap_20261201/part2_large_scale_engine/
inherited/track_a/large_helmholtz.py::_components`. Maintains its axial
Neumann stencil and impedance face closure. The original auxiliary uniform
imaginary shift and disk cell factor are removed for the physical point-source
Helmholtz equation. The impedance is the actual complex bath wavenumber.
"""
import numpy as np
from scipy.sparse import diags, kronsum


def inherited_axial_operator(epsilon, spacing_m, k0, background_epsilon):
    """Assemble `-(L_axial + k0**2 epsilon + i k_b boundary/h)` in h² units."""
    ny, nx = epsilon.shape
    h = spacing_m

    def stencil(n):
        diagonal = -2*np.ones(n)
        diagonal[[0,-1]] = -1
        second = diags((np.ones(n-1), diagonal, np.ones(n-1)), (-1,0,1), format="csc")
        return second - (second@second)/12

    laplacian = kronsum(stencil(nx), stencil(ny), format="csc")
    impedance_faces = np.zeros(epsilon.shape)
    impedance_faces[[0,-1], :] += 1
    impedance_faces[:, [0,-1]] += 1
    kb = k0*np.sqrt(background_epsilon)
    diagonal = (k0*h)**2 * epsilon + 1j*kb*h*impedance_faces
    return -(laplacian+diags(diagonal.ravel(), format="csc")).tocsc()
