"""Independent separated-variable reference for concentric dielectric cylinders.

No panel, quadrature, Green-derivative, or production BIE functions are used.
The two transmission conditions are solved directly for each cylindrical mode.
"""
import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp, yv, yvp


def _basis(kind, mode, k, radius, derivative):
    fun = {"J": (jv, jvp), "Y": (yv, yvp), "H": (hankel1, h1vp)}
    ans = fun[kind][int(derivative)](mode, k * radius)
    return k * ans if derivative else ans


def coefficients(pol, k0, radii, epsilon, modes):
    """Return scattering coefficients for incoming J_m of unit amplitude."""
    k = k0 * np.sqrt(np.asarray(epsilon, dtype=complex))
    flux = 1 / np.asarray(epsilon) if pol == "TE" else np.ones(len(epsilon))
    kinds = [("J",)] + [("J", "Y")] * (len(radii)-1) + [("H",)]
    counts = np.r_[0, np.cumsum([len(fun) for fun in kinds])]
    result = np.empty((len(modes), counts[-1]), dtype=complex)
    for i, mode in enumerate(modes):
        system = np.zeros((counts[-1], counts[-1]), dtype=complex)
        rhs = np.zeros(counts[-1], dtype=complex)
        for j, radius in enumerate(radii):
            for derivative in (False, True):
                row = 2*j + int(derivative)
                for region, sign in ((j, 1), (j+1, -1)):
                    scale = flux[region] if derivative else 1
                    for col, kind in enumerate(kinds[region], start=counts[region]):
                        system[row, col] = sign*scale*_basis(
                            kind, mode, k[region], radius, derivative)
                if j == len(radii)-1:
                    rhs[row] = (_basis("J", mode, k[-1], radius, derivative)
                                * (flux[-1] if derivative else 1))
        scaling = np.max(np.abs(system), axis=0)
        result[i] = np.linalg.solve(system/scaling, rhs) / scaling
    return result, kinds, counts


def _incident_modes(k, modes, center, sources, kind, gains):
    if kind == "plane":
        angles = np.arctan2(sources[:, 1], sources[:, 0])
        expansion = (1j**modes[:, None] * np.exp(-1j*modes[:, None]*angles)
                     * np.exp(1j*k*(sources @ center)))
    elif kind == "point":
        d = sources - center
        angle = np.arctan2(d[:, 1], d[:, 0])
        r = np.linalg.norm(d, axis=1)
        expansion = (0.25j * hankel1(modes[:, None], k*r)
                     * np.exp(-1j*modes[:, None]*angle))
    else:
        raise ValueError("Analytic modes support plane and point illumination")
    return expansion if gains is None else expansion*gains


def _cartesian_components(vector, radial, tangential):
    unit = vector/np.linalg.norm(vector, axis=1, keepdims=True)
    tangent = np.column_stack((-unit[:, 1], unit[:, 0]))
    return radial[..., None]*unit[:, None, :] + tangential[..., None]*tangent[:, None, :]


def layer_field(pol, k0, radii, epsilon, center, sources,
                points, source_kind="plane", gains=None, total=True, max_mode=36):
    """Reference Hz or Ez and gradient as arrays (evaluation point, source)."""
    center, points = np.asarray(center), np.asarray(points)
    modes = np.arange(-max_mode, max_mode+1)
    coeff, kinds, counts = coefficients(pol, k0, radii, epsilon, modes)
    wavenumber = k0*np.sqrt(np.asarray(epsilon))
    excitation = _incident_modes(wavenumber[-1], modes, center,
                                  np.asarray(sources), source_kind, gains)
    relative = points-center
    r = np.linalg.norm(relative, axis=-1)
    if np.any(r == 0):
        raise ValueError("Choose off-center audit points")
    angle = np.arctan2(relative[:, 1], relative[:, 0])
    ans = np.empty((len(r), len(sources)), dtype=complex)
    grad = np.empty((*ans.shape, 2), dtype=complex)
    region_id = np.searchsorted(radii, r)
    for region, basis in enumerate(kinds):
        keep = region_id == region
        if not np.any(keep):
            continue
        if region != len(radii) and not total:
            raise ValueError("Scattered-only reference applies in the exterior")
        k = wavenumber[region]
        kr = k*r[keep, None]
        phase = np.exp(1j*angle[keep, None]*modes)
        v = np.zeros_like(phase)
        v_r = np.zeros_like(phase)
        for i, kind in enumerate(basis, start=counts[region]):
            v += _basis(kind, modes, k, r[keep, None], False)*coeff[:, i]
            v_r += _basis(kind, modes, k, r[keep, None], True)*coeff[:, i]
        if total and region == len(radii) and source_kind == "plane":
            v += jv(modes, kr)
            v_r += k*jvp(modes, kr)
        ans[keep] = (v*phase) @ excitation
        radial = (v_r*phase) @ excitation
        tangential = ((1j*modes/r[keep, None])*v*phase) @ excitation
        grad[keep] = _cartesian_components(relative[keep], radial, tangential)
        if total and region == len(radii) and source_kind == "point":
            # Graf's incoming J expansion is only valid inside the source ring.
            d = points[keep, None, :] - sources
            rr = np.linalg.norm(d, axis=-1)
            gp = 0.25j*hankel1(0, k*rr)
            gradp = (-0.25j*k*hankel1(1, k*rr)/rr)[..., None]*d
            if gains is not None:
                gp *= gains
                gradp *= gains[:, None]
            ans[keep] += gp
            grad[keep] += gradp
    return ans, grad


def layer_ports(pol, k0, radii, epsilon, center, sources, receivers,
                receiver_vectors=None, source_kind="plane", gains=None,
                far=False, max_mode=36):
    """Analytic scattered finite or asymptotic response, indexed source/receiver."""
    receivers = np.asarray(receivers)
    if far:
        modes = np.arange(-max_mode, max_mode+1)
        c, _, _ = coefficients(pol, k0, radii, epsilon, modes)
        k = k0 * np.sqrt(epsilon[-1])
        incident_modes = _incident_modes(k, modes, center, sources, source_kind, gains)
        angle = np.arctan2(receivers[:, 1], receivers[:, 0])
        asymptotic = np.sqrt(2/(np.pi*k)) * np.exp(-1j*(np.pi*modes/2+np.pi/4))
        terms = np.exp(1j*angle[:, None]*modes) * (asymptotic*c[:, -1])
        data = np.exp(-1j*k*(receivers @ center))[:, None] * (terms @ incident_modes)
        if pol == "TE":
            if receiver_vectors is None:
                return (data / np.sqrt(epsilon[-1])).T
            e = np.column_stack((-receiver_vectors[:, 1], receiver_vectors[:, 0]))
            data *= (-np.sum(e * receivers, axis=1)/np.sqrt(epsilon[-1]))[:, None]
        return data.T
    data, gradient = layer_field(pol, k0, radii, epsilon, center, sources,
                                 receivers, source_kind, gains, total=False,
                                 max_mode=max_mode)
    if pol == "TM":
        return data.T
    if receiver_vectors is None:
        unit = receivers/np.linalg.norm(receivers, axis=1, keepdims=True)
        receiver_vectors = np.column_stack((-unit[:, 1], unit[:, 0]))
    return (1j/(k0*epsilon[-1]) * (
        receiver_vectors[:, 0, None]*gradient[:, :, 1]
        - receiver_vectors[:, 1, None]*gradient[:, :, 0])).T
