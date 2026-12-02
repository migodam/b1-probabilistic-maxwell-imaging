"""Air-only native stencil calibration, independent of target contrast and data."""
from time import perf_counter, process_time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import hankel1, j1


def native_source_condition(data):
    """Recognize the archived Richmond disk kernel by its frozen coefficients.

    Its analytic self and first two axial couplings distinguish it from the
    square-deconvolved kernel. This rule is a follow-up diagnostic chosen after
    the first point/known-material sweeps, and uses no specimen or target field.
    """
    k, r = float(data["k0"]), float(data["radius"])
    n = int(data["shape"][0])
    h = (data["centers"][-1,0] - data["centers"][0,0]) / (n-1)
    ka = k * r
    expected = np.r_[.5j*np.pi*ka*hankel1(1, ka)-1,
                     .5j*np.pi*ka*j1(ka)*hankel1(0, k*h*np.arange(1,3))]
    actual = np.asarray(data["kernel0"])[0,:3]
    relative = np.linalg.norm(actual-expected) / np.linalg.norm(expected)
    return ("local" if relative < 1e-8 else "self"), float(relative)


def calibrate_frozen_air(data, pde):
    """Apply the calibrated real stencil, charging its single air factor."""
    began, cpu = perf_counter(), process_time()
    condition, error = native_source_condition(data)
    mass, info = banded_mass(data, pde, radius=1, condition=condition)
    info.update(condition=condition, disk_kernel_relative=error,
                wall_s=perf_counter()-began, cpu_s=process_time()-cpu,
                scope="archived native air Green offsets and modeled unit-source port normalization")
    return mass, info


def banded_mass(data, pde, *, radius=1, condition="local"):
    """Fit real, reciprocal local forcing to outgoing frozen VIE air Green.

    The fixed fitting range is three cells beyond the source stencil. Only
    translational offsets of the material-free Green kernel enter this fit.
    Enforce original asymptotic on-shell mass on the axial wave vector,
    leaving two real near-field coefficients for the 9-point source stencil.
    """
    assert pde.refinement == 1
    size = len(pde.x)
    k_h = pde.k_h
    view = data["kernel0"]
    kernel = np.asarray(view)
    nhood_y, nhood_x = np.mgrid[-radius:radius+1, -radius:radius+1]
    stencil = np.asarray([(i, j) for i, j in zip(nhood_y.ravel(), nhood_x.ravel()) if i >= j >= 0])
    center = size // 2
    point = sparse.csr_matrix(([1.], ([center * size + center], [0])), shape=(size**2, 1)).toarray()
    factor = splu(pde.A0, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.01,
                  options={"SymmetricMode": True})
    g = factor.solve(point.astype(complex)).reshape((size, size))
    cut = radius + 3
    iy, ix = np.mgrid[-cut:cut+1, -cut:cut+1]
    target = kernel[iy, ix].reshape(-1)
    values, spectral = [], []
    for dy, dx in stencil:
        orbit = sorted({(a * sy, b * sx) for a, b in ((dy, dx), (dx, dy))
                        for sy in (-1, 1) for sx in (-1, 1)})
        values.append(sum(g[center+iy-a, center+ix-b] for a, b in orbit).reshape(-1))
        spectral.append(sum(np.cos(k_h * off_x) for _, off_x in orbit))
    values = np.stack(values, axis=1)
    spectral = np.asarray(spectral)
    # Match the VIE propagating coefficient from its port-to-cell law. The
    # factor g converts the raw A0 inverse amplitude to the physical Green.
    norm = float(np.real(g[center, center+cut] / (
        kernel[0, cut] / (k_h**2))))
    # The exact on-shell effective mass can be measured from the frozen
    # receiver-to-central-pixel field and P times the air point response.
    pixel = int(np.argmin(np.linalg.norm(data["centers"] - pde.h/2, axis=1)))
    port = np.asarray(pde.P @ g.ravel())
    s = data["S"][:, pixel]
    scale = float(np.real(np.vdot(port, s) / np.vdot(port, port)))
    free = values[:, 1:] - values[:, :1] * spectral[None, 1:]
    response = target - scale * values[:, 0]
    original_coefs = np.zeros(len(stencil))
    original_coefs[:2] = k_h**2 * np.array([2/3, 1/12])
    if condition == "far":
        mass_coefficients = original_coefs * (scale / (spectral @ original_coefs))
    elif condition == "self":
        ii = len(target) // 2
        self_column = free[ii, :1]
        coeff = float(np.real(np.vdot(self_column, response[ii])) / np.vdot(self_column, self_column).real)
        mass_coefficients = np.zeros(len(stencil))
        mass_coefficients[:2] = (scale - spectral[1] * coeff, coeff)
    elif condition == "local_free":
        mass_coefficients = np.linalg.lstsq(np.vstack((values.real, values.imag)),
                                           np.r_[target.real, target.imag], rcond=1e-12)[0]
    else:
        coef = np.linalg.lstsq(np.vstack((free.real, free.imag)),
                              np.r_[response.real, response.imag], rcond=1e-12)[0]
        mass_coefficients = np.r_[scale - spectral[1:] @ coef, coef]
    axis = np.arange(size**2).reshape((size, size))
    assembled = sparse.csc_matrix((size**2, size**2), dtype=complex)
    for (dy, dx), coeff in zip(stencil, mass_coefficients, strict=True):
        orbit = sorted({(a * sy, b * sx) for a, b in ((dy, dx), (dx, dy))
                        for sy in (-1, 1) for sx in (-1, 1)})
        for y, x in orbit:
            a = axis[max(0,y):min(size,size+y), max(0,x):min(size,size+x)].ravel()
            b = axis[max(0,-y):min(size,size-y), max(0,-x):min(size,size-x)].ravel()
            assembled += sparse.coo_matrix((np.full(len(a), coeff), (a,b)),
                                          shape=(size**2,size**2)).tocsc()
    original = (pde.mass @ point).reshape(size, size)
    original = factor.solve(original.ravel()).reshape(size, size)
    actual_calibrated = factor.solve((assembled @ point).ravel())
    rel = lambda a: float(np.linalg.norm(a - target) / np.linalg.norm(target))
    return assembled, dict(orbit=stencil.tolist(), coeff=mass_coefficients.tolist(),
                           propagating_original_amplitude_match=scale,
                           propagating_analytic_crosscheck=norm,
                           center_target=target[len(target)//2].item().real,
                           center_raw=original[center,center].item().real,
                           center_calibrated=(values@mass_coefficients)[len(target)//2].item().real,
                           raw_local=rel(original[center+iy,center+ix].ravel()),
                           calibrated_local=rel(values @ mass_coefficients),
                           air_ports_raw=float(np.linalg.norm((pde.P @ original.ravel())-s)/np.linalg.norm(s)),
                           air_ports_calibrated=float(np.linalg.norm((pde.P @ actual_calibrated)-s)/np.linalg.norm(s)),
                           reference_characteristic_max=float(np.max(np.abs(target))))
