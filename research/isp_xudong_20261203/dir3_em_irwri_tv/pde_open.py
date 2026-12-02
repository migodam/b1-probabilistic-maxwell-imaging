"""Open-domain scalar TM using a conservative nine-point Mehrstellen stencil."""
from time import perf_counter, process_time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import hankel1, j1


def _incident_basis(points, source, k):
    axis = -source / np.linalg.norm(source)
    normal = np.array([-axis[1], axis[0]])
    delta = points - source
    distance = np.linalg.norm(delta, axis=1)
    angle = np.arctan2(delta @ normal, delta @ axis)
    return np.column_stack([
        .25j * hankel1(abs(m), k * distance) * np.exp(1j * m * angle)
        for m in range(-2, 3)
    ])


def _incident(data, points):
    centers, old = data["centers"], data["B"]
    directions, k = data["tx_geometry"], float(data["k0"])
    kind = str(data["tx_kind"])
    if kind == "plane_wave":
        phase = k * (centers @ directions.T)
        trial = [(np.exp(1j * sign * phase), sign) for sign in (-1, 1)]
        fits = []
        for ref, sign in trial:
            coefficient = np.sum(ref.conj() * old, axis=0) / np.sum(abs(ref) ** 2, axis=0)
            fits.append((np.linalg.norm(old - ref * coefficient), sign, coefficient))
        error, sign, coefficient = min(fits, key=lambda pair: pair[0])
        value = np.exp(1j * sign * k * (points @ directions.T)) * coefficient
    elif kind == "measured_cylindrical":
        cols = []
        errors = []
        for source, field in zip(directions, old.T, strict=True):
            basis = _incident_basis(centers, source, k)
            scale = np.linalg.norm(basis, axis=0)
            coefficient = np.linalg.lstsq(basis / scale, field, rcond=1e-13)[0] / scale
            cols.append(_incident_basis(points, source, k) @ coefficient)
            errors.append(np.linalg.norm(basis @ coefficient - field))
        value, error = np.asarray(cols).T, np.linalg.norm(errors)
    else:
        raise ValueError(f"Unknown observation incident basis {kind}")
    return value, float(error / np.linalg.norm(old))


def _weights(nodes, target, derivative=0):
    offsets = np.asarray(nodes) - target
    powers = np.arange(len(offsets))[:, None]
    rhs = np.zeros(len(offsets))
    rhs[derivative] = 1
    return np.linalg.solve(offsets[None, :] ** powers, rhs)


def _interp_1d(coordinate, order, side):
    start = int(np.floor(coordinate)) - order // 2 + 1
    ids = start + np.arange(order)
    if ids[0] < 0 or ids[-1] >= side:
        raise ValueError("Observation extrapolates beyond the PDE domain")
    return ids, _weights(ids, coordinate)


def _direct(x, receivers, order=6):
    dx = x[1] - x[0]
    side = len(x)
    ids, values = [], []
    for px, py in (receivers - x[0]) / dx:
        ix, wx = _interp_1d(px, order, side)
        iy, wy = _interp_1d(py, order, side)
        ids.extend((side * iy[:, None] + ix).ravel())
        values.extend(np.outer(wy, wx).ravel())
    return sparse.csr_matrix((values, (np.repeat(np.arange(len(receivers)), order**2), ids)),
                             shape=(len(receivers), side**2))


def _contour(x, ilo, ihi):
    """Field and normal flux maps at Gauss points on four line segments."""
    side = len(x)
    h = x[1] - x[0]
    uv, weights = leggauss(3)
    tang = (np.arange(ilo, ihi)[:, None] + .5 + .5 * uv).ravel()
    weight = np.tile(.5 * h * weights, ihi - ilo)
    tang_idx, tang_coef = map(np.asarray, zip(*(_interp_1d(q, 6, side) for q in tang)))
    normal_offsets = np.arange(-3, 4)
    normal_coef = _weights(normal_offsets, 0, derivative=1) / h
    col_trace, val_trace, col_flux, val_flux, points, normals = [], [], [], [], [], []
    for x_normal, index, orientation in ((True, ilo, -1), (True, ihi, 1),
                                           (False, ilo, -1), (False, ihi, 1)):
        nd_indices = index + normal_offsets
        tangent_xy = x[0] + h * tang
        constant = np.full(len(tang), x[index])
        zeros = np.zeros(len(tang))
        if x_normal:
            points.append(np.c_[constant, tangent_xy])
            normals.append(np.c_[zeros + orientation, zeros])
            tr = side * tang_idx + index
            fl = side * tang_idx[:, :, None] + nd_indices[None, None, :]
        else:
            points.append(np.c_[tangent_xy, constant])
            normals.append(np.c_[zeros, zeros + orientation])
            tr = side * index + tang_idx
            fl = side * nd_indices[None, None, :] + tang_idx[:, :, None]
        col_trace.extend(tr.ravel())
        col_flux.extend(fl.ravel())
        val_trace.extend(tang_coef.ravel())
        val_flux.extend((tang_coef[:, :, None] * orientation * normal_coef).ravel())
    nquad = 4 * len(tang)
    matrix_shape = (nquad, side**2)
    trace = sparse.csr_matrix((val_trace, (np.repeat(np.arange(nquad), 6), col_trace)), shape=matrix_shape)
    flux = sparse.csr_matrix((val_flux, (np.repeat(np.arange(nquad), 42), col_flux)), shape=matrix_shape)
    return np.vstack(points), np.vstack(normals), np.tile(weight, 4), trace, flux


def _circle(x, radius):
    h = x[1] - x[0]
    side = len(x)
    count = int(np.ceil(2 * np.pi * radius / h * 3))
    theta = 2 * np.pi * np.arange(count) / count
    normals = np.c_[np.cos(theta), np.sin(theta)]
    points = radius * normals
    weights = np.full(count, 2 * np.pi * radius / count)
    ids, trace, flux = [], [], []
    for point, (nx, ny) in zip(points, normals, strict=True):
        qx, qy = (point - x[0]) / h
        ix, wx = _interp_1d(qx, 6, side)
        iy, wy = _interp_1d(qy, 6, side)
        d_x, d_y = _weights(ix, qx, derivative=1) / h, _weights(iy, qy, derivative=1) / h
        ids.extend((side * iy[:, None] + ix).ravel())
        trace.extend(np.outer(wy, wx).ravel())
        flux.extend((nx * np.outer(wy, d_x) + ny * np.outer(d_y, wx)).ravel())
    rows = np.repeat(np.arange(count), 36)
    shape = (count, side**2)
    return (points, normals, weights, sparse.csr_matrix((trace, (rows, ids)), shape=shape),
            sparse.csr_matrix((flux, (rows, ids)), shape=shape))


def _huygens(receivers, k, surface):
    points, normals, weights, trace, flux = surface
    delta = points[None] - receivers[:, None]
    radius = np.linalg.norm(delta, axis=2)
    green = .25j * hankel1(0, k * radius)
    normal_green = -.25j * k * hankel1(1, k * radius) * np.sum(delta * normals, axis=2) / radius
    # Outgoing exterior field is the integral of w ∂nG - G ∂nw, with the
    # contour normal pointing away from the material.
    support = np.union1d(trace.indices, flux.indices)
    port = (trace[:, support].T @ (normal_green * weights).T
            - flux[:, support].T @ (green * weights).T).T
    pi, pj = np.nonzero(port)
    p = sparse.csr_matrix((port[pi, pj], (pi, support[pj])),
                          shape=(len(receivers), trace.shape[1]))
    return p, (points, normals, weights, trace, flux)


def _stencil(x, k, threshold, strength, order, dispersion_fit):
    h = x[1] - x[0]
    wall = np.max(np.abs(x)) + h
    thickness = wall - threshold

    def stretch(coordinate):
        depth = np.maximum(np.abs(coordinate) - threshold, 0.) / thickness
        sigma = -2 * np.log(strength) / thickness
        return 1 + 1j * sigma / k * depth**3

    face = 1 / stretch(x[0] + h * (np.arange(len(x) + 1) - .5))
    axial = sparse.diags((-face[1:-1], face[1:] + face[:-1], -face[1:-1]),
                        (-1, 0, 1), format="csc")
    stretch_nodes = sparse.diags(stretch(x), format="csc")
    axial_sum = sparse.kron(stretch_nodes, axial, format="csc") + sparse.kron(axial, stretch_nodes, format="csc")
    diffusion = axial_sum
    stretch_mass = sparse.kron(stretch_nodes, stretch_nodes, format="csc")
    q = sparse.eye(len(x)**2, dtype=np.complex128, format="csc")
    shift = (k * h)**2
    mix = 1/6
    if dispersion_fit:
        # Solve the vacuum stencil symbol at the exact axial and diagonal
        # physical wave vectors. Coefficients depend only on kh.
        axis = 4 * np.sin(k * h / 2)**2
        diag = 4 * np.sin(k * h / (2*np.sqrt(2)))**2
        shift = axis / (1 - axis/12)
        mix = (2*diag - shift*(1-diag/6)) / diag**2
    if order == 9:
        # Mixed term yields the nine-point Laplacian in the physical domain.
        diffusion = axial_sum - sparse.kron(axial, axial, format="csc") * mix
        stretch_mass -= axial_sum / 12
        vacuum = sparse.diags((-np.ones(len(x)-1), 2*np.ones(len(x)), -np.ones(len(x)-1)),
                              (-1, 0, 1), format="csc")
        q -= sparse.kronsum(vacuum, vacuum, format="csc") / 12
    return diffusion - shift * stretch_mass, (k * h)**2 * q


def _receipt(w0, c0):
    return dict(wall_s=perf_counter() - w0, cpu_s=process_time() - c0)


class OpenHelmholtz:
    """Native material pixels, independently refinable open-domain PDE grid.

    The unknown w is the scattered field. The physical box uses
    A(m) w = mass @ (grid_material(m)[:,None] * incident), where A(m) is
    A0 - mass @ diag(grid_material(m)). The incident data are needed only
    on model nodes and set to zero outside. P maps w to the receiver fields.
    """
    def __init__(self, data, *, mode="huygens", refinement=1, pml_wavelengths=.8,
                 contour_buffer_wavelengths=.18, pml_target=1e-6,
                 order=9, max_nodes=140_000, material_rule="square", kernel_scale=1.,
                 source_calibration=None, dispersion_fit=False):
        w0, c0 = perf_counter(), process_time()
        self.k = float(data["k0"])
        self.native_shape = tuple(data["shape"])
        if len(set(self.native_shape)) != 1:
            raise ValueError("Expected frozen square material grid")
        self.mode = mode
        self.z = 1 + 1j * float(data.get("loss", 0.))
        self.mask = data["mask"]
        self.refinement = refinement
        self.material_rule = material_rule
        native = self.native_shape[0]
        centers = data["centers"]
        nominal_dx = (centers[-1, 0] - centers[0, 0]) / (native - 1)
        width = native * nominal_dx
        self.h = nominal_dx / refinement
        self.wave = 2 * np.pi / self.k
        receivers = data["rx_geometry"]
        contour_half = width / 2 + max(contour_buffer_wavelengths * self.wave, 4 * self.h)
        circle = None
        if np.any(np.max(np.abs(receivers), axis=1) <= contour_half + self.h):
            inner, outer = width / np.sqrt(2), np.min(np.linalg.norm(receivers, axis=1))
            if outer > inner:
                circle = .5 * (inner + outer)
                contour_half = circle
            elif mode == "huygens":
                raise ValueError("No centered Huygens contour encloses the material grid")
        start_compact = contour_half + max(.16 * self.wave, 5 * self.h)
        if mode == "direct":
            start = max(width / 2, np.max(np.abs(receivers))) + max(.15 * self.wave, 5*self.h)
        elif mode == "huygens":
            start = start_compact
        else:
            raise ValueError("Unknown receiver mode")
        npde = 2 * int(np.ceil((start + pml_wavelengths * self.wave) / self.h))
        if npde**2 > max_nodes:
            raise MemoryError(f"{mode} requires {npde}²={npde**2:,} nodes at h={self.h:g}; limit {max_nodes:,}")
        self.x = (np.arange(npde) - (npde - 1) / 2) * self.h
        self.k_h = self.k * self.h
        self.size = npde**2
        self.shape = (npde, npde)

        ix = np.flatnonzero(abs(self.x) < width / 2 - 1e-9 * self.h)
        xx, yy = np.meshgrid(self.x[ix], self.x[ix])
        ii, jj = np.meshgrid(ix, ix)
        raw_points = np.c_[xx.ravel(), yy.ravel()]
        pde_ids = (npde * jj + ii).ravel()
        ix_native = np.floor((raw_points + width / 2) / nominal_dx).astype(int)
        native_ids = ix_native[:, 1] * native + ix_native[:, 0]
        if material_rule == "square":
            density = np.ones(len(pde_ids))
        elif material_rule == "disk_area":
            ka = self.k * float(data["radius"])
            density = np.full(len(pde_ids), 2 * j1(ka) / ka)
        else:
            raise ValueError(f"Unknown material rasterization {material_rule}")
        density *= kernel_scale
        self.sample = sparse.csr_matrix((density, (pde_ids, native_ids)),
                                        shape=(self.size, native**2))
        self.incident = np.zeros((self.size, data["B"].shape[1]), complex)
        self.incident[pde_ids], self.incident_fit = _incident(data, raw_points)
        if order not in (5, 9) or (dispersion_fit and order != 9):
            raise ValueError("Dispersion fitting requires a nine-point stencil")
        self.A0, self.mass = _stencil(self.x, self.k, start, pml_target, order, dispersion_fit)
        self.pml_start = start
        self.order = order
        self.contour_half = contour_half
        self.contour_circle = circle
        self.receivers = receivers
        if mode == "direct":
            self.P = _direct(self.x, receivers)
            self.surface = None
        else:
            self.P, self.surface = self.huygens_operator()
        self.calibration = None
        if source_calibration is not None:
            if source_calibration != "frozen_air" or refinement != 1 or order != 9:
                raise ValueError("Air calibration needs the native nine-point stencil")
            from pde_air_calibration import calibrate_frozen_air
            self.mass, self.calibration = calibrate_frozen_air(data, self)
        self.setup = _receipt(w0, c0)

    def huygens_operator(self):
        hi = np.searchsorted(self.x, self.contour_half)
        surface = (_contour(self.x, len(self.x)-hi-1, hi) if self.contour_circle is None
                   else _circle(self.x, self.contour_circle))
        return _huygens(self.receivers, self.k, surface)

    def grid_material(self, contrast):
        return self.z * (self.sample @ np.asarray(contrast).reshape(-1))

    def system(self, contrast):
        material = self.grid_material(contrast)
        return self.A0 - self.mass.multiply(material[None, :]).tocsc()

    def forward(self, contrast, *, pivot_threshold=1., permutation="MMD_AT_PLUS_A"):
        w0, c0 = perf_counter(), process_time()
        system = self.system(contrast)
        rhs = self.mass @ (self.grid_material(contrast)[:, None] * self.incident)
        assembly = _receipt(w0, c0)
        w0, c0 = perf_counter(), process_time()
        factor = splu(system, permc_spec=permutation, diag_pivot_thresh=pivot_threshold,
                      options={"SymmetricMode": pivot_threshold < 1.})
        numerical_factor = _receipt(w0, c0)
        w0, c0 = perf_counter(), process_time()
        scattered = factor.solve(rhs)
        solve = _receipt(w0, c0)
        w0, c0 = perf_counter(), process_time()
        ports = self.P @ scattered
        residual = np.linalg.norm(system @ scattered - rhs, axis=0) / np.maximum(np.linalg.norm(rhs, axis=0), 1e-30)
        return ports, scattered, dict(assembly=assembly, factor=numerical_factor,
                                     solve=solve, project_and_residual=_receipt(w0, c0),
                                     solver_residual=float(np.max(residual)),
                                     matrix_nnz=system.nnz, factor_nnz=factor.nnz,
                                     forward_rhs=rhs.shape[1])
