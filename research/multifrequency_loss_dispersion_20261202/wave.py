"""Two-dimensional scalar TM scattering in a homogeneous background.

Lengths are in meters, frequencies in GHz, and angles in radians. With
exp(-i omega t), positive Im(q) describes material loss, where q = eps_r - 1.
An optional positive alpha changes the scattering wavenumber to k0 + i alpha
while keeping the prescribed incident plane waves at the real wavenumber k0.
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu


C0 = 299_792_458.0


def _selection(size, indices):
    if indices is None:
        return np.arange(size)
    indices = np.asarray(indices)
    if indices.size == 0:
        return np.empty(0, dtype=int)
    return np.atleast_1d(np.arange(size)[indices])


def _angles(angles, default):
    result = np.asarray(default if angles is None else angles, dtype=float)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError("Angles must be a finite one-dimensional array")
    return result


@dataclass
class RestrictedWave:
    """Background Green operators on a material support and selected ports."""

    G: np.ndarray
    S: np.ndarray
    U: np.ndarray

    def predict(self, q_support, return_fields=False):
        """Return receiver data and optionally the total field on the support."""
        q_support = np.asarray(q_support, dtype=complex).reshape(-1)
        if q_support.size != self.G.shape[0]:
            raise ValueError("Contrast size does not match the material support")
        total = linalg.solve(
            np.eye(q_support.size) - self.G * q_support[None, :], self.U
        )
        data = self.S @ (q_support[:, None] * total)
        return (data, total) if return_fields else data


class Wave:
    """Conservative axial FDFD with a symmetric stretched-coordinate PML.

    Node arrays use x fastest. The stencil's ghost nodes outside the grid
    carry zero Dirichlet values, in the absorbing layer. PML coordinate stretching
    is discretized on flux faces and permittivity on nodes. The sampled data
    are the scattered field, with no background term added. The fourth-order
    option extrapolates the conservative axial operators at strides h and 2h.
    """

    def __init__(
        self,
        f_ghz,
        step=0.0075,
        half=0.42,
        pml_start=0.295,
        radius=0.255,
        source_angles=None,
        receiver_angles=None,
        alpha=0.0,
        order=4,
    ):
        self.f_ghz = float(f_ghz)
        self.step = float(step)
        self.alpha = float(alpha)
        half = float(half)
        pml_start = float(pml_start)
        radius = float(radius)
        if order not in (2, 4):
            raise ValueError("The axial stencil order must be 2 or 4")
        self.order = order
        if not np.isfinite([self.f_ghz, self.step, self.alpha, half, pml_start, radius]).all():
            raise ValueError("Wave parameters must be finite")
        if self.f_ghz <= 0 or self.step <= 0 or self.alpha < 0:
            raise ValueError("Frequency and step must be positive and alpha nonnegative")
        if not 0 < radius < pml_start < half:
            raise ValueError("Require 0 < receiver radius < PML start < half width")

        self.k0 = 2 * np.pi * self.f_ghz * 1e9 / C0
        self.k = self.k0 + 1j * self.alpha
        side = int(np.ceil(half / self.step - 1e-12))
        self.x = self.step * np.arange(-side, side + 1)
        self.y = self.x.copy()
        self.nx = self.x.size
        self.ny = self.y.size
        x_mesh, y_mesh = np.meshgrid(self.x, self.y)
        self.xy = np.column_stack((x_mesh.ravel(), y_mesh.ravel()))
        self.n = self.xy.shape[0]

        self.source_angles = _angles(source_angles, 2 * np.pi * np.arange(12) / 12)
        self.receiver_angles = _angles(
            receiver_angles, 2 * np.pi * (np.arange(24) + 0.5) / 24
        )
        source_directions = np.column_stack(
            (np.cos(self.source_angles), np.sin(self.source_angles))
        )
        self.incident = np.exp(1j * self.k0 * (self.xy @ source_directions.T))
        self.receiver_xy = radius * np.column_stack(
            (np.cos(self.receiver_angles), np.sin(self.receiver_angles))
        )
        self.receivers = self._bilinear_receivers()

        # For stretch s = 1 + i sigma / k, the added outgoing attenuation is
        # exp(-integral sigma). Set its normal-incidence round-trip amplitude
        # target at the outer Dirichlet wall using a cubic ramp.
        thickness = self.x[-1] + self.step - pml_start
        strength = -2 * np.log(1e-7) / thickness

        def stretch(coordinates):
            depth = np.maximum(np.abs(coordinates) - pml_start, 0.0) / thickness
            return 1 + 1j * strength * depth**3 / self.k

        nodes = stretch(self.x)
        def axial_diffusion(stride):
            delta = stride * self.step
            faces = self.x[0] + self.step * (np.arange(self.nx + stride) - stride / 2)
            flux = 1 / (delta**2 * stretch(faces))
            off_diagonal = -flux[stride:-stride]
            return sparse.diags(
                (off_diagonal, flux[:-stride] + flux[stride:], off_diagonal),
                (-stride, 0, stride),
            )

        diffusion = axial_diffusion(1)
        if self.order == 4:
            diffusion = (4 * diffusion - axial_diffusion(2)) / 3
        stretch_diagonal = sparse.diags(nodes)
        self.mass = np.outer(nodes, nodes).ravel()
        self._mass_k2 = self.k**2 * self.mass
        self._background = (
            sparse.kron(stretch_diagonal, diffusion)
            + sparse.kron(diffusion, stretch_diagonal)
            - sparse.diags(self._mass_k2)
        ).tocsc()
        self._background_lu = None

    def _bilinear_receivers(self):
        coords = (self.receiver_xy - self.x[0]) / self.step
        lower = np.floor(coords).astype(int)
        dx, dy = (coords - lower).T
        ix, iy = lower.T
        base = iy * self.nx + ix
        cols = base[:, None] + np.array([0, 1, self.nx, self.nx + 1])
        weights = np.column_stack(
            ((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy)
        )
        rows = np.repeat(np.arange(coords.shape[0]), 4)
        return sparse.csr_matrix(
            (weights.ravel(), (rows, cols.ravel())), shape=(coords.shape[0], self.n)
        )

    def _get_background_factor(self):
        if self._background_lu is None:
            self._background_lu = splu(self._background)
        return self._background_lu

    def solve(self, q, *, source_indices=None, receiver_indices=None, derivative_indices=None):
        """Return (scattered data, total node fields, exact complex tangent).

        Tangent axes are (receiver, source, contrast node). Its derivation uses
        the ordinary transpose: dD/dq_j = (R A(q)^-1)_j k^2 mass_j E_total,j.
        """
        q = np.asarray(q, dtype=complex).reshape(-1)
        if q.size != self.n:
            raise ValueError("Contrast size does not match the wave grid")
        src = _selection(self.incident.shape[1], source_indices)
        rec = _selection(self.receivers.shape[0], receiver_indices)
        incident = self.incident[:, src]
        receivers = self.receivers[rec]
        perturbation = self._mass_k2 * q
        if np.any(perturbation):
            factor = splu(self._background - sparse.diags(perturbation, format="csc"))
            scattered = factor.solve(perturbation[:, None] * incident)
        else:
            factor = None
            scattered = np.zeros_like(incident)
        data = receivers @ scattered
        total = incident + scattered

        tangent = None
        if derivative_indices is not None:
            ids = _selection(self.n, derivative_indices)
            if factor is None:
                factor = self._get_background_factor()
            adjoint = factor.solve(receivers.toarray().T.astype(complex), trans="T")[ids]
            tangent = np.einsum("jr,js,j->rsj", adjoint, total[ids], self._mass_k2[ids])
        return data, total, tangent

    def restricted(self, ids, *, source_indices=None, receiver_indices=None):
        """Build the exact Schur reduction for a unique support outside the PML."""
        ids = _selection(self.n, ids)
        if np.unique(ids).size != ids.size:
            raise ValueError("The material support must contain unique nodes")
        if np.any(self.mass[ids] != 1):
            raise ValueError("The restricted material support must lie outside the PML")
        src = _selection(self.incident.shape[1], source_indices)
        rec = _selection(self.receivers.shape[0], receiver_indices)
        if not ids.size:
            return RestrictedWave(
                np.zeros((0, 0), dtype=complex),
                np.zeros((rec.size, 0), dtype=complex),
                self.incident[np.ix_(ids, src)],
            )
        factor = self._get_background_factor()
        green = np.empty((ids.size, ids.size), dtype=complex)
        for start in range(0, ids.size, 32):
            stop = min(start + 32, ids.size)
            columns = np.arange(stop - start)
            rhs = np.zeros((self.n, stop - start), dtype=complex, order="F")
            rhs[ids[start:stop], columns] = self.k**2
            green[:, start:stop] = factor.solve(rhs)[ids]
        radiation = self.k**2 * factor.solve(
            self.receivers[rec].toarray().T.astype(complex), trans="T"
        )[ids].T
        return RestrictedWave(green, radiation, self.incident[np.ix_(ids, src)])


def cylinder_audit(
    steps=(0.0075, 0.005, 0.00375), frequencies=(0.5, 1.5, 3.0),
    *, order=4, contrast=2 + 0.35j,
):
    """Compare FDFD ports to a separated-variable continuum cylinder solution.

    The centered cylinder has radius 0.075 m and q given by contrast.
    A 12 x 12 subcell quadrature sets the FDFD nodal volume
    fractions at the interface. Results are relative complex Frobenius errors
    over 24 receivers and four incident directions. The first step is also
    replayed with the outer PML wall moved from 0.42 m to 0.51 m.
    """
    from scipy.special import h1vp, hankel1, jv, jvp

    def predict(frequency, step, half):
        wave = Wave(frequency, step=step, half=half, order=order)
        k = wave.k0
        z = k * cylinder_radius
        z_inside = refractive_index * z
        # Match field and radial derivative at the interface. The i**n
        # coefficients are from the plane-wave Jacobi-Anger expansion.
        interior = jv(modes, z_inside)
        interior_prime = refractive_index * jvp(modes, z_inside)
        coefficient = (
            jv(modes, z) * interior_prime - jvp(modes, z) * interior
        ) / (h1vp(modes, z) * interior - hankel1(modes, z) * interior_prime)
        offset = wave.receiver_angles[:, None] - wave.source_angles[sources]
        receiver_radius = np.linalg.norm(wave.receiver_xy, axis=1)
        radial = hankel1(modes[None, :], k * receiver_radius[:, None])
        reference = np.einsum(
            "rsn,rn,n->rs", np.exp(1j * offset[..., None] * modes),
            radial, (1j**modes) * coefficient,
        )
        volume_fraction = np.zeros(wave.n)
        for dx in quadrature:
            for dy in quadrature:
                x, y = wave.xy.T + step * np.array([[dx], [dy]])
                volume_fraction += x**2 + y**2 <= cylinder_radius**2
        q = contrast * volume_fraction / quadrature.size**2
        computed = wave.solve(q, source_indices=sources)[0]
        relative_error = np.linalg.norm(computed - reference) / np.linalg.norm(reference)
        return computed, float(relative_error)

    cylinder_radius = 0.075
    refractive_index = np.sqrt(1 + contrast)
    modes = np.arange(-28, 29)
    sources = [0, 1, 4, 7]
    quadrature = (np.arange(12) + 0.5) / 12 - 0.5
    results = []
    for frequency in frequencies:
        base, error = predict(frequency, steps[0], 0.42)
        moved_wall, moved_error = predict(frequency, steps[0], 0.51)
        results.append(
            {
                "frequency_ghz": frequency,
                "continuum_error": [{"step_m": steps[0], "relative_error": error}]
                + [
                    {"step_m": step, "relative_error": predict(frequency, step, 0.42)[1]}
                    for step in steps[1:]
                ],
                "moved_wall_base_step_continuum_error": moved_error,
                "moved_wall_base_step_relative_change": float(
                    np.linalg.norm(moved_wall - base) / np.linalg.norm(base)
                ),
            }
        )
    return results


def algebra_audit(step=0.0075, order=4, alpha=0.0):
    """Check direct/reduced equivalence and a complex directional tangent."""
    from time import perf_counter, process_time

    wave = Wave(3.0, step=step, order=order, alpha=alpha)
    ids = np.flatnonzero(np.linalg.norm(wave.xy, axis=1) < 0.035)
    derivative_ids = ids[::10]
    contrast = np.zeros(wave.n, dtype=complex)
    contrast[ids] = 4 + 0.6j

    start_wall, start_cpu = perf_counter(), process_time()
    data, fields, kernel = wave.solve(contrast, derivative_indices=derivative_ids)
    direct_wall, direct_cpu = perf_counter() - start_wall, process_time() - start_cpu

    start_wall, start_cpu = perf_counter(), process_time()
    reduced = wave.restricted(ids)
    reduced_data, reduced_fields = reduced.predict(contrast[ids], return_fields=True)
    reduced_wall, reduced_cpu = perf_counter() - start_wall, process_time() - start_cpu

    rng = np.random.default_rng(321)
    direction = rng.normal(size=derivative_ids.size) + 0.2j
    perturbation = np.zeros(wave.n, dtype=complex)
    perturbation[derivative_ids] = 1e-4 * direction
    perturbed_plus = wave.solve(contrast + perturbation)[0]
    perturbed_minus = wave.solve(contrast - perturbation)[0]
    finite_difference = (perturbed_plus - perturbed_minus) / (2e-4)
    return {
        "frequency_ghz": 3.0,
        "order": order,
        "step_m": step,
        "alpha_per_m": alpha,
        "support_nodes": int(ids.size),
        "source_count": int(data.shape[1]),
        "receiver_count": int(data.shape[0]),
        "direct_wall_s": direct_wall,
        "direct_cpu_s": direct_cpu,
        "restricted_setup_and_predict_wall_s": reduced_wall,
        "restricted_setup_and_predict_cpu_s": reduced_cpu,
        "restricted_scattered_ports_max_abs_error": float(np.max(np.abs(data - reduced_data))),
        "restricted_total_support_max_abs_error": float(np.max(np.abs(fields[ids] - reduced_fields))),
        "background_green_max_abs_asymmetry": float(np.max(np.abs(reduced.G - reduced.G.T))),
        "tangent_relative_error": float(
            np.linalg.norm(kernel @ direction - finite_difference)
            / np.linalg.norm(finite_difference)
        ),
    }


def factorization_audit(repetitions=2):
    """Time SuperLU permutations and compare solutions at default pivoting."""
    from time import perf_counter, process_time

    permutations = ("COLAMD", "MMD_AT_PLUS_A", "MMD_ATA", "NATURAL")
    results = []
    for frequency in (0.5, 1.2, 3.0):
        wave = Wave(frequency)
        radii = np.linalg.norm(wave.xy, axis=1)
        ids = np.flatnonzero((0.055 <= radii) & (radii <= 0.1))
        perturbation = np.zeros(wave.n, dtype=complex)
        perturbation[ids] = wave.k**2 * (6.25 + 0.6j)
        matrix = wave._background - sparse.diags(perturbation, format="csc")
        source_rhs = perturbation[:, None] * wave.incident
        receiver_rhs = wave.receivers.toarray().T.astype(complex)
        reference = None
        for repeat in range(repetitions):
            for index in range(len(permutations)):
                permutation = permutations[(index + repeat) % len(permutations)]
                start_wall, start_cpu = perf_counter(), process_time()
                factor = splu(matrix, permc_spec=permutation)
                factor_wall = perf_counter() - start_wall
                factor_cpu = process_time() - start_cpu
                scattered = factor.solve(source_rhs)
                adjoint = factor.solve(receiver_rhs, trans="T")
                full_wall = perf_counter() - start_wall
                full_cpu = process_time() - start_cpu

                data = wave.receivers @ scattered
                total = wave.incident[ids] + scattered[ids]
                tangent = wave.k**2 * np.einsum("jr,js->rsj", adjoint[ids], total)
                if reference is None:
                    reference = data, tangent
                results.append(
                    {
                        "frequency_ghz": frequency,
                        "repeat": repeat,
                        "permutation": permutation,
                        "nnz_lu": factor.nnz,
                        "factor_wall_s": factor_wall,
                        "factor_cpu_s": factor_cpu,
                        "factor_and_solve_wall_s": full_wall,
                        "factor_and_solve_cpu_s": full_cpu,
                        "source_rhs_relative_l2_residual": float(
                            np.linalg.norm(matrix @ scattered - source_rhs)
                            / np.linalg.norm(source_rhs)
                        ),
                        "receiver_rhs_relative_l2_residual": float(
                            np.linalg.norm(matrix.T @ adjoint - receiver_rhs)
                            / np.linalg.norm(receiver_rhs)
                        ),
                        "port_relative_l2_difference_from_colamd": float(
                            np.linalg.norm(data - reference[0]) / np.linalg.norm(reference[0])
                        ),
                        "tangent_relative_l2_difference_from_colamd": float(
                            np.linalg.norm(tangent - reference[1]) / np.linalg.norm(reference[1])
                        ),
                    }
                )
                del factor
    return {
        "step_m": 0.0075,
        "order": 4,
        "contrast_real": 6.25,
        "contrast_imag": 0.6,
        "annulus_radii_m": [0.055, 0.1],
        "source_count": 12,
        "receiver_count": 24,
        "measurements": results,
    }


if __name__ == "__main__":
    import argparse
    import json
    import os
    import platform

    import scipy

    parser = argparse.ArgumentParser(description="Audit the scalar TM forward operator")
    parser.add_argument("--permutations", action="store_true", help="Benchmark sparse LU permutations")
    args = parser.parse_args()
    audit = {
        "runtime": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "thread_environment": {
                name: os.environ.get(name)
                for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
            },
        }
    }
    if args.permutations:
        audit["factorization"] = factorization_audit()
    else:
        audit["cylinder_radius_m"] = 0.075
        audit["cylinder"] = [
            {
                "order": order,
                "q_real": contrast.real,
                "q_imag": contrast.imag,
                "measurements": cylinder_audit(order=order, contrast=contrast),
            }
            for order in (2, 4)
            for contrast in (2 + 0.35j, 4 + 0.6j)
        ]
        audit["algebra"] = [
            algebra_audit(step, order, alpha)
            for step in (0.0075, 0.005, 0.00375)
            for order in (2, 4)
            for alpha in (0.0, 8.0)
        ]
    print(json.dumps(audit, indent=2))
