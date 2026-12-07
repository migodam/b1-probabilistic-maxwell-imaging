"""Matrix-free reciprocal 3D PEC cavity on independent Yee and spectral grids.

The half-range action contracts the same Maxwell multipliers as YeeBox and
SpectralBox. Even electric components use orthonormal cosine modes. Odd
components use orthonormal sine modes. This avoids explicitly reflecting the
current onto the eightfold enlarged periodic grid. All volume operators act
on fields rather than assembling a dense electric Green matrix.
"""

import importlib.util
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy import fft, linalg
from scipy.sparse.linalg import LinearOperator, gmres


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "port_maxwell_vector_20261206"
PORT_COUNT = 12
SUBCELLS = 8


def load_module(name, path):
    if name in sys.modules and Path(sys.modules[name].__file__).resolve() == path.resolve():
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def column_norm(x):
    return np.sqrt(np.sum(abs(x)**2, axis=0))


class HalfRange:
    """Equivalent orthonormal PEC half-range representation of a box Green map."""

    def __init__(self, box, workers):
        self.n = box.shape[0]
        self.workers = workers
        self.mode_slices = tuple(tuple(slice(0, self.n) if component == axis else slice(1, self.n + 1)
                                       for axis in range(3)) for component in range(3))
        self.pair_slices = {}
        self.symbol = {}
        periodic = box._symbol
        for i in range(3):
            for j in range(i, 3):
                bounds = tuple(slice(max(s.start, t.start), min(s.stop, t.stop))
                               for s, t in zip(self.mode_slices[i], self.mode_slices[j]))
                self.pair_slices[i, j] = bounds
                self.symbol[i, j] = np.ascontiguousarray(periodic[i, j][bounds])
        weights = np.r_[1., np.full(self.n - 1, 2.), 1.]
        self.periodic_diag = np.array([
            np.einsum('i,j,k,ijk->', weights, weights, weights,
                      periodic[i, i][:self.n + 1, :self.n + 1, :self.n + 1], optimize=True) / (2 * self.n)**3
            for i in range(3)
        ])
        box.__dict__.pop('_symbol', None)

    def transform(self, values, component, inverse=False):
        cosine, sine = (fft.idct, fft.idst) if inverse else (fft.dct, fft.dst)
        for axis in range(3):
            action = cosine if axis == component else sine
            values = action(values, type=2, axis=axis, norm='ortho', workers=self.workers)
        return values

    def apply(self, source):
        if source.ndim != 5 or source.shape[:4] != (self.n, self.n, self.n, 3):
            raise ValueError('source must have layout (n,n,n,3,nrhs)')
        nrhs = source.shape[-1]
        modes = np.zeros((3, self.n + 1, self.n + 1, self.n + 1, nrhs), dtype=source.dtype)
        for i in range(3):
            modes[(i, *self.mode_slices[i])] = self.transform(source[..., i, :], i)
        fields = np.zeros_like(modes)
        for (i, j), region in self.pair_slices.items():
            multiplier = self.symbol[i, j][..., None]
            fields[(i, *region)] += multiplier * modes[(j, *region)]
            if i != j:
                fields[(j, *region)] += multiplier * modes[(i, *region)]
        answer = np.empty_like(source)
        for i in range(3):
            answer[..., i, :] = self.transform(fields[(i, *self.mode_slices[i])], i, inverse=True)
        return answer


class ConvergenceError(ArithmeticError):
    def __init__(self, stats):
        super().__init__(f"3D port state residual {stats['max_residual']:.3g} exceeds {stats['residual_gate']:.3g}")
        self.stats = stats


class Engine:
    """CPU complex128 reference (Yee) or inverse (continuum spectral) operator."""

    def __init__(self, n, frequency, kind='inverse', device='cpu'):
        started = perf_counter()
        if device != 'cpu':
            raise ValueError('this engine build provides the CPU backend')
        if kind not in ('inverse', 'reference', 'yee', 'spectral'):
            raise ValueError('kind must be inverse/spectral or reference/yee')
        if int(n) != n or n < 2 or not np.isfinite(frequency) or frequency <= 0:
            raise ValueError('positive frequency and integer n >= 2 required')
        self.n = int(n)
        self.frequency = float(frequency)
        self.kind = 'reference' if kind in ('reference', 'yee') else 'inverse'
        self.device = device
        self.omega = 2 * np.pi * self.frequency
        self.epsilon_b = 1 + 0.065j / self.frequency
        self.beta = -1j * self.omega * (1 + 0.015j / self.frequency)
        self.shape = (self.n,) * 3
        geometry = load_module('_adaptive_geometry', HERE / 'geometry.py')
        yee = load_module('pilot_yee', OLD / 'pilot_yee.py')
        box_kind = yee.YeeBox
        if self.kind == 'inverse':
            spectral = load_module('pilot_vec_cavity', OLD / 'pilot_vec_cavity.py')
            box_kind = spectral.SpectralBox
        lengths = geometry.LENGTHS[3]
        self.box = box_kind(lengths, self.shape, self.omega, self.epsilon_b)
        self.spacing = self.box.spacing
        self.voxel = float(np.prod(self.spacing))
        self.coordinates = tuple((np.arange(self.n) + 0.5) * h - length / 2
                                 for h, length in zip(self.spacing, lengths))
        self.grid = np.stack(np.meshgrid(*self.coordinates, indexing='ij'), axis=-1)
        self._mat_cells = np.all(np.abs(self.grid) <= geometry.ROI[3] + self.spacing / 2, axis=-1)
        self._half = HalfRange(self.box, int(os.environ.get('PORT_VECTOR_FFT_WORKERS', '1')))
        self.batch = min(PORT_COUNT, max(1, int(os.environ.get('PORT_VECTOR_BATCH', '4' if self.n >= 40 else '12'))))
        self.rtol = 1e-9 if self.kind == 'reference' else 2e-8
        self.residual_gate = 1e-8 if self.kind == 'reference' else 1e-6
        source = self._source_moments(geometry.CENTERS[3], geometry.POLARIZATIONS[3], geometry.WIDTHS[3])
        self._empty = np.empty(self.shape + (3, PORT_COUNT), complex)
        for cols in self._batches():
            self._empty[..., cols] = self._half.apply(source[..., cols].astype(complex))
        raw_z = -self.voxel * (source.reshape(-1, PORT_COUNT).T @ self._empty.reshape(-1, PORT_COUNT))
        self.z_b = (raw_z + raw_z.T) / 2
        self.setup_stats = {
            'grid': self.n, 'kind': self.kind, 'frequency': self.frequency, 'batch': self.batch,
            'seconds': perf_counter() - started, 'device': self.device, 'dtype': 'complex128',
            'z_b_reciprocity_error': float(np.linalg.norm(raw_z - raw_z.T) / np.linalg.norm(raw_z)),
            'z_b_min_resistance_eigenvalue': float(np.linalg.eigvalsh(self.z_b.real).min()),
            'source_moment_max_abs_error': float(np.max(abs(self.voxel * np.sum(source, axis=(0, 1, 2, 3)) - 1))),
        }

    def _batches(self):
        for col in range(0, PORT_COUNT, self.batch):
            yield slice(col, min(col + self.batch, PORT_COUNT))

    def _source_moments(self, centers, polarizations, widths):
        sources = np.zeros(self.shape + (3, PORT_COUNT))
        offsets = (np.arange(SUBCELLS) + .5) / SUBCELLS - .5
        widths = np.asarray(widths)
        port = 0
        for center, pair in zip(centers, polarizations):
            center = np.asarray(center)
            if np.any(np.abs(center) + widths >= self.box.lengths / 2):
                raise ValueError('an aperture reaches the PEC boundary')
            cells = [np.flatnonzero(np.abs(g - x) < w + h / 2)
                     for g, x, w, h in zip(self.coordinates, center, widths, self.spacing)]
            x, y, z = [((g[k, None] - origin + offsets * h) / width)**2
                       for g, k, origin, h, width in zip(self.coordinates, cells, center, self.spacing, widths)]
            radius = x[:, None, None, :, None, None] + y[None, :, None, None, :, None] + z[None, None, :, None, None, :]
            aperture = np.maximum(1 - radius, 0)**3
            profile = np.mean(aperture, axis=(3, 4, 5))
            profile /= self.voxel * np.sum(profile)
            for axis in pair:
                sources[..., axis, port][np.ix_(*cells)] = profile
                port += 1
        if port != PORT_COUNT or not np.all(np.isfinite(sources)):
            raise ValueError('incomplete finite current aperture discretization')
        return sources

    def cell_average(self, material):
        """Eight midpoint samples per axis of a continuous allowed-box phantom."""
        centers = self.grid[self._mat_cells]
        offsets_1d = (np.arange(SUBCELLS) + .5) / SUBCELLS - .5
        offsets = np.stack(np.meshgrid(*([offsets_1d] * 3), indexing='ij'), axis=-1).reshape(-1, 3) * self.spacing
        average = np.zeros(len(centers))
        for i in range(0, len(offsets), 8):
            points = centers[:, None, :] + offsets[None, i:i + 8, :]
            values = np.asarray(material(points), dtype=float)
            average += np.broadcast_to(values, points.shape[:-1]).sum(axis=1)
        alpha = np.zeros(self.shape)
        alpha[self._mat_cells] = average / SUBCELLS**3
        return alpha

    def solve(self, alpha, tangent=False):
        """Return bare differential impedance, total unit-current electric field and stats."""
        started, cpu_started = perf_counter(), process_time()
        material = self.cell_average(alpha) if callable(alpha) else np.asarray(alpha)
        if material.shape != self.shape or np.iscomplexobj(material) or not np.all(np.isfinite(material)) or np.any(material < 0):
            raise ValueError('alpha must be a finite nonnegative real grid')
        active = material > 0
        stats = {
            'grid': self.n, 'n': self.n, 'kind': self.kind, 'frequency': self.frequency,
            'frequency_over_center': self.frequency, 'device': self.device,
            'active_cells': int(active.sum()), 'batch': self.batch, 'residual_gate': self.residual_gate,
            'matvec_calls': 0, 'wave_rhs_applications': 0, 'fallback_rhs': 0, 'iterations': [],
            'residuals': [], 'material_averaging_seconds': perf_counter() - started,
        }
        if not active.any():
            stats.update(seconds=perf_counter() - started, process_seconds=process_time() - cpu_started,
                         max_residual=0.0, residual=0.0, residuals=[0.0] * PORT_COUNT,
                         krylov_iterations=0, green_rhs=0)
            return np.zeros((PORT_COUNT, PORT_COUNT), complex), self._empty, stats
        x = self.beta * material[active]
        source_e = self._empty[active].reshape(-1, PORT_COUNT)
        diagonal = (1 - x[:, None] * self._half.periodic_diag).reshape(-1, 1)
        projection = np.repeat(x, 3)[:, None]
        response = np.empty_like(self._empty)
        current = np.empty_like(source_e)

        def green_for(w):
            nrhs = w.shape[1]
            pulses = np.zeros(self.shape + (3, nrhs), complex)
            pulses[active] = w.reshape(-1, 3, nrhs)
            stats['matvec_calls'] += 1
            stats['wave_rhs_applications'] += nrhs
            return self._half.apply(pulses)

        def matrix(e):
            return e - green_for(e * projection)[active].reshape(e.shape)

        def precondition(rhs):
            return rhs / diagonal

        for cols in self._batches():
            rhs = np.ascontiguousarray(source_e[:, cols])
            e, niter = self._bicgstab(matrix, precondition, rhs)
            stats['iterations'].append(niter)
            current[:, cols] = e * projection
            full = self._empty[..., cols] + green_for(current[:, cols])
            residual = column_norm(e - full[active].reshape(rhs.shape)) / column_norm(rhs)
            failed = np.flatnonzero(~(residual <= self.residual_gate / 2))
            for index in failed:
                stats['fallback_rhs'] += 1
                if not np.all(np.isfinite(e[:, index])):
                    e[:, index] = 0
                solve = LinearOperator((len(e), len(e)), lambda x: matrix(x[:, None])[:, 0], dtype=complex)
                pre = LinearOperator((len(e), len(e)), lambda x: precondition(x[:, None])[:, 0], dtype=complex)
                e[:, index], _ = gmres(solve, rhs[:, index], x0=e[:, index], M=pre, rtol=self.rtol,
                                      atol=0, restart=26, maxiter=7)
            if len(failed):
                current[:, cols] = e * projection
                full = self._empty[..., cols] + green_for(current[:, cols])
                residual = column_norm(e - full[active].reshape(rhs.shape)) / column_norm(rhs)
            response[..., cols] = full
            stats['residuals'].extend(residual.tolist())
        stats['max_residual'] = max(stats['residuals'])
        stats['residual'] = stats['max_residual']
        stats['seconds'] = perf_counter() - started
        stats['process_seconds'] = process_time() - cpu_started
        stats['krylov_iterations'] = int(sum(stats['iterations']))
        stats['green_rhs'] = stats['wave_rhs_applications']
        if not np.all(np.asarray(stats['residuals']) <= self.residual_gate):
            raise ConvergenceError(stats)
        dz = -self.voxel * (source_e.T @ current)
        stats['d_z_reciprocity_error'] = float(np.linalg.norm(dz - dz.T) / max(np.linalg.norm(dz), 1e-30))
        stats['min_resistance_eigenvalue'] = float(np.linalg.eigvalsh((self.z_b + (dz + dz.T) / 2).real).min())
        return (dz + dz.T) / 2, response, stats

    def _bicgstab(self, matrix, precondition, rhs):
        ncols = rhs.shape[-1]
        e = np.zeros_like(rhs)
        r = rhs.copy()
        search = np.zeros_like(rhs)
        image = np.zeros_like(rhs)
        alpha = np.ones(ncols, complex)
        omega = np.ones(ncols, complex)
        rho_old = np.ones(ncols, complex)
        shadow = rhs.conj()
        threshold = self.rtol * column_norm(rhs)
        alive = np.ones(ncols, bool)

        def quotient(numerator, denominator):
            return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=abs(denominator) > 1e-290)

        for it in range(1, 61):
            rho = np.sum(shadow * r, axis=0)
            factor = quotient(rho * alpha, rho_old * omega)
            search = np.where(alive, r + factor * (search - omega * image), 0)
            phat = precondition(search)
            image = matrix(phat)
            alpha = quotient(rho, np.sum(shadow * image, axis=0))
            s = r - alpha * image
            e += phat * alpha
            alive &= column_norm(s) > threshold
            if not np.any(alive):
                break
            shat = precondition(np.where(alive, s, 0))
            second = matrix(shat)
            omega = quotient(np.sum(second.conj() * s, axis=0), np.sum(abs(second)**2, axis=0))
            e += shat * omega
            r = np.where(alive, s - second * omega, 0)
            rho_old = rho
            alive &= column_norm(r) > threshold
            if not np.any(alive):
                break
        return e, it

    def derivative(self, response, basis):
        """Project the reciprocal material tangent onto basis shape (n³,nparam)."""
        field = np.asarray(response).reshape(-1, 3, PORT_COUNT)
        directions = np.asarray(basis)
        if directions.ndim != 2 or directions.shape[0] != self.n**3:
            raise ValueError('basis must have shape (n**3,nparam)')
        tri = np.triu_indices(PORT_COUNT)
        if directions.shape[1] <= 4:
            return -self.voxel * self.beta * np.einsum('na,nci,ncj->aij', directions, field, field, optimize=True)
        products = np.einsum('nci,nci->ni', field[..., tri[0]], field[..., tri[1]])
        values = -self.voxel * self.beta * (directions.T @ products)
        delta = np.empty((directions.shape[1], PORT_COUNT, PORT_COUNT), complex)
        delta[:, tri[0], tri[1]] = delta[:, tri[1], tri[0]] = values
        return delta

    def jvp(self, response, direction):
        return self.derivative(response, np.asarray(direction).reshape(-1, 1))[0]

    def vjp(self, response, cotangent):
        """Return the real gradient under Re(sum(conj(cotangent) * deltaZ))."""
        field = np.asarray(response).reshape(-1, 3, PORT_COUNT)
        weighted = (field @ np.asarray(cotangent).conj()) * field
        return np.real(-self.voxel * self.beta * weighted.sum(axis=(1, 2))).reshape(self.shape)


