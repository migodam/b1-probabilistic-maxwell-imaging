#!/usr/bin/env python3
"""Finite-current TE ports in one lossy PEC cavity under mirror-related loading."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.fft import dct, dst, idct, idst
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, gmres, splu


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / '.artifacts/port_maxwell_loaded_parity_20261206/te'
LX, LY = 1.12, .88
EPS_B = 1 + .10j
CHI = 3 + .04j
SOURCE_CENTER = (-.285, 0.)
APERTURE = (.093, .153)
PARITY = np.diag([1., -1.])
GEOMETRIES = ('ellipse', 'two_disks', 'circle_control')
FREQUENCIES = (.88, 1., 1.12)
BRIDGE_ADMITTANCE = .30 + .35j
HIDDEN_ADMITTANCE = .70


def geometry(name, branch, x, y):
    if name == 'ellipse' or name.startswith('ellipse:'):
        scale = float(name.split(':', 1)[1]) if ':' in name else 1.
        # Reflected long axis +45/-45 degrees about the y=0 mirror plane.
        u = (x - .115 + branch * y) / np.sqrt(2)
        v = (y - branch * (x - .115)) / np.sqrt(2)
        return (u / (.144 * scale))**2 + (v / (.048 * scale))**2 <= 1
    if name == 'two_disks':
        near = (x - .052)**2 + (y - branch * .065)**2 <= .052**2
        far = (x - .225)**2 + (y + branch * .052)**2 <= .040**2
        return near | far
    if name == 'circle_control':
        return (x - .115)**2 + y**2 <= .144 * .048
    if name == 'empty':
        return np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=bool)
    raise ValueError(name)


def profile(x, y):
    r2 = ((x - SOURCE_CENTER[0]) / APERTURE[0])**2 + (y / APERTURE[1])**2
    return np.maximum(1 - r2, 0.)**3


def axes(n):
    x = (np.arange(n + 1) - n / 2) * (LX / n)
    y = (np.arange(n + 1) - n / 2) * (LY / n)
    return x, y, (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2


def midpoint_offsets(count):
    return (np.arange(count) + .5) / count - .5


def area_fraction(name, branch, xc, yc, samples):
    hx, hy = xc[1] - xc[0], yc[1] - yc[0]
    fraction = np.zeros((len(yc), len(xc)))
    offsets = midpoint_offsets(samples)
    for offset_y in offsets:
        for offset_x in offsets:
            fraction += geometry(name, branch, xc[None, :] + offset_x * hx, yc[:, None] + offset_y * hy)
    return fraction / samples**2


def edge_eta(name, branch, x, y, width_x, width_y, horizontal, samples):
    """Harmonic flux along each link, with parallel subface averaging."""
    if name == 'empty':
        return np.full((len(y), len(x)), 1 / EPS_B, dtype=complex)
    offsets = midpoint_offsets(samples)
    eta = np.zeros((len(y), len(x)), dtype=complex)
    for across in offsets:
        dielectric = np.zeros_like(eta)
        for along in offsets:
            ox, oy = (along, across) if horizontal else (across, along)
            dielectric += EPS_B + CHI * geometry(
                name, branch, x[None, :] + ox * width_x, y[:, None] + oy * width_y
            )
        eta += 1 / dielectric
    return eta


def stiffness(a, b, weight, size):
    a, b, w = a.ravel(), b.ravel(), weight.ravel()
    return coo_matrix((np.r_[-w, w, w, -w], (np.r_[a, a, b, b], np.r_[a, b, a, b])),
                      shape=(size, size)).tocsr()


class HzReference:
    """Independent conservative Hz finite volumes with natural PEC Neumann walls."""

    def __init__(self, n, frequency, samples):
        self.n, self.k, self.samples = n, 2 * np.pi * frequency, samples
        self.x, self.y, self.xc, self.yc = axes(n)
        self.hx, self.hy = LX / n, LY / n
        self.wx = np.full(n + 1, self.hx)
        self.wy = np.full(n + 1, self.hy)
        self.wx[[0, -1]] *= .5
        self.wy[[0, -1]] *= .5
        self.indices = np.arange((n + 1)**2).reshape((n + 1, n + 1))

        self.jx = np.zeros((n, n + 1, 2))
        self.jy = np.zeros((n + 1, n, 2))
        self.work_x = self.hy * self.wx[None, :]
        self.work_y = self.hx * self.wy[:, None]
        current_x = profile(self.x[None, :], self.yc[:, None])
        current_y = profile(self.xc[None, :], self.y[:, None])
        self.jx[:, :, 0] = current_x / np.sum(self.work_x * current_x)
        self.jy[:, :, 1] = current_y / np.sum(self.work_y * current_y)

    def solve(self, name, branch):
        start = perf_counter()
        n, k, vertex = self.n, self.k, self.indices
        eta_x = edge_eta(name, branch, self.xc, self.y, self.hx, self.wy[:, None], True, self.samples)
        eta_y = edge_eta(name, branch, self.x, self.yc, self.wx, self.hy, False, self.samples)
        weight_x = eta_x * self.wy[:, None] / self.hx
        weight_y = eta_y * self.wx[None, :] / self.hy
        operator = stiffness(vertex[:, :-1], vertex[:, 1:], weight_x, vertex.size)
        operator += stiffness(vertex[:-1, :], vertex[1:, :], weight_y, vertex.size)
        operator += diags((k**2 * np.outer(self.wy, self.wx)).ravel())

        # Cavity equation div(eta grad H)+k²H = dy(eta Jx)-dx(eta Jy).
        flux_y = (eta_y * self.wx[None, :])[:, :, None] * self.jx
        flux_x = -(eta_x * self.wy[:, None])[:, :, None] * self.jy
        rhs = np.zeros((n + 1, n + 1, 2), dtype=complex)
        rhs[:-1] += flux_y
        rhs[1:] -= flux_y
        rhs[:, :-1] += flux_x
        rhs[:, 1:] -= flux_x
        rhs = rhs.reshape(vertex.size, 2)
        h_flat = splu(operator.tocsc()).solve(rhs)
        residual = float(np.linalg.norm(operator @ h_flat - rhs) / np.linalg.norm(rhs))
        h = h_flat.reshape(n + 1, n + 1, 2)
        dx = (1j / k) * (np.diff(h, axis=0) / self.hy - self.jx)
        dy = (1j / k) * (-np.diff(h, axis=1) / self.hx - self.jy)
        ex, ey = eta_y[:, :, None] * dx, eta_x[:, :, None] * dy
        z = -(np.einsum('abi,abj,ab->ij', self.jx, ex, np.broadcast_to(self.work_x, ex.shape[:2]))
              + np.einsum('abi,abj,ab->ij', self.jy, ey, np.broadcast_to(self.work_y, ey.shape[:2])))
        return {
            'z': z, 'h': h, 'e_face': (ex, ey), 'd_face': (dx, dy), 'residual': residual,
            'support_disjoint': bool(np.allclose(eta_y[np.any(self.jx != 0, axis=-1)], 1/EPS_B,
                                                rtol=0., atol=1e-14)
                                     and np.allclose(eta_x[np.any(self.jy != 0, axis=-1)], 1/EPS_B,
                                                     rtol=0., atol=1e-14)),
            'seconds': perf_counter() - start,
        }


class PecSpectrum:
    """Independent E-state PEC sine/cosine resolvent and target-restricted VIE."""

    def __init__(self, n, frequency, samples, point_radius=.084):
        self.n, self.k, self.samples = n, 2 * np.pi * frequency, samples
        _, _, self.x, self.y = axes(n)
        self.da = LX * LY / n**2
        self.kx = np.arange(n + 1)[None, :] * (np.pi / LX)
        self.ky = np.arange(n + 1)[:, None] * (np.pi / LY)
        q2 = self.kx**2 + self.ky**2
        self.q2 = np.where(q2 > 0, q2, 1.)
        self.g_t = 1 / (q2 - self.k**2 * EPS_B)
        self.g_l = -1 / (self.k**2 * EPS_B)
        source = profile(self.x[None, :], self.y[:, None])
        source /= source.sum() * self.da
        r2 = (self.x[None, :] - SOURCE_CENTER[0])**2 + self.y[:, None]**2
        point_profiles = []
        for radius in (point_radius / 2, point_radius):
            p = np.maximum(1 - r2 / radius**2, 0.)**4
            point_profiles.append(p / (p.sum() * self.da))
        # Away from the support, Richardson cancellation of the second spatial
        # moment approximates a point Green evaluation without a grid impulse.
        point = (4 * point_profiles[0] - point_profiles[1]) / 3
        self.j, self.j_point = [np.stack((np.stack((p, np.zeros_like(p))),
                                        np.stack((np.zeros_like(p), p)))) for p in (source, point)]
        self.b = np.stack([1j * self.k * self.green(j) for j in self.j])
        self.b_point = np.stack([1j * self.k * self.green(j) for j in self.j_point])
        self.z_b = -self.da * np.einsum('icab,jcab->ij', self.j, self.b)
        self.z_b_point_native = -self.da * np.einsum('icab,jcab->ij', self.j_point, self.b_point)

    def green(self, e, keep_longitudinal=True):
        n = self.n
        mx, my = np.zeros((2, n + 1, n + 1), dtype=complex)
        mx[1:, :-1] = dst(dct(e[0], axis=1, norm='ortho'), axis=0, norm='ortho')
        my[:-1, 1:] = dct(dst(e[1], axis=1, norm='ortho'), axis=0, norm='ortho')
        projection = (self.kx * mx + self.ky * my) / self.q2
        difference = (self.g_l if keep_longitudinal else 0.) - self.g_t
        gx = self.g_t * mx + difference * self.kx * projection
        gy = self.g_t * my + difference * self.ky * projection
        ex = idct(idst(gx[1:, :-1], axis=0, norm='ortho'), axis=1, norm='ortho')
        ey = idst(idct(gy[:-1, 1:], axis=0, norm='ortho'), axis=1, norm='ortho')
        return np.stack((ex, ey))

    def solve(self, name, branch, arm):
        start = perf_counter()
        f = area_fraction(name, branch, self.x, self.y, self.samples)
        support = f > 0
        contrast = CHI * f[support]
        eps = (EPS_B + contrast)[None, :]
        point = arm == 'point'
        d_state = arm == 'D'
        keep_long = arm != 'no_longitudinal'
        b = self.b_point if point else self.b
        raw_rhs = b[:, :, support]
        rhs = raw_rhs * eps if d_state else raw_rhs
        n_support = 2 * support.sum()

        def scatter(values):
            field = np.zeros((2, self.n, self.n), dtype=complex)
            field[:, support] = values
            return self.k**2 * self.green(field, keep_longitudinal=keep_long)

        def equation(values):
            value = values.reshape(2, -1)
            if d_state:
                return (value - eps * scatter(contrast * value / eps)[:, support]).ravel()
            return (value - scatter(contrast * value)[:, support]).ravel()

        operator = LinearOperator((n_support, n_support), matvec=equation, dtype=np.complex128)
        interior, relative = [], []
        for drive in rhs:
            values, info = gmres(operator, drive.ravel(), rtol=2e-11, atol=0., restart=60, maxiter=12)
            if info != 0:
                raise RuntimeError(f'GMRES failed for {name=} {branch=} {arm=} with {info=}')
            relative.append(float(np.linalg.norm(equation(values) - drive.ravel()) / np.linalg.norm(drive)))
            interior.append(values.reshape(2, -1) / eps if d_state else values.reshape(2, -1))
        interior = np.stack(interior)
        polarization = contrast * interior
        # Reciprocity of G_b gives C = i*k * B^T in the unconjugated work pairing.
        delta = 1j * self.k * self.da * np.einsum('ics,jcs->ij', raw_rhs, polarization)
        # Readout remains the full background G_b even when internal feedback is ablated.
        scattered = np.zeros_like(b)
        for drive, values in enumerate(polarization):
            field = np.zeros_like(b[drive])
            field[:, support] = values
            scattered[drive] = self.k**2 * self.green(field)
        observables = -(self.da * np.einsum('icab,jcab->ij', self.j_point if point else self.j, scattered))
        np.testing.assert_allclose(observables, delta, rtol=2e-10, atol=2e-11)
        return {
            'delta': delta, 'polarization': polarization, 'interior': interior, 'fraction': f,
            'exterior_full_green_field': b + scattered, 'residuals': relative,
            'support_disjoint': bool(np.all(self.j[:, :, support] == 0)),
            'seconds': perf_counter() - start,
        }


def face_to_cell(fields):
    ex, ey = fields
    return np.stack(((ex[:, :-1] + ex[:, 1:]) / 2, (ey[:-1] + ey[1:]) / 2), axis=0)


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def hermitian_min(a):
    return float(np.linalg.eigvalsh((a + a.conj().T) / 2)[0])


def ellipse_interface_audit(ref, branch, e, d):
    """Fit left-drive traces to the exact ellipse from each side, away from mixed cells."""
    t = np.arange(48) * (2 * np.pi / 48)
    local_xy = np.column_stack((.144 * np.cos(t), .048 * np.sin(t)))
    local_normals = np.column_stack((np.cos(t) / .144, np.sin(t) / .048))
    local_normals /= np.linalg.norm(local_normals, axis=1)[:, None]
    rotation = np.array([[1, -branch], [branch, 1]]) / np.sqrt(2)
    xy = local_xy @ rotation.T + [.115, 0.]
    normal = local_normals @ rotation.T
    tangent = np.column_stack((-normal[:, 1], normal[:, 0]))
    offsets = np.array([1.45, 2.0, 2.55]) * max(ref.hx, ref.hy)
    curvature_radius = (.144**2 * np.sin(t)**2 + .048**2 * np.cos(t)**2)**1.5 / (.144 * .048)
    use = curvature_radius > 4 * offsets.max()
    traces = {}
    coeff = np.linalg.pinv(np.column_stack((np.ones(3), offsets)))[0]
    for side in (-1, 1):
        sites = xy[use, None, :] + side * normal[use, None, :] * offsets[None, :, None]
        assert np.all(geometry('ellipse', branch, *sites.reshape(-1, 2).T) == (side == -1))
        for field, name in ((e, 'E'), (d, 'D')):
            interp = RegularGridInterpolator((ref.yc, ref.xc), np.moveaxis(field[..., 0], 0, -1))
            trace = np.einsum('j,ajk->ak', coeff, interp(sites[..., ::-1]))
            traces[side, name, 'normal'] = np.einsum('ij,ij->i', trace, normal[use])
            traces[side, name, 'tangent'] = np.einsum('ij,ij->i', trace, tangent[use])
    inner_normal = traces[-1, 'E', 'normal']
    outer_normal = traces[1, 'E', 'normal']
    material_ratio = (EPS_B + CHI) / EPS_B
    fitted_ratio = np.vdot(inner_normal, outer_normal) / np.vdot(inner_normal, inner_normal)
    return {
        'interface_points': int(use.sum()),
        'fit_offsets_in_wavelengths': offsets.tolist(),
        'tangential_E_relative_jump': rel(traces[1, 'E', 'tangent'], traces[-1, 'E', 'tangent']),
        'normal_D_relative_jump': rel(traces[1, 'D', 'normal'], traces[-1, 'D', 'normal']),
        'normal_E_fitted_outer_over_inner': [float(fitted_ratio.real), float(fitted_ratio.imag)],
        'normal_E_expected_outer_over_inner': [float(material_ratio.real), float(material_ratio.imag)],
        'normal_E_jump_law_relative_error': rel(outer_normal, material_ratio * inner_normal),
    }


def paired_metrics(records, key, baseline):
    first, second = records
    a, b = first[key], second[key]
    even_error = np.diag(a) - np.diag(b)
    odd_reference = (b[1, 0] - a[1, 0]) / 2
    return {
        'odd_abs': float(abs(odd_reference)),
        'odd_complex': [float(odd_reference.real), float(odd_reference.imag)],
        'even_diagonal_abs_max': float(np.max(abs(even_error))),
        'mirror_rel': rel(a, PARITY @ b @ PARITY),
        'odd_over_max_diag_contrast': float(abs(odd_reference) / max(np.max(abs(np.diag(b - baseline))), 1e-30)),
    }


def run_frequency(frequency, fine_n, spectral_n, samples, grid_check, point_radius):
    fine = HzReference(fine_n, frequency, samples)
    spectral = PecSpectrum(spectral_n, frequency, samples, point_radius)
    f_b = fine.solve('empty', 0)
    refined = HzReference(fine_n + fine_n // 3, frequency, samples) if grid_check else None
    f_b_refined = refined.solve('empty', 0) if refined else None
    z_b = f_b['z']
    records = []
    for name in GEOMETRIES:
        branches = (0,) if name == 'circle_control' else (-1, 1)
        for branch in branches:
            f = fine.solve(name, branch)
            full, d_state, no_long, point = [spectral.solve(name, branch, arm)
                                           for arm in ('full', 'D', 'no_longitudinal', 'point')]
            assert f['support_disjoint'] and full['support_disjoint']
            hz_delta = f['z'] - z_b
            # Attach the same calibrated finite-port empty matrix to every arm.
            matrices = {
                'z_b': z_b, 'z_target': f['z'], 'z_candidate': z_b + full['delta'],
                'z_no_longitudinal': z_b + no_long['delta'], 'z_point': z_b + point['delta'],
                'z_b_spectral_native': spectral.z_b, 'z_b_point_spectral_native': spectral.z_b_point_native,
            }
            for key in ('target', 'candidate', 'no_longitudinal', 'point'):
                matrices[f'u_{key}'] = np.linalg.inv(matrices[f'z_{key}'])
            rf = refined.solve(name, branch) if refined else None
            grid_audit = None
            if rf:
                refined_delta = rf['z'] - f_b_refined['z']
                grid_audit = {
                    'fine_and_refined_n': [fine_n, refined.n],
                    'delta_matrix_relative': rel(refined_delta, hz_delta),
                    'offdiag_relative': float(abs(refined_delta[1, 0] - hz_delta[1, 0]) / abs(hz_delta[1, 0]))
                    if name != 'circle_control' else None,
                }
                matrices['z_target_refined_native'] = rf['z']
                matrices['z_b_refined_native'] = f_b_refined['z']
            f_e, f_d = face_to_cell(f['e_face']), face_to_cell(f['d_face'])
            b_e, b_d = face_to_cell(f_b['e_face']), face_to_cell(f_b['d_face'])
            load = BRIDGE_ADMITTANCE * np.array([[1, -1], [-1, 1]], dtype=complex)
            load[1, 1] += HIDDEN_ADMITTANCE
            v_loaded = np.linalg.solve(matrices['u_target'] + load, np.array([1., 0.]))
            q_loaded = matrices['u_target'] @ v_loaded
            np.testing.assert_allclose(f['z'] @ q_loaded, v_loaded, rtol=0., atol=1e-12)
            interface = None
            if name == 'ellipse' and fine_n >= 96:
                interface = ellipse_interface_audit(fine, branch, f_e, f_d)
                if rf:
                    interface['refined'] = ellipse_interface_audit(refined, branch, face_to_cell(rf['e_face']),
                                                                    face_to_cell(rf['d_face']))
            id_ = f'te_loaded_20261206_{name}_{branch:+d}_f{frequency:.5f}_hz{fine_n}_sp{spectral_n}'
            metrics = {
                'fvm_residual': f['residual'], 'spectral_residual': max(full['residuals']),
                'no_longitudinal_residual': max(no_long['residuals']), 'point_residual': max(point['residuals']),
                'E_D_solved_field_relative': rel(d_state['interior'], full['interior']),
                'E_D_delta_impedance_relative': rel(d_state['delta'], full['delta']),
                'no_long_vs_full_polarization_relative': rel(no_long['polarization'], full['polarization']),
                'spectral_vs_fvm_delta_relative': rel(full['delta'], hz_delta),
                'spectral_native_empty_vs_fvm_relative': rel(spectral.z_b, z_b),
                'target_reciprocity_relative': rel(f['z'].T, f['z']),
                'candidate_reciprocity_relative': rel(matrices['z_candidate'].T, matrices['z_candidate']),
                'min_hermitian_eig_target': hermitian_min(f['z']),
                'min_hermitian_eig_candidate': hermitian_min(matrices['z_candidate']),
                'min_hermitian_eig_no_longitudinal': hermitian_min(matrices['z_no_longitudinal']),
                'min_hermitian_eig_point': hermitian_min(matrices['z_point']),
                'grid_audit': grid_audit, 'analytic_ellipse_interface_audit': interface, 'fvm_seconds': f['seconds'],
                'spectral_full_seconds': full['seconds'], 'supports_disjoint': True,
            }
            record = {
                **matrices, 'id': id_, 'name': name, 'branch': branch, 'frequency': frequency,
                'metrics': metrics, 'e_left': f_e[..., 0], 'd_left': f_d[..., 0],
                'e_empty_left': b_e[..., 0], 'd_empty_left': b_d[..., 0],
                'h_left': f['h'][..., 0], 'h_empty_left': f_b['h'][..., 0],
                'e_hidden': f_e[..., 1], 'd_hidden': f_d[..., 1], 'h_hidden': f['h'][..., 1],
                'v_loaded': v_loaded, 'q_loaded': q_loaded,
                'e_loaded': f_e @ q_loaded, 'd_loaded': f_d @ q_loaded, 'h_loaded': f['h'] @ q_loaded,
                'fraction': area_fraction(name, branch, fine.xc, fine.yc, samples),
                'spectral_fraction': full['fraction'], 'spectral_e_left': full['exterior_full_green_field'][0],
                'spectral_e_empty_left': spectral.b[0],
                'spectral_no_long_full_green_exterior_e_left': no_long['exterior_full_green_field'][0],
                'spectral_point_full_green_exterior_e_left': point['exterior_full_green_field'][0],
            }
            records.append(record)
            print(id_, f'FVM={f["seconds"]:.2f}s spectral={full["seconds"]:.2f}s', flush=True)
    return records, fine, spectral


def save(records, fine, spectral, output, args):
    primary = [r for r in records if r['branch']]
    controls = [r for r in records if not r['branch']]
    output.mkdir(parents=True, exist_ok=True)
    matrix_keys = ('z_b', 'z_target', 'z_candidate', 'z_no_longitudinal', 'z_point',
                   'z_b_spectral_native', 'z_b_point_spectral_native', 'u_target', 'u_candidate',
                   'u_no_longitudinal', 'u_point')
    matrices = {key: np.stack([r[key] for r in primary]) for key in matrix_keys}
    matrices.update({f'control_{key}': np.stack([r[key] for r in controls]) for key in matrix_keys})
    for key in ('z_target_refined_native', 'z_b_refined_native'):
        matrices[key] = np.stack([r.get(key, np.full((2, 2), np.nan + 1j * np.nan)) for r in primary])
    np.savez_compressed(
        output / 'te_physical.npz', **matrices,
        ids=[r['id'] for r in primary], geometry=[r['name'] for r in primary],
        frequency_over_center=[r['frequency'] for r in primary],
        branch_sign=np.array([r['branch'] for r in primary], dtype=np.int8),
        control_ids=[r['id'] for r in controls], control_frequency_over_center=[r['frequency'] for r in controls],
        reference_impedance=np.ones(len(primary)),
    )
    field_keys = ('e_left', 'd_left', 'e_empty_left', 'd_empty_left', 'h_left', 'h_empty_left', 'fraction',
                  'e_hidden', 'd_hidden', 'h_hidden', 'v_loaded', 'q_loaded', 'e_loaded', 'd_loaded', 'h_loaded',
                  'spectral_fraction', 'spectral_e_left', 'spectral_e_empty_left',
                  'spectral_no_long_full_green_exterior_e_left', 'spectral_point_full_green_exterior_e_left')
    if not args.skip_fields:
        np.savez_compressed(
            output / 'te_fields.npz', **{key: np.stack([r[key] for r in records]) for key in field_keys},
            ids=[r['id'] for r in records], x_nodes=fine.x, y_nodes=fine.y, x_cells=fine.xc, y_cells=fine.yc,
            spectral_x_cells=spectral.x, spectral_y_cells=spectral.y,
            drive_jx_faces=fine.jx, drive_jy_faces=fine.jy,
            spectral_finite_drives=spectral.j, spectral_point_drives=spectral.j_point,
            bridge_admittance=BRIDGE_ADMITTANCE, hidden_admittance=HIDDEN_ADMITTANCE,
            reference_impedance=1.,
        )
    comparisons = []
    for i in range(0, len(primary), 2):
        pair = primary[i:i + 2]
        assert [r['branch'] for r in pair] == [-1, 1]
        a, b = pair
        assert a['name'] == b['name'] and a['frequency'] == b['frequency']
        comparisons.append({
            'ids': [r['id'] for r in pair], 'geometry': a['name'], 'frequency_over_center': a['frequency'],
            **{key: paired_metrics(pair, key, a['z_b']) for key in
               ('z_target', 'z_candidate', 'z_no_longitudinal', 'z_point')},
        })
    meta = {
        'scope': 'New deterministic 2D TE finite-current-port model. Synthetic fields, no measured S parameters.',
        'tools': {'numpy': np.__version__, 'scipy': scipy.__version__},
        'time': 'exp(-i*omega*t). Im(eps)>0 is dissipative. Z_ij=-integral J_i dot E_j, unconjugated work.',
        'domain': {'type': 'PEC rectangle centered at origin', 'width_x': LX, 'width_y': LY,
                   'unit': 'wavelength at nominal frequency', 'eps_background': [EPS_B.real, EPS_B.imag],
                   'dielectric_increment': [CHI.real, CHI.imag], 'reference_impedance': 1.},
        'geometry': {
            'ellipse': {'center': [.115, 0.], 'a_b': [.144, .048], 'angles_deg': [-45, 45]},
            'two_disks': {'positive_centers': [[.052, .065], [.225, -.052]], 'radii': [.052, .040],
                          'negative': 'exact y mirror'},
            'circle_control': {'center': [.115, 0.], 'area': float(np.pi * .144 * .048)},
        },
        'sources': {'center': SOURCE_CENTER, 'radii': APERTURE, 'profile': 'max(1-r^2,0)^3',
                    'normalization': 'Unit integrated current per drive, same finite spatial profile at each frequency.',
                    'directions': ['x, mirror even', 'y, mirror odd'],
                    'point_approximation': 'Two compact mollifiers centered at the same point, with their second moment canceled.',
                    'point_wide_radius': args.point_radius},
        'discretization': {'fvm': 'Staggered conservative Hz, natural Neumann on PEC; source and E work on same faces.',
                           'spectral': 'Collocated PEC sine-cosine E with transverse and longitudinal resolvent.',
                           'fine_n': args.fine_n, 'spectral_n': args.spectral_n, 'cut_samples': args.samples,
                           'registered_predecessor': 'bp2_independent_fvm, reused sign and cut-edge construction; new excitation and enclosure.'},
        'arms': {
            'target': 'Independent fine Hz FVM.',
            'candidate': 'Full E spectral VIE with calibrated FVM empty impedance.',
            'no_longitudinal': 'Internal E feedback drops G_L only. Incident B, port C and attached Z_b unchanged.',
            'point': 'Source and receiver on contrast path use the resolved point approximation; attached Z_b unchanged.',
            'D': 'Separate GMRES on D restricted to material support using D=eps E; same physical model and B,C,Z_b.',
        },
        'archive': 'te_physical.npz indexes primary pairs consecutively (-,+), with circle controls under control_* keys. '
                   'te_fields.npz records both native finite current basis fields and their loaded superposition.',
        'field_loading': {
            'contract': '(U+Y)V=[1,0], q=U V, fields=F_left*q[0]+F_hidden*q[1]',
            'bridge_admittance': [BRIDGE_ADMITTANCE.real, BRIDGE_ADMITTANCE.imag],
            'hidden_admittance': HIDDEN_ADMITTANCE,
        },
        'paired': comparisons,
        'rows': [{'id': r['id'], 'geometry': r['name'], 'branch': r['branch'],
                  'frequency_over_center': r['frequency'], **r['metrics']} for r in records],
    }
    (output / 'te_summary.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')


def shrink_ladder(args):
    frequency = 1.
    scales = np.array([1., .7, .48, .32])
    areas = np.pi * .144 * .048 * scales**2
    meshes = np.array([args.spectral_n, args.spectral_n + args.spectral_n // 3])
    spectra = [PecSpectrum(int(n), frequency, args.samples, args.point_radius) for n in meshes]
    reference = HzReference(args.fine_n, frequency, args.samples)
    fvm_empty = reference.solve('empty', 0)['z']
    branches = [-1, 1]
    full, ablated, fvm, born, fit, zs_native = [], [], [], [], [], []
    overlap_abs = []
    for spectral in spectra:
        center = np.array([[0., .115]])
        b_center = np.array([
            RegularGridInterpolator((spectral.y, spectral.x), np.moveaxis(b, 0, -1))(center)[0]
            for b in spectral.b
        ])
        overlap_abs.append(float(abs(b_center[0] @ b_center[1])))
        ratio = CHI / EPS_B
        principal = CHI / (1 + ratio * np.array([.25, .75]))
        fit.append(1j * spectral.k * (principal[0] - principal[1]) / 2
                   * (b_center[0, 0] * b_center[1, 1] + b_center[0, 1] * b_center[1, 0]))
        full_grid, ablated_grid, born_grid = [], [], []
        for scale in scales:
            name = f'ellipse:{scale:g}'
            full_pair, ablated_pair, born_pair = [], [], []
            for branch in branches:
                full_result = spectral.solve(name, branch, 'full')
                no_long_result = spectral.solve(name, branch, 'no_longitudinal')
                full_pair.append(full_result['delta'])
                ablated_pair.append(no_long_result['delta'])
                fraction = full_result['fraction']
                born_pair.append(1j * spectral.k * CHI * spectral.da * np.einsum(
                    'icab,jcab,ab->ij', spectral.b, spectral.b, fraction
                ))
            full_grid.append(full_pair)
            ablated_grid.append(ablated_pair)
            born_grid.append(born_pair)
            print(f'shrink spectral n={spectral.n} scale={scale:g}', flush=True)
        full.append(full_grid)
        ablated.append(ablated_grid)
        born.append(born_grid)
        zs_native.append(spectral.z_b)
    for scale in scales:
        name = f'ellipse:{scale:g}'
        fvm.append([reference.solve(name, branch)['z'] - fvm_empty for branch in branches])
        print(f'shrink Hz n={reference.n} scale={scale:g}', flush=True)

    full = np.asarray(full)
    ablated = np.asarray(ablated)
    born = np.asarray(born)
    fvm = np.asarray(fvm)

    def normalized_odd(delta):
        return (delta[..., 1, 1, 0] - delta[..., 0, 1, 0]) / (2 * areas)

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / 'te_shrink.npz', scales=scales, area=areas, branch_sign=branches,
                        frequency_over_center=frequency, z_b=fvm_empty, z_b_spectral_native=zs_native,
                        n_fvm=reference.n, n_spectral=meshes,
                        delta_z_full=full, delta_z_no_longitudinal=ablated, delta_z_hz=fvm, delta_z_born=born,
                        odd_area_full=normalized_odd(full), odd_area_no_longitudinal=normalized_odd(ablated),
                        odd_area_hz=normalized_odd(fvm), odd_area_born=normalized_odd(born),
                        center_quasistatic_odd_area=fit)

    def values(arr):
        return np.stack((np.real(arr), np.imag(arr)), axis=-1).tolist()

    details = {
        'contract': 'Fixed cavity, frequency, contrast, port profiles, target center, and ±45° orientations. '
                    'Scale both semiaxes and normalize odd transfer impedance by the analytic ellipse area.',
        'scales': scales.tolist(), 'analytic_areas': areas.tolist(),
        'n_spectral': meshes.tolist(), 'n_fvm': reference.n,
        'complex_format': '[real, imaginary]',
        'axes': 'spectral axis when present, scale, branch (-,+), i, j; odd arrays fold branch and use entry (1,0).',
        'center_empty_bilinear_overlap_abs': overlap_abs,
        'odd_per_area_full': values(normalized_odd(full)),
        'odd_per_area_no_longitudinal': values(normalized_odd(ablated)),
        'odd_per_area_first_born': values(normalized_odd(born)),
        'odd_per_area_hz': values(normalized_odd(fvm)),
        'center_quasistatic_odd_per_area': values(fit),
        'spectral_full_finest_relative_to_hz': (
            abs(normalized_odd(full)[-1] - normalized_odd(fvm)) / abs(normalized_odd(fvm))
        ).tolist(),
    }
    (args.output / 'te_shrink_summary.json').write_text(json.dumps(details, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fine-n', type=int, default=208)
    parser.add_argument('--spectral-n', type=int, default=156)
    parser.add_argument('--samples', type=int, default=6)
    parser.add_argument('--frequencies', nargs='+', type=float, default=FREQUENCIES)
    parser.add_argument('--point-radius', type=float, default=.084)
    parser.add_argument('--skip-refined-audit', action='store_true')
    parser.add_argument('--skip-fields', action='store_true')
    parser.add_argument('--shrink-only', action='store_true')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if min(args.fine_n, args.spectral_n) < 12 or args.samples < 1 or min(args.frequencies) <= 0:
        parser.error('Need grid dimensions ≥ 12, at least one cut-cell sample, and positive frequency.')
    if not 2 * LX / args.spectral_n <= args.point_radius <= APERTURE[0]:
        parser.error('Point mollifier radius must span at least two spectral cells and fit within the source aperture.')
    if args.shrink_only:
        shrink_ladder(args)
        return
    check_frequency = min(args.frequencies, key=lambda f: abs(f - 1))
    all_records = []
    for frequency in args.frequencies:
        records, fine, spectral = run_frequency(frequency, args.fine_n, args.spectral_n, args.samples,
                                                frequency == check_frequency and not args.skip_refined_audit,
                                                args.point_radius)
        all_records.extend(records)
    save(all_records, fine, spectral, args.output, args)


if __name__ == '__main__':
    main()
