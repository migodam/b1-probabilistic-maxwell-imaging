"""Fourier block diagonalization of cylinder transmission on cyclic wall and cap rings."""
import numpy as np

from surface import RIDGE, chart, dyadics, right_hand_side, traces


# N applies to source and collocation rings to preserve exact rotational equivariance.
# Entries are N, (source wall levels, cap rings), (collocation wall levels, cap rings).
LEVELS = ((20, (5, 3), (10, 7)),
          (32, (8, 5), (16, 11)),
          (48, (12, 8), (26, 16)))
AUDIT_CHUNK = 96


def modal_matrix(xp, kernel):
    """A[ell,m]=K[(m-ell)%N], so A acts on FFT(x) by N*IFFT(K)."""
    return xp.fft.ifft(kernel, axis=0)*len(kernel)


def moment_rows(xp, points, tangent, pole_sets, pole_tangent, k, index):
    out = traces(xp, points, tangent, pole_sets[0], pole_tangent, k, 1.)
    inside = traces(xp, points, tangent, pole_sets[1], pole_tangent, k, index)
    return xp.concatenate((out, -inside), axis=1)


def project_receiver(xp, positions, poles, tangent, k, coefficient):
    observation, curl = dyadics(xp, xp.asarray(positions), poles, k)
    electric = xp.einsum('rsi,sji->rsj', observation[:, :, 2, :], tangent)
    magnetic = xp.einsum('rsi,sji->rsj', curl[:, :, 2, :], tangent)
    matrix = xp.concatenate((-electric.reshape(len(positions), -1),
                             -1j*magnetic.reshape(len(positions), -1)), axis=1)
    return matrix @ coefficient


class CyclicSurfaceSystem:
    levels = LEVELS

    def __init__(self, xp, shape, level, k, scanner, source, receiver, audit=False):
        import cupyx
        from cupyx.scipy.linalg import solve_triangular

        centre, frame, radius, half_length, epsilon = shape
        nphi, source_levels, fit_levels = self.levels[level]
        ss = source_levels[0] + 2*source_levels[1]
        cs = fit_levels[0] + 2*fit_levels[1]
        scanner_radius, tx_mode = scanner
        index = np.sqrt(epsilon)
        offset = .23 * min(radius, half_length)

        def grid(rule, phase, shift=0.):
            # All source locations are whole rings. This excludes the isolated cap-center poles.
            return tuple(xp.asarray(v) for v in chart(centre, frame, radius, half_length,
                                                      rule, phase, shift))

        source_rule, fit_rule = (nphi, *source_levels), (nphi, *fit_levels)
        poles_out, pole_tangent, _ = grid(source_rule, .5, -offset)
        poles_in, _, _ = grid(source_rule, .5, offset)
        pole_sets = (poles_out,poles_in)
        points, tangent, weights = grid(fit_rule, 0.)
        right = -right_hand_side(xp, points, tangent, source, k, scanner_radius, tx_mode)
        n_rhs = right.shape[-1]
        stride = xp.arange(cs)*nphi
        row_samples = moment_rows(xp, points[stride], tangent[stride], pole_sets, pole_tangent, k, index)
        # Row type (E/H), ring, tangent, domain, moment type (electric/magnetic), ring, angle, tangent.
        kernel = row_samples.reshape(2,cs,2,2,2,ss,nphi,2).transpose(6,0,1,2,3,4,5,7)
        kernel = kernel.reshape(nphi,4*cs,8*ss)
        ring_weight = xp.broadcast_to(weights[stride][None,:,None],(2,cs,2)).reshape(4*cs)
        physical_blocks = modal_matrix(xp, kernel)
        weighted = physical_blocks*ring_weight[None,:,None]
        # Parseval identifies the physical coefficient-column norms used in the dense solve.
        scale = xp.sqrt(xp.sum(abs(weighted)**2,axis=(0,1))/nphi)
        normalized = weighted/scale[None,None,:]
        b = right.reshape(2,cs,nphi,2,n_rhs).transpose(2,0,1,3,4).reshape(nphi,4*cs,n_rhs)
        rhs = xp.fft.fft(b,axis=0)*ring_weight[None,:,None]
        adjoint = normalized.conj().swapaxes(1,2)
        gram = adjoint @ normalized
        diagonal = xp.arange(8*ss)
        gram[:,diagonal,diagonal] += RIDGE
        with cupyx.errstate(linalg='raise'):
            factor = xp.linalg.cholesky(gram)
        lower_solution = solve_triangular(factor, adjoint @ rhs, lower=True, check_finite=False)
        normalized_coeff = solve_triangular(factor, lower_solution, lower=True, trans='C', check_finite=False)
        spectral_coeff = normalized_coeff/scale[None,:,None]
        angular = xp.fft.ifft(spectral_coeff,axis=0).reshape(nphi,2,2,ss,2,n_rhs)
        coefficient = angular.transpose(1,2,3,0,4,5).reshape(8*ss*nphi,n_rhs)
        self.response = project_receiver(xp,receiver,poles_out,pole_tangent,k,coefficient[:4*ss*nphi])
        self.metadata = {'rows':4*cs*nphi,'unknowns':8*ss*nphi,'angular_modes':nphi,
                         'per_mode_rows':4*cs,'per_mode_unknowns':8*ss,
                         'moment_directions':'tangential electric and magnetic',
                         'ridge_after_column_normalization':RIDGE}
        if audit:
            def audit_original(rule, phase, reference=None):
                p, t, w = grid(rule, phase)
                numerator = xp.zeros((2,n_rhs))
                denominator = xp.zeros((2,n_rhs))
                action_numerator = xp.zeros((2,n_rhs))
                action_denominator = xp.zeros((2,n_rhs))
                for first in range(0,len(p),AUDIT_CHUNK):
                    subset = slice(first,first+AUDIT_CHUNK)
                    r = -right_hand_side(xp,p[subset],t[subset],source,k,scanner_radius,tx_mode)
                    a = moment_rows(xp,p[subset],t[subset],pole_sets,pole_tangent,k,index)
                    field = (a@coefficient).reshape(2,-1,2,n_rhs)
                    ww = w[subset][None,:,None,None]
                    target = r.reshape(2,-1,2,n_rhs)
                    numerator += xp.sum(abs((field-target)*ww)**2,axis=(1,2))
                    denominator += xp.sum(abs(target*ww)**2,axis=(1,2))
                    if reference is not None:
                        reference_action = reference[:,subset]
                        action_numerator += xp.sum(abs((field-reference_action)*ww)**2,axis=(1,2))
                        action_denominator += xp.sum(abs(field*ww)**2,axis=(1,2))
                res = xp.sqrt(xp.max(numerator/xp.maximum(denominator,1e-30),axis=1))
                info = {'electric_max':float(res[0]),'magnetic_max':float(res[1])}
                if reference is not None:
                    backward = xp.sqrt(xp.max(action_numerator/xp.maximum(action_denominator,1e-30),axis=1))
                    info['original_action_fft_vs_direct_electric_max'] = float(backward[0])
                    info['original_action_fft_vs_direct_magnetic_max'] = float(backward[1])
                    if max(info['original_action_fft_vs_direct_electric_max'],
                           info['original_action_fft_vs_direct_magnetic_max']) > 1e-8:
                        raise ArithmeticError('Fourier block action disagrees with original physical matrix')
                return info

            from_modes = xp.fft.ifft(physical_blocks@spectral_coeff,axis=0)
            direct_layout = from_modes.reshape(nphi,2,cs,2,n_rhs).transpose(1,2,0,3,4)
            direct_layout = direct_layout.reshape(2,-1,2,n_rhs)
            self.metadata['collocation_jump'] = audit_original(fit_rule,0.,direct_layout)
            # Compare all collocation densities on the same off-grid nodes at this angular order.
            baseline_wall, baseline_cap = LEVELS[level][2]
            independent_rule = (nphi+3,baseline_wall+1,baseline_cap+1)
            self.metadata['off_collocation_jump'] = audit_original(independent_rule,.37)
