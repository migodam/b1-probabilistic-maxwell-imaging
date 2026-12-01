"""Dense independent checks of signed complex shifts on a tiny scalar-TM kernel."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import hankel1, jv


def physical_kernel(side, electrical):
    axis = (np.arange(side) + .5) / side - .5
    cells = np.column_stack([coords.ravel() for coords in np.meshgrid(axis, axis)])
    k = 2 * np.pi * electrical
    radius = 1 / (side * np.sqrt(np.pi))
    distances = np.linalg.norm(cells[:, None] - cells, axis=-1)
    size = k * radius
    kernel = .5j * np.pi * size * jv(1, size) * hankel1(0, k * np.where(distances > 0, distances, 1))
    np.fill_diagonal(kernel, .5j * np.pi * size * hankel1(1, size) - 1)
    return kernel, cells


def ray_distance(z, negative_width, positive_width):
    """Distance from z to 1/d for all nonzero d in a real signed interval."""
    left = (np.hypot(np.maximum(z.real + 1 / negative_width, 0), z.imag)
            if negative_width > 0 else np.inf)
    right = (np.hypot(np.maximum(1 / positive_width - z.real, 0), z.imag)
             if positive_width > 0 else np.inf)
    return np.minimum(left, right)


def row_factor(z, diagonal, off_diagonal, a, c):
    dist = ray_distance(z, a, c)
    return np.where(dist > 0, (off_diagonal + np.abs(z - diagonal)) / np.where(dist > 0, dist, 1), np.inf)


def direct_sampled_row(t, diagonal, off_diagonal, a, c):
    """Evaluate the actual row factor over real d without using reciprocal-ray geometry."""
    d = np.linspace(-a, c, 65537)
    return float(np.max(np.abs(d / (1 + t * d))) * (off_diagonal + abs(diagonal + t)))


def row_checks(diagonal, off_diagonal, a, c):
    gap = float(ray_distance(diagonal, a, c))
    assert gap > 0
    predicted = min(1., off_diagonal / gap)
    scale = max(1., gap, off_diagonal, abs(diagonal))
    real = np.linspace(-2 * scale, 2 * scale, 121)
    imag = np.linspace(-2 * scale, 2 * scale, 121)
    observed = row_factor(real[:, None] + 1j * imag, diagonal, off_diagonal, a, c)
    lattice_min = float(observed.min())
    at_diagonal_cancel = float(row_factor(diagonal, diagonal, off_diagonal, a, c))
    imaginary_tail = [float(row_factor(1j * scale * h, diagonal, off_diagonal, a, c))
                      for h in (10, 100, 10000, 1000000)]
    assert lattice_min >= predicted - 2e-14 and at_diagonal_cancel >= predicted - 2e-14
    if off_diagonal < gap:
        assert abs(predicted - at_diagonal_cancel) < 2e-14
    else:
        assert abs(imaginary_tail[-1] - 1) < 2e-6
        assert lattice_min >= 1 - 2e-14
    samples = []
    for z in (diagonal, diagonal + .3 + .65j, .07 + .35j):
        sampled = direct_sampled_row(-z, diagonal, off_diagonal, a, c)
        exact = float(row_factor(z, diagonal, off_diagonal, a, c))
        assert sampled <= exact + 2e-14 * max(1., exact)
        assert abs(sampled - exact) <= 3e-5 * max(1., exact)
        samples.append(dict(z_real=float(z.real), z_imag=float(z.imag),
                            sampled_real_material_max=sampled, reciprocal_ray_max=exact))
    return dict(lower=-float(a), upper=float(c), diagonal_real=float(diagonal.real),
                diagonal_imag=float(diagonal.imag), weighted_off_diagonal_sum=float(off_diagonal),
                reciprocal_ray_distance=gap, predicted_infimum=predicted, lattice_min=lattice_min,
                diagonal_cancel=at_diagonal_cancel, imaginary_tail=imaginary_tail,
                real_material_samples=samples)


def real_equalizer():
    a, c = 1., 3.
    shift = (c - a) / (2 * a * c)
    d = np.linspace(-a, c, 2049)
    den = 1 + shift * d
    endpoints = (d / den)[[0, -1]]
    grid = np.linspace(-.9 / c, .9 / a, 12001)
    grid_radius = np.maximum(a / (1 - a * grid), c / (1 + c * grid))
    expected = 2 * a * c / (a + c)
    np.testing.assert_allclose(endpoints, [-expected, expected], rtol=2e-15)
    assert np.min(den) >= .1 and grid_radius.min() >= expected - 2e-14
    return dict(interval=[-a, c], shift=shift, pole_margin=float(den.min()),
                transformed_endpoints=endpoints.tolist(), optimal_radius=expected,
                nearby_real_grid_radius=float(grid_radius.min()),
                zero_diagonal_feedback_at_zero_shift=0.,
                zero_diagonal_feedback_at_equalizer=direct_sampled_row(shift, 0j, 0., a, c))


def scalar_examples():
    diagonal = 2j
    real = np.linspace(-.999, .999, 10001)
    values = row_factor(-real, diagonal, 0., 1., 1.)
    cancelled = row_factor(diagonal, diagonal, 0., 1., 1.)
    assert values.min() >= 2. - 2e-14 and cancelled == 0
    example = np.array([[.4j, 2], [2, .4j]])
    gap = ray_distance(example[0, 0], 1., 1.)
    radius = 2 / gap
    d = np.linspace(-1, 1, 101)
    d1, d2 = np.meshgrid(d, d)
    determinants = (1 - example[0, 0] * d1) * (1 - example[1, 1] * d2) - 4 * d1 * d2
    assert radius > 1 and np.min(np.abs(determinants)) > 0
    return dict(scalar_K_imaginary=2., symmetric_interval=[-1., 1.],
                min_real_shift_row_factor=float(values.min()), complex_cancelled_factor=float(cancelled),
                two_cell_C_radius=float(radius), two_cell_grid_min_determinant_abs=float(np.min(np.abs(determinants))))


def verify_euclidean():
    """Check the pure imaginary bound and report when the radiative gap is unresolved."""
    rows = []
    for side, electrical in ((5, 1.15), (3, 2.)):
        kernel, cells = physical_kernel(side, electrical)
        background = np.where(np.sum((cells - [.12, -.06])**2, axis=1) < .38**2, 1.35, 0.)
        n = background.size
        K = np.linalg.solve(np.eye(n)-kernel*background, kernel)
        rad = (K-K.conj().T)/(2j)
        eig = np.linalg.eigvalsh(rad)
        error_floor = 64 * n * np.finfo(float).eps * max(abs(eig))
        inf_dist = np.asarray([ray_distance(g, a, 20-a) for g, a in zip(np.diag(K), background, strict=True)])
        off = np.abs(K)
        np.fill_diagonal(off, 0)
        rho = float(max(abs(np.linalg.eigvals(off/inf_dist[:, None]))))
        info = dict(side=side, wavelengths=electrical, radiative_lambda_min_estimate=float(eig[0]),
                    eigenvalue_resolution_floor=float(error_floor), full_box_weighted_inf_rho_C=rho)
        if eig[0] <= error_floor:
            info.update(status="MIN_RADIATIVE_EIGENVALUE_UNRESOLVED")
        else:
            r = 20.
            s = 1/r**2
            # Subtract an explicit roundoff scale before using the smallest eigenvalue as a bound.
            h = eig[0]-error_floor
            A = np.linalg.norm(K, 2)**2
            gap0 = A-s
            tau = (gap0 + np.hypot(gap0, 2*h*np.sqrt(s))) / (2*h)

            def complement(real_scale):
                return (-gap0+2*h*real_scale)/(s+real_scale**2)

            predicted = complement(tau)
            scanned = float(np.max(complement(np.linspace(0, 2*tau, 10001))))
            assert predicted > 0 and scanned <= predicted + 2e-14
            actual_max = np.linalg.eigvalsh(K.conj().T @ K-2*tau*rad)[-1]
            actual_gap = (s-actual_max)/(s+tau*tau)
            direct = np.linalg.norm(K-1j*tau*np.eye(n), 2)/np.sqrt(s+tau*tau)
            np.testing.assert_allclose(direct**2, 1-actual_gap, rtol=2e-14)
            assert actual_gap >= predicted - 2e-14
            assert rho > 1 and direct < 1
            info.update(status="RESOLVED_CONTRACTION", signed_envelope_radius=r,
                        tau=float(tau), regularized_h=float(h), spectral_norm_K_squared=float(A),
                        bound_factor_squared_deficit=float(predicted),
                        largest_grid_factor_squared_deficit=scanned,
                        exact_norm_squared_deficit=float(actual_gap), direct_norm_factor=float(direct),
                        inverse_readout_derivative_upper_bound=float(1+(tau*r)**2))
        rows.append(info)
    assert [row["status"] for row in rows] == ["MIN_RADIATIVE_EIGENVALUE_UNRESOLVED", "RESOLVED_CONTRACTION"]
    return dict(status="PASS", scope="physical_toy_forward_contraction_only", rows=rows)


def verify():
    side, electrical = 5, 1.15
    kernel, cells = physical_kernel(side, electrical)
    background = np.where(np.sum((cells - [.12, -.06])**2, axis=1) < .38**2, 1.35, 0.)
    system = np.eye(side**2) - kernel * background
    distorted = np.linalg.solve(system, kernel)
    np.testing.assert_allclose(system @ distorted, kernel, rtol=2e-14, atol=2e-15)
    np.testing.assert_allclose(distorted, distorted.T, rtol=2e-14, atol=2e-15)
    diagonal = np.diag(distorted)
    off = np.abs(distorted)
    np.fill_diagonal(off, 0.)
    fixed_w = np.linspace(.8, 1.2, side**2)
    results = []
    for label, a, c in (("signed_trust_box", np.minimum(background, .1), np.minimum(20-background, .17)),
                        ("full_material_box", background, 20-background)):
        gaps = np.array([ray_distance(g, ai, ci) for g, ai, ci in zip(diagonal, a, c, strict=True)])
        C = off / gaps[:, None]
        rho = float(np.max(np.abs(np.linalg.eigvals(C))))
        fixed = off @ fixed_w / fixed_w
        rows = [row_checks(g, p, ai, ci) for g, p, ai, ci in zip(diagonal, fixed, a, c, strict=True)]
        witness = None
        if rho < 1:
            weights = np.linalg.solve(np.eye(side**2)-C, np.ones(side**2))
            factor = C @ weights / weights
            assert np.all(weights > 0) and np.max(factor) < 1
            numerical_box = []
            for g, p, ai, ci in zip(diagonal, off @ weights / weights, a, c, strict=True):
                numerical_box.append(direct_sampled_row(-g, g, p, ai, ci))
            assert abs(max(numerical_box) - max(factor)) < 3e-5
            witness = dict(weights=weights.tolist(), worst_factor=float(factor.max()),
                           direct_real_material_sample_max=max(numerical_box))
        results.append(dict(box=label, number_of_signed_cells=int(np.count_nonzero((a > 0) & (c > 0))),
                            spectral_radius_C=rho, fixed_weight_row_contractible=int(np.count_nonzero(fixed < gaps)),
                            positive_weight_witness=witness, rows=rows))
    assert results[0]["spectral_radius_C"] < 1 < results[1]["spectral_radius_C"]
    return dict(status="PASS", side=side, wavelengths=electrical, background=background.tolist(),
                physical_operator="2D_TM_nonperiodic_equal_area_disk",
                complex_grid_shape=[121, 121], real_material_samples_per_point=65537,
                boxes=results, real_equalizer=real_equalizer(), scalar_examples=scalar_examples())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--euclidean", action="store_true")
    args = parser.parse_args()
    wall, cpu = perf_counter(), process_time()
    result = verify_euclidean() if args.euclidean else verify()
    result.update(wall_s=perf_counter()-wall, CPU_s=process_time()-cpu)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
